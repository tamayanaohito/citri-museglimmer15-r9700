require_relative 'base'
require_relative 'muse_glimmer'
require_relative 'muse_sampling'
require_relative 'muse_speculative'

class Citri::Engine::MuseGlimmer15::R9700
  module Generation
    # Muse Glimmer completion: prompt batches up to the last prompt token,
    # then one token per step.
    def muse(model, text, limit, context_size:, gpu_index:, seed:, prefill_batch:, start:, draft: nil,
             dflash2_width: nil, dflash2_confidence: nil, **sampling_options)
      sampling = MuseSampling.for_prompt(text, model: model, **sampling_options)
      capacity = context_size || 262_144
      maximum = model.metadata.fetch('muse-glimmer.context_length')
      raise ArgumentError, "context size must be between 1 and #{maximum}" unless capacity.between?(1, maximum)
      vocab = Vocab.open(model.path)
      ids = Vocab.tokens(vocab, sampling.format_prompt(text))
      emit = lambda do |id|
        STDOUT.write(Vocab.piece(vocab, id))
        STDOUT.flush
      end
      if draft
        muse_speculative(model, vocab, ids, limit, draft, sampling: sampling, capacity: capacity, gpu_index: gpu_index,
                         seed: seed, prefill_batch: prefill_batch, width: dflash2_width || 8,
                         confidence: dflash2_confidence || 0.35, start: start, &emit)
      else
        muse_generate(model, vocab, ids, limit, sampling: sampling, capacity: capacity, gpu_index: gpu_index, seed: seed,
                      prefill_batch: prefill_batch, start: start, &emit)
      end
    ensure
      Vocab.close(vocab) if vocab
    end

    # Prompts of 32 tokens or more prefill in batches of 128-token panels,
    # at most the ring slack.
    def muse_prefill_batch(tokens)
      return 1 if tokens < 32
      [(tokens + 127) / 128 * 128, MuseGlimmer::RING_SLACK].min
    end

    def muse_generate(model, vocab, ids, limit, sampling:, capacity:, gpu_index: nil, seed: 1, prefill_batch: nil, start: clock)
      raise ArgumentError, 'expected a positive output limit' if limit && !limit.positive?
      available = capacity - ids.size
      raise ArgumentError, "prompt has #{ids.size} tokens but the context holds #{capacity}" if available.negative?
      return if available.zero?
      limit = [limit || capacity, available].min
      sampling = sampling.for_generation(vocab, ids)
      greedy = sampling.greedy_throughout?
      prefill = ids.size - 1
      batch = prefill_batch || muse_prefill_batch(prefill)
      unless batch == 1 || (batch.between?(8, MuseGlimmer::RING_SLACK) && (batch % 8).zero?)
        raise ArgumentError, "the Muse Glimmer prefill batch must be 1 or a multiple of 8 up to #{MuseGlimmer::RING_SLACK}"
      end
      prefill = 0 if batch == 1
      graphs = MuseGlimmer.groups(model, capacity, greedy: greedy, batch: batch,
                                  candidates: greedy ? 0 : sampling.top_k, sampling: sampling)
      rows = Weights::MappedRows.new(model.path, model.tensors.fetch('token_embd.weight'))
      width = model.metadata.fetch('muse-glimmer.embedding_length')
      rng = Random.new(seed)
      with_groups(graphs, gpu_index) do |active|
        chain = active.map { |_, ctx, _| ctx }
        first_graph, _, first_arena = active.first
        gib = 1024.0**3
        warn 'target device arenas %.3f GiB including %.3f GiB of weights' %
          [graphs.sum(&:resident_arena_bytes)/gib, graphs.sum(&:resident_weight_bytes)/gib]
        ready = clock
        warn 'ready after %.3f s, %d prompt tokens, batch %d, context %d' % [ready-start, ids.size, batch, capacity]
        pos = generated = 0
        while pos < prefill
          count = [batch, prefill-pos].min
          rows.gather(ids[pos, count]) { |bytes| first_arena.pointer(first_graph.input*4, bytes) }
          padding = (batch-count)*width*4
          first_arena[(first_graph.input+count*width)*4, padding] = "\0" * padding if padding.positive?
          # The final batch repeats its last position, which writes no K/V.
          positions = ((pos...pos+count).to_a + [pos+count-1]*(batch-count)).pack('L<*')
          active[0...-1].each { |graph, _, arena| arena[graph.position*4, positions.bytesize] = positions }
          Compute.check(Compute.run_chain(chain, active.size-1, 1))
          pos += count
        end
        prefill_seconds = clock-ready
        history = ids.last(Sampling::HISTORY+1)[0...-1] if sampling.penalties?
        decode_times = Hash.new(0.0) if ENV['CITRI_PROFILE'] == 'decode'
        profiled_steps = 0
        first = last = prompt_eval_seconds = nil
        id = ids[pos]
        loop do
          rows.gather([id]) { |bytes| first_arena.pointer(first_graph.input*4, bytes) }
          position = [pos].pack('L<')
          active.each { |graph, _, arena| arena[graph.position*4, 4] = position }
          pos += 1
          history = graphs.last.write_penalty_history(active.last.last, history, [id]) if history && pos >= ids.size
          Compute.check(Compute.run_chain(chain, pos < ids.size ? active.size-1 : active.size, 0))
          if pos < ids.size
            id = ids[pos]
            next
          end
          prompt_eval_seconds ||= clock-ready
          if decode_times && generated.between?(1, 32)
            collect_gpu_times(active, :gpu_times, decode_times)
            profiled_steps += 1
          end
          addr = graphs.last.output*4
          id = greedy ? active.last.last[addr, 4].unpack1('L<') : sampling.sample(active.last.last[addr, 8*sampling.top_k], rng)
          break if Vocab.eog?(vocab, id)
          yield id
          sampling = sampling.after_token(id)
          last = clock
          first ||= last
          generated += 1
          break if generated == limit
        end
        report_gpu_times(decode_times.transform_values { |total| total/profiled_steps }, "mean of #{profiled_steps} decode steps") if profiled_steps.positive?
        warn 'generated %d tokens' % generated
        warn 'prefill %d tokens at batch %d in %.3f s (%.1f tokens/s)' % [prefill, batch, prefill_seconds, prefill/prefill_seconds] if prefill.positive?
        warn 'prompt eval %d tokens in %.3f s (%.1f tokens/s)' % [ids.size, prompt_eval_seconds, ids.size/prompt_eval_seconds]
        warn 'first token %.3f s from ready' % (first-ready) if first
        warn 'decode %.3f emitted tokens/s after first token' % ((generated-1)/(last-first)) if generated > 1
      end
    ensure
      rows&.close
    end
  end
end
