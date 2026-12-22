require_relative 'base'
require_relative 'muse_verifier'
require_relative 'muse_drafter'
require_relative 'muse_sampling'
require_relative 'dflash2'

class Citri::Engine::MuseGlimmer15::R9700
  # Runs the Muse Glimmer drafter on the target's device. Committed rows
  # stay in the target's tap groups: the drafter gathers them on the GPU, so
  # they must be injected before the target's next run replaces them.
  # Deferred rows (at most sixteen) run with the next forecast; others run
  # at once, sixteen at a time, without a forecast.
  class MuseDraft
    # With a lifetime (the server's), the drafter outlives the block and can
    # save and restore its K/V rings.
    # graph: the MuseDrafter, when the caller built it (for a SharedRegion,
    # region:).
    def self.open(draft, target, capacity, verifier, lifetime: nil, graph: nil, region: nil)
      contexts, offsets = verifier.tap_sources.transpose
      graph ||= MuseDrafter.new(draft, target, capacity, sources: offsets)
      raise ArgumentError, "the drafter's sources are not the verifier's taps" unless graph.sources == offsets
      embedding = Weights::MappedRows.new(target.path, target.tensors.fetch('token_embd.weight'))
      lifetime&.defer { embedding.close }
      graph.run(resident: true, shared: contexts, lifetime: lifetime, region: region) do |ctx, arena, _|
        yield new(graph, ctx, arena, embedding)
      end
    ensure
      embedding&.close unless lifetime
    end

    def state_bytes = @graph.state_ranges.sum { |_, words| words*4 }

    # The arena as uploaded, after another user of the shared region.
    def restore_image = Compute.check(Compute.restore_image(@ctx))

    # The K/V rings after the committed rows, including a deferred set, as
    # [ranges, nil] for the prompt cache.
    def snapshot
      flush_injection
      Compute.check(Compute.run_chain([@ctx], 1, Compute::SAVE_STATE))
      [Compute.read_state(@arena, @graph.state_ranges), nil]
    end

    # Rings from a snapshot, or cleared (nil): a cleared drafter sees no
    # context until rows are injected again.
    def rewind(snapshot)
      @pending = nil
      Compute.write_state(@arena, @graph.state_ranges, snapshot&.first)
      Compute.check(Compute.run_chain([@ctx], 1, Compute::LOAD_STATE))
    end

    # Injects a deferred set now, while the target's last run still holds
    # its rows.
    def flush_injection
      pending, @pending = @pending, nil
      forecast(pending, pending[0], 0, MuseDrafter::INJECT_MODE) if pending
    end

    def initialize(graph, ctx, arena, embedding)
      @graph, @ctx, @arena, @embedding = graph, ctx, arena, embedding
      @seconds = Hash.new(0.0)
      @pending = nil
    end

    # Rows first...first+count of the target's last run hold the features of
    # positions position... .
    def inject(position, first, count, defer: false)
      @seconds ||= Hash.new(0.0)
      # A deferred set that no forecast took (past the context's end) is
      # stale once the target has run again.
      @pending = nil
      (0...count).step(MuseDrafter::BLOCK) do |i|
        n = [count-i, MuseDrafter::BLOCK].min
        if defer && n == count
          @pending = [position, first, n]
        else
          forecast([position+i, first+i, n], position+i, 0, MuseDrafter::INJECT_MODE)
        end
      end
    end

    # The forecast for the block at pos..pos+15 that starts with the anchor,
    # as dflash2.comp's lattice rows: sixteen candidates and 256 scores per
    # proposal row.
    attr_reader :seconds

    def lattice(pos, anchor)
      @seconds ||= Hash.new(0.0)
      forecast(@pending, pos, anchor)
      @pending = nil
      t = Process.clock_gettime(Process::CLOCK_MONOTONIC)
      result = @arena[@graph.output*4, @graph.lattice_bytes]
      @seconds[:read] += Process.clock_gettime(Process::CLOCK_MONOTONIC)-t
      result
    end

    # GPU times of the last run, by kernel.
    def times = @graph.prompt_times(@ctx)

    private

    def forecast(rows, pos, anchor, mode = 1)
      position, first, count = rows || [pos+MuseDrafter::BLOCK-1, 0, 0]
      # Without rows, row 0 writes into a block slot the forecast overwrites.
      # Rows past the count repeat the last position, which writes no K/V.
      injected = (position...position+[count, 1].max).to_a
      injected += [injected.last]*(MuseDrafter::BLOCK-injected.size)
      @arena[@graph.gather*4, 8] = [count, first].pack('L<2')
      @arena[@graph.inject_position*4, 4*MuseDrafter::BLOCK] = injected.pack('L<*')
      @arena[@graph.position*4, 4*MuseDrafter::BLOCK] = (pos...pos+MuseDrafter::BLOCK).to_a.pack('L<*')
      if mode == 1
        @embedding.gather([anchor]) { |bytes| @arena.pointer(@graph.input*4, bytes) }
        @arena[@graph.anchor*4, 4] = [anchor].pack('L<')
      end
      t = Process.clock_gettime(Process::CLOCK_MONOTONIC)
      Compute.check(Compute.run_chain([@ctx], 1, mode))
      key = mode == 1 ? :run : :inject
      @seconds[key] += Process.clock_gettime(Process::CLOCK_MONOTONIC)-t
      @seconds[mode == 1 ? :runs : :injections] += 1
    end
  end

  # The DFlash2 rounds after the first sampled token (the anchor): the
  # drafter forecasts a block after each anchor, and the target verifies
  # the anchor and up to width-1 proposals in one pass. Yields each emitted
  # token, at most limit, and stops at an end-of-generation token. The
  # anchor's deferred injection must be pending in the drafter.
  module MuseDFlash
    def self.decode(v, d, vocab, anchor, limit, capacity, width, sampling, rng, draft_rng, confidence)
      clock = -> { Process.clock_gettime(Process::CLOCK_MONOTONIC) }
      rounds = emitted = proposed = accepted = 0
      elapsed = Hash.new(0.0)
      emit = lambda do |id|
        break false if Vocab.eog?(vocab, id)
        yield id
        emitted += 1
        emitted < limit
      end
      live = emit.call(anchor)
      while live
        sampling = sampling.after_token(anchor)
        pos = v.position
        t = clock.call
        proposals = pos+width <= capacity ? DFlash2.propose(d, pos, anchor, width, sampling, draft_rng, confidence) : []
        elapsed[:draft] += clock.call-t
        t = clock.call
        rows = v.verify([anchor]+proposals.map(&:first))
        elapsed[:verify_run] += clock.call-t
        good, next_id, sampling = DFlash2.accept(proposals, rows, sampling, rng)
        v.commit(1+good)
        t = clock.call
        d.inject(pos, 0, 1+good, defer: true)
        elapsed[:features] += clock.call-t
        rounds += 1
        if rounds == 20 && ENV['CITRI_PROFILE_DRAFT']
          d.times.sort_by { |_, ms| -ms }.each { |name, ms| warn 'draft GPU %-50s %8.3f ms' % [name, ms] }
          if proposals.size == width-1
            v.verification_times(width).sort_by { |_, ms| -ms }.each { |name, ms| warn "verify #{width} GPU %-50s %8.3f ms" % [name, ms] }
          end
        end
        accepted += good
        proposed += proposals.size
        proposals.first(good).each { |id, _| live = emit.call(id); break unless live }
        anchor = next_id
        live = emit.call(anchor) if live
      end
      [rounds, emitted, proposed, accepted, elapsed]
    end
  end

  module Generation
    # DFlash2 decode: the drafter forecasts a block after each anchor, and the
    # target verifies the anchor and up to width-1 proposals in one pass.
    def muse_speculative(model, vocab, ids, limit, draft_path, sampling:, capacity:, gpu_index: nil, seed: 42,
                         prefill_batch: nil, width: 8, confidence: 0.35, start: clock)
      raise ArgumentError, 'Muse Glimmer DFlash2 widths are 2 to 8' unless width.between?(2, 8)
      available = capacity - ids.size
      raise ArgumentError, "prompt has #{ids.size} tokens but the context holds #{capacity}" if available.negative?
      return if available.zero?
      limit = [limit || capacity, available].min
      draft = GGUF.new(draft_path)
      sampling = sampling.for_generation(vocab, ids)
      candidates = sampling.greedy_throughout? ? 1 : sampling.top_k
      rng, draft_rng = Random.new(seed), Random.new(seed ^ 0x85ebca6b)
      batch = [prefill_batch || muse_prefill_batch(ids.size-1), 8].max
      taps = draft.metadata.fetch('dflash.target_layers')
      window = draft.metadata.fetch('dflash.attention.sliding_window')
      MuseVerifier.open(model, capacity, taps: taps, batch: batch, candidates: candidates, sampling: sampling, gpu_index: gpu_index) do |v|
        MuseDraft.open(draft, model, capacity, v) do |d|
          warn "#{v.device}, DFlash2 width #{width}, confidence #{confidence}, target layers #{taps.join(',')}"
          ready = clock
          warn 'ready after %.3f s, %d prompt tokens, batch %d, context %d' % [ready-start, ids.size, batch, capacity]
          prompt = ids[0...-1]
          # The drafter's sliding window needs the last positions' features.
          tail = [prompt.size-window, 0].max
          v.prefill(prompt) do |pos, n|
            from = [tail, pos].max
            d.inject(from, from-pos, pos+n-from) if pos+n > from
          end
          v.penalty_history = prompt
          prefill_seconds = clock-ready
          row = v.step(ids.last)
          d.inject(ids.size-1, 0, 1, defer: true)
          anchor = sampling.sample(row, rng)
          first = clock
          rounds, emitted, proposed, accepted, elapsed = MuseDFlash.decode(v, d, vocab, anchor, limit, capacity, width, sampling,
                                                                          rng, draft_rng, confidence) { |id| yield id }
          seconds = clock-first
          warn 'prefill %d tokens at batch %d in %.3f s (%.1f tokens/s)' % [prompt.size, batch, prefill_seconds, prompt.size/prefill_seconds] if prompt.size > 0
          warn 'first token %.3f s from ready, %d emitted, %.2f emitted tokens/s' % [first-ready, emitted, [emitted-1, 0].max/seconds]
          if rounds.positive?
            warn '%d rounds, %d/%d accepted, %.3f emitted tokens/round' % [rounds, accepted, proposed, (emitted-1).to_f/rounds]
            elapsed.each { |name, s| warn '%.3f ms/round %s' % [s*1000/rounds, name] }
            d.seconds&.each { |name, s| counts = %i[runs injections].include?(name); warn '%.3f %s/round drafter %s' % [counts ? s/rounds : s*1000/rounds, counts ? '' : 'ms', name] }
          end
        end
      end
    end
  end
end
