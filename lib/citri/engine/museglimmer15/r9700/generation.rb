require_relative 'base'
require_relative 'muse_generation'

class Citri::Engine::MuseGlimmer15::R9700
  # One-shot generation from a prompt on stdin, with timings (bin/citri-engine).
  module Generation
    extend self

    def run(path, prompt, limit=nil, context_size: nil, gpu_index: nil, draft: nil, seed: draft ? 42 : 1, prefill_batch: nil,
            dflash2_confidence: nil, dflash2_width: nil, **sampling_options)
      text = prompt.respond_to?(:read) ? prompt.read : File.binread(prompt)
      start = clock
      model = GGUF.new(path)
      raise ArgumentError, 'expected a muse-glimmer checkpoint' unless model.metadata['general.architecture'] == 'muse-glimmer'
      raise ArgumentError, 'DFlash2 options require --draft' if !draft && (dflash2_confidence || dflash2_width)
      muse(model, text, limit, context_size: context_size, gpu_index: gpu_index, seed: seed, draft: draft,
           dflash2_width: dflash2_width, dflash2_confidence: dflash2_confidence,
           prefill_batch: prefill_batch, start: start, **sampling_options)
    end

    private

    def clock = Process.clock_gettime(Process::CLOCK_MONOTONIC)

    def collect_gpu_times(active, method, sums = Hash.new(0.0))
      active.each { |graph,ctx,_| graph.public_send(method,ctx).each { |name,ms| sums[name] += ms } }
      sums
    end

    def report_gpu_times(sums, label)
      sums.sort_by { |_,ms| -ms }.each { |name,ms| warn "%s %-24s %8.3f ms" % [label,name,ms] }
    end

    def with_groups(groups, gpu_index, active = [], &work)
      return yield(active) if active.size == groups.size
      graph = groups.fetch(active.size)
      previous = [active.last[1], active.last[0].output] unless active.empty?
      graph.run(resident: true, previous: previous, gpu_index: gpu_index, readback: active.size+1 == groups.size) do |ctx, arena, device|
        warn device if active.empty?
        with_groups(groups, gpu_index, active + [[graph,ctx,arena]], &work)
      end
    end
  end
end
