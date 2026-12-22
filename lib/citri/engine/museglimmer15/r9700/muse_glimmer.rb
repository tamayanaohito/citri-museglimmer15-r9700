require_relative 'base'
require_relative 'graph'
require_relative 'sampling'

class Citri::Engine::MuseGlimmer15::R9700
  # Single-sequence Muse Glimmer text decode: a dense trunk whose layers repeat
  # three sliding-window layers with rotary positions and one full-attention
  # layer without them. Quantized matrices use the compact tile layout,
  # except the formats that read GGUF blocks directly (a nil layout).
  class MuseGlimmer < Graph
    TILES = %w[IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S IQ4_XS Q8_0 Q4_K IQ1_S IQ1_M Q3_K Q2_K Q5_K Q6_K].to_h do |type|
      layout = %w[Q2_K Q3_K IQ1_S IQ1_M].include?(type) ? nil : :compact
      [type, [32 + GGUF::TYPES.index(type), layout]]
    end.freeze
    # Formats whose blocks qwen4_backbone_wmma scales (prompt batches).
    BACKBONE_FORMATS = %w[Q4_K Q5_K Q6_K Q8_0 IQ4_XS IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S].map { |type| TILES.fetch(type).first }.freeze
    # llama.cpp normalizes the attention and FFN outputs with this epsilon.
    POST_NORM_EPS = 1e-8
    LAYERS_PER_GROUP = 4
    # Sliding-window caches hold this many positions beyond the window, so
    # that rows written ahead (verification, prompt batches) overwrite none of
    # the positions an earlier row still sees.
    RING_SLACK = 512

    # Prompt attention tiles cover this many positions.
    PROMPT_TILE = 2048
    PROMPT_PARTIAL_BYTES = 64 * 1024**2

    # Layer groups run prompt batches of `batch` tokens; the head runs one.
    # The head returns the greedy token, `candidates` top-k pairs of token
    # and capped logit, or (with neither) the raw logits.
    def self.groups(model, capacity, greedy: true, batch: 1, candidates: 0, sampling: nil)
      count = model.metadata.fetch('muse-glimmer.block_count')
      graphs = (0...count).step(LAYERS_PER_GROUP).map do |first|
        new(model, first...[first+LAYERS_PER_GROUP,count].min, capacity, batch: batch)
      end
      graphs << new(model, [], capacity, logits: true, greedy: greedy, candidates: candidates, sampling: sampling)
    end

    def initialize(model, layers, *args, batch: 1, candidates: 0, sampling: nil, **kwargs)
      raise ArgumentError, "prompt batches must be at most #{RING_SLACK} tokens" if batch > RING_SLACK
      @last_layer = layers.to_a.last
      @candidates, @sampling = candidates, sampling
      @norm_units = []
      @branch_ops = {}
      super(model, layers, *args, batch: batch, **kwargs)
      # Decode runs the fused sequence; prompt schedules keep the generic ops.
      @dispatches = fuse_norm_units(@dispatches, @resolve)
      mark_independent_projections
    end

    # The recent tokens the penalties apply to.
    def write_penalty_history(arena, history, ids)
      rows = ids.map do |id|
        history = (history + [id]).last(Sampling::HISTORY)
        unique = history.uniq
        unique.fill(0xffffffff, unique.size...Sampling::HISTORY)
      end
      data = rows.flatten.pack('L<*')
      arena[@penalty_input*4,data.bytesize] = data
      history
    end

    private

    # Consecutive projections of one quantized input into separate outputs
    # need no barrier between them.
    def mark_independent_projections
      @dispatches.each_cons(2) do |a, b|
        next unless [a, b].all? { |kernel, _, _| kernel.is_a?(Integer) && kernel >= KERNELS.size }
        pa, pb = a[2], b[2]
        next unless pa[0, 2] == pb[0, 2] && pa[2] != pb[2] && pa[6].zero? && pb[6].zero?
        a[3] = true
      end
    end

    # Prompt projections of one input (Q/K/V/gate, FFN gate and up) run
    # without barriers between them, so that the small K and V products
    # share the GPU with the others.
    PROMPT_PROJECTIONS = %w[muse_matrix_int8 muse_matrix_swiglu muse_matrix_f16 muse_matrix_f16_swiglu muse_verify_int8 muse_verify_swiglu muse_verify_f16 qwen4_backbone_wmma tile_prompt qwen4_verify_partial muse_verify_rows2 muse_verify_rows4 muse_verify_rows8].freeze
    def build_prompt_schedule
      # Each schedule (the prompt batch, verification widths) fuses its own.
      @fused_stats = {}
      @peak_of = {}
      @expanded_for = @expanded_until = nil
      @unjoined_ops = @dispatches.select { |kernel, _, _, unjoined| kernel == 0 && unjoined }.to_h { |_, _, a| [a.object_id, true] }
      super
      specialize_prompt_ops
      return if ENV['CITRI_JOIN_ALL'] == '1'
      @prompt_dispatches.each_cons(2) do |a, b|
        next unless [a, b].all? { |op| PROMPT_PROJECTIONS.include?(@prompt_kernels.key(op[0])&.first) }
        pa, pb = a[1].unpack('L16'), b[1].unpack('L16')
        next unless pa[0, 2] == pb[0, 2] && pa[2] != pb[2] && pa[6].zero? && pb[6].zero?
        next if [pb[0], pb[1], pb[6], pb[7]].include?(pa[2])
        a[4] = true
      end
    end

    # Each generic op runs in a pipeline of its own (decode_muse_prompt with
    # FIXED_OP), whose code is that op's alone: the first workgroups after a
    # weight stream fetch it from memory (CITRI_MUSE_FIXED_OPS=0 keeps one
    # pipeline for all).
    def specialize_prompt_ops
      return if ENV['CITRI_MUSE_FIXED_OPS'] == '0'
      generic = @prompt_kernels[['decode_muse_prompt', nil, nil]]
      return unless generic
      @prompt_dispatches.each do |op|
        next unless op[0] == generic
        start = op[1].unpack1('L')
        code = @shared_opcodes&.[](start) || @prompt_params.unpack1('L', offset: (start - @prompt_base/16)*64)
        op[0] = prompt_kernel('decode_muse_prompt', [code + 1, 0])
      end
    end

    # llama.cpp's defaults for keys some converters leave out: rotary width
    # the key width, sliding-window layers the full layers' rotary base.
    META_DEFAULTS = { 'rope.dimension_count' => 'attention.key_length', 'rope.freq_base_swa' => 'rope.freq_base' }.freeze
    def meta(key)
      @model.metadata.fetch("muse-glimmer.#{key}") do
        raise KeyError, "key not found: \"muse-glimmer.#{key}\"" unless META_DEFAULTS.key?(key)
        meta(META_DEFAULTS[key])
      end
    end
    def input_width = @emb
    def extra_inputs = @penalty_input ? [[@penalty_input, Sampling::HISTORY]] : []

    # Sampling sees the scaled and capped logits, as llama.cpp's sampler does.
    def select_output(greedy)
      penalties = @sampling&.penalties?
      if @candidates.positive? || penalties
        scale, cap = meta('logit_scale'), meta('final_logit_softcapping')
        record(0, (@output_size+63)/64, 23, @output, @output_size, bits(scale), bits(cap))
      end
      if penalties
        @penalty_input = alloc(Sampling::HISTORY)
        record(0, 1, 42, @output, @penalty_input, bits(@sampling.presence_penalty), bits(@sampling.repetition_penalty))
      end
      return super if @candidates.zero?
      n = @output_size
      pairs = 0
      loop do
        groups = (n+255)/256
        dest = alloc(groups*@candidates*2)
        record(0, groups, 32, @output, dest, n, @candidates, pairs)
        @output = dest
        n = groups*@candidates
        pairs = 1
        break if groups == 1
      end
      @output_size = @candidates*2
    end
    def decode_shader = 'decode_muse'
    def attention_shader = 'muse_attention'
    def tile_formats = TILES
    WAVE32 = (%w[tile_matvec qwen4_backbone_wmma muse_matrix_int8 muse_matrix_swiglu muse_matrix_f16 muse_matrix_f16_swiglu muse_verify_int8 muse_verify_swiglu muse_verify_f16 muse_prompt_attention muse_prompt_attention4 muse_prompt_attention_full muse_prompt_attention_short muse_prompt_attention4_short muse_prompt_attention_full_short] + [2, 4, 8].flat_map { |t| ["muse_verify_rows#{t}", "muse_verify_rows_swiglu#{t}"] }).freeze
    def variant_loader(shader) = WAVE32.include?(shader) ? :add_wave32_variant : super
    # Matrix prompt attention stages each K/V chunk for this many query heads.
    def prompt_attention_waves = 8
    def prompt_attention_kernel = 'muse_prompt_attention'
    def noncausal? = false

    PROMPT_SHADERS = %w[decode_muse_prompt muse_attention_prompt prepare_prompt].freeze
    def prompt_shader(kernel) = PROMPT_SHADERS.fetch(kernel)

    # Op 10 reads the residual, the weighted branch and the branch's RMS factor.
    # Op 10 reads the residual, the weighted branch and the branch's RMS
    # factor; the head ops read and write their own rows.
    HEAD_FIELDS = { 10 => [1,2,3,4], 11 => [1,2,3,6], 23 => [1], 24 => [1,2,4,6], 26 => [1,2,3,4,6], 27 => [1,2,3,5,6], 34 => [1,2,3,5,6], 30 => [1,2], 31 => [1,2,3,5], 33 => [1,2,3,5,6,10],
                    28 => [1,3], 29 => [1,3], 32 => [1,2], 42 => [1,2] }.freeze
    def token_fields(op) = HEAD_FIELDS.fetch(op) { super }

    # Attention advances q, the partials and the position.
    def prompt_fields(kernel, args)
      return [0,3,4] if kernel == 1
      super
    end

    # The kernels that fuse a gate and up pair's SwiGLU and the statistics of
    # its quantization.
    SWIGLU_KERNELS = { 'muse_matrix_int8' => 'muse_matrix_swiglu', 'muse_matrix_f16' => 'muse_matrix_f16_swiglu' }.freeze

    # A projection's path in prompt schedules: :verify_f16, :verify
    # (schedule_verify_projection), :partial, :tile (the generic tiles), or
    # the matrix shader of 128-token panels. prepare_prompt_workspace reserves
    # the buffers of the path that schedule_projection takes.
    def projection_route(first, second, args)
      rows = args[9]
      q4 = TILES.fetch('Q4_K').first
      # The drafter's BF16 tensors, expanded to FP16 at load.
      if @batch.between?(2, 16) && first == 1 && second.zero? && (args[3] % 64).zero? && (rows % 16).zero? &&
         args[6].zero? && args[7].zero? && ENV['CITRI_MUSE_VERIFY_TILE'] != '1'
        return :verify_f16
      end
      # muse_verify_rows reads every compact format (gate and up sharing
      # one); the int8 verification kernels need Q4_K with one scale per
      # super-block.
      shared = first == q4 && shared_scales?(args[4]) && (second.zero? || shared_scales?(args[5]))
      if @batch.between?(2, 16) && first >= 32 && [0, first].include?(second) && (args[3] % 256).zero? &&
         (rows % 32).zero? && args[7].zero? && ENV['CITRI_MUSE_VERIFY_TILE'] != '1' &&
         (shared || @batch <= 8 && ENV['CITRI_MUSE_VERIFY_ROWS'] != '0')
        return :verify
      end
      # Verification widths under eight read each weight once for all rows.
      return :partial if @batch < 8
      unless (@batch % 128).zero? && (rows % 128).zero? && (args[3] % 64).zero? &&
             BACKBONE_FORMATS.include?(first) && [0, first].include?(second)
        return :tile
      end
      # int8 matrix products of the 4-bit codes and per-token activations
      # when every super-block has one scale, else FP16 products of the
      # weights expanded with their block scales (CITRI_MUSE_BACKBONE=1
      # selects qwen4_backbone_wmma for comparison).
      if ENV['CITRI_MUSE_BACKBONE'] || (args[3] % 128).nonzero? then 'qwen4_backbone_wmma'
      elsif shared && (args[3] % 256).zero? then 'muse_matrix_int8'
      else 'muse_matrix_f16'
      end
    end

    # The op 26 after a gate and up pair (the statistics of its SwiGLU
    # output's quantization) when the pair's matrix shader fuses them, else
    # nil. Temporaries recur across layers: pair the projection with the op
    # 26 that follows it.
    def swiglu_stats_op(shader, args)
      return unless SWIGLU_KERNELS.key?(shader) && ENV['CITRI_MUSE_SWIGLU'] != '0'
      sequence = prompt_operations
      at = sequence.index { |op| op[2].equal?(args) }
      stats_op = at && sequence[at+1..].find { |k, _, a| k.is_a?(Integer) && k.zero? && a[1] == args[2] }
      stats_op if stats_op && stats_op[2][0] == 26 && stats_op[2][2..5].all?(&:zero?)
    end

    # Projections of 128-token panels use matrix cores (int8 for Q4_K with
    # one scale per super-block, else FP16). Gate and up run as two products
    # whose rows are then combined.
    def schedule_projection(kernel, groups, args)
      first, second = @variants.key(kernel)
      rows = args[9]
      route = projection_route(first, second, args)
      case route
      when :verify_f16
        params = args.dup
        params[12] = @batch
        @prompt_dispatches << [prompt_kernel('muse_verify_f16', [first, 0]), params.pack('L16'), rows/16, 1]
        return
      when :verify then return schedule_verify_projection(first, second, args)
      when :partial
        params = args.dup
        params[14] = @batch
        @prompt_dispatches << [prompt_kernel('qwen4_verify_partial', [first, second]), params.pack('L16'), groups, 1]
        return
      when :tile then return super
      end
      shader = route
      matrix = prompt_kernel(shader, [first, 0])
      op_args = args
      if shader == 'muse_matrix_f16'
        args = args.dup
        args[0] = expanded_codes(args[1], args[3])
      end
      if second.zero?
        @prompt_dispatches << [matrix, args.pack('L16'), rows/128, @batch/128]
        @expanded_until = @prompt_dispatches.size
        return
      end
      # The FFN's gate and up products, SwiGLU and the statistics of its
      # quantization run as one kernel; the op 26 that follows is dropped.
      # Placement sees op 26's statistics live from op 26 on, so the kernel
      # writes them to a prompt-only buffer, which the op 30 after op 26
      # reads instead.
      if (stats_op = swiglu_stats_op(shader, op_args))
        stats = @swiglu_stats.fetch(rows)
        params = args.dup
        params[10], params[11] = stats, @strides.fetch(stats)
        @prompt_dispatches << [prompt_kernel(SWIGLU_KERNELS.fetch(shader), [first, 0]), params.pack('L16'), rows/64, @batch/128]
        @expanded_until = @prompt_dispatches.size
        @fused_stats[stats_op[2].object_id] = [stats_op[2][6], stats]
        return
      end
      gate, up = @gate_up_rows.fetch(rows)
      [[gate, args[4]], [up, args[5]]].each do |out, weight|
        params = args.dup
        params[2], params[4], params[5] = out, weight, 0
        @prompt_dispatches << [matrix, params.pack('L16'), rows/128, @batch/128]
      end
      @expanded_until = @prompt_dispatches.size
      prompt_op(0, (rows + 63) / 64, [3, gate, up, args[2], rows] + [0]*11, 0, @batch)
    end

    # muse_matrix_f16's activations: the codes of the Q8 blocks at qx as
    # binary16 in one buffer, which projections right after the expansion
    # that read the same blocks share (each dispatch has a barrier after it
    # unless the next one reads none of its output).
    def expanded_codes(qx, cols)
      return @expanded if @expanded_for == qx && @expanded_until == @prompt_dispatches.size
      @prompt_dispatches << [prompt_kernel('muse_expand_codes'), ([qx, @expanded, cols/32] + [0]*13).pack('L16'), (cols/32+63)/64, @batch]
      @expanded_for = qx
      @expanded
    end

    # Verification widths and the drafter's block: muse_verify_int8 reads
    # each weight once for up to 16 token rows. Gate and up run as one
    # SwiGLU dispatch that also writes the statistics of the op 26 after it.
    def schedule_verify_projection(first, second, args)
      rows = args[9]
      params = args.dup
      params[12] = @batch
      # Verification widths: muse_verify_rows walks eight rows per workgroup
      # with decode's access pattern and arithmetic, for the smallest of its
      # token counts that covers the batch. Its integer dot products run on
      # the vector units, which bind at 16 rows (the drafter's block), where
      # muse_verify_int8's matrix products are faster. CITRI_MUSE_VERIFY_ROWS=0
      # selects muse_verify_int8 throughout.
      rows_kernel = @batch <= 8 && ENV['CITRI_MUSE_VERIFY_ROWS'] != '0' && "muse_verify_rows#{'_swiglu' unless second.zero?}#{[2, 4, 8].find { |t| t >= @batch }}"
      if second.zero?
        params[10] = @peak_of.fetch(args[1], 0)
        if rows_kernel
          @prompt_dispatches << [prompt_kernel(rows_kernel, [first, 0]), params.pack('L16'), rows/8, 1]
          return
        end
        @prompt_dispatches << [prompt_kernel('muse_verify_int8', [first, 0]), params.pack('L16'), rows/16, 1]
        return
      end
      sequence = prompt_operations
      at = sequence.index { |op| op[2].equal?(args) }
      stats_op = at && sequence[at+1..].find { |k, _, a| k.is_a?(Integer) && k.zero? && a[1] == args[2] }
      stats_op = nil unless stats_op && stats_op[2][0] == 26 && stats_op[2][2..5].all?(&:zero?)
      raise 'expected the quantization statistics of the SwiGLU output' unless stats_op
      # The quantization after it (no norm) needs only each token's absolute
      # maximum, which the workgroups combine with an atomic maximum; op 34
      # then quantizes from it, and the projection that reads the result
      # clears it for the next layer.
      peaks = @verify_peaks.fetch(rows)
      params[10] = peaks
      @prompt_dispatches << [prompt_kernel(rows_kernel || 'muse_verify_swiglu', [first, 0]), params.pack('L16'), rows/8, 1]
      @fused_stats[stats_op[2].object_id] = [stats_op[2][6], peaks, :peak]
    end

    def prompt_op(kernel, groups, args, first, count)
      # Op 33 reduces a token's statistics in every workgroup, which is
      # cheap for one token; prompt batches run op 30 once per token, then
      # op 27.
      if kernel.zero? && args[0] == 33
        x, b, factor, norm_weight, stats, qx, blocks, eps, width, scale = args[1, 10]
        if @redirected_stats&.first == stats && @redirected_stats.last == :peak
          peaks = @redirected_stats[1]
          @redirected_stats = nil
          @peak_of[qx] = peaks
          prompt_op(0, groups, [34, x, b, factor, norm_weight, peaks, qx] + [0]*9, first, count)
          return
        end
        prompt_op(0, 1, [30, stats, scale, blocks, eps, width] + [0]*10, first, count)
        prompt_op(0, groups, [27, x, b, factor, norm_weight, scale, qx] + [0]*9, first, count)
        return
      end
      if kernel.zero? && (fused = @fused_stats&.[](args.object_id))
        @redirected_stats = fused
        return
      end
      if kernel.zero? && args[0] == 30 && @redirected_stats&.first == args[1]
        _, stats, blocks = @redirected_stats
        args = args.dup
        args[1] = stats
        args[3] = blocks if blocks
        @redirected_stats = nil
      end
      before = @prompt_dispatches.size
      super
      # Ops decode runs without a barrier after them (the V cache write and
      # the query rotation, whose outputs the next ops do not read) run so in
      # prompt schedules too.
      @prompt_dispatches.last[4] = true if @unjoined_ops&.key?(args.object_id) && @prompt_dispatches.size == before+1
    end

    # Matrix prompt attention covers a sliding-window ring in one split and
    # a full cache in splits of FULL_SPLIT slots. Batches of up to 16 rows
    # (verification, the drafter's block) split the cache about 16 ways, so
    # that enough workgroups share the work; shorter ones pad to 16 rows.
    FULL_SPLIT = 8192
    SHORT_SPLITS = 32
    def matrix_prompt_attention? = (@batch % 16).zero? || @batch < 16
    def prompt_split(args)
      positions = args[10].zero? ? @capacity : args[10]
      return ((positions + SHORT_SPLITS - 1) / SHORT_SPLITS + 31) / 32 * 32 if @batch <= 16
      return args[10] unless args[10].zero?
      matrix_prompt_attention? ? FULL_SPLIT : PROMPT_TILE
    end
    def prompt_tiles(args) = ((args[10].zero? ? @capacity : args[10]) + prompt_split(args) - 1) / prompt_split(args)
    def prompt_partial_stride(args) = args[6] * args[7] * prompt_tiles(args) * (args[5] + 2)

    # The prompt rows whose attention partials one buffer holds at a time.
    def prompt_partial_slots(stride)
      slots = (PROMPT_PARTIAL_BYTES / (stride * 4)).clamp(1, @batch)
      matrix_prompt_attention? ? [slots / 16 * 16, 16].max : slots
    end

    # The prompt parameters follow the arena's last reservation, so reserve
    # the prompt-only buffers before scheduling.
    def prepare_prompt_workspace
      # muse_matrix_f16's activations (reserved before the prompt parameters,
      # which follow the arena's words).
      if (@batch % 128).zero? && @weights.each_value.any? { |o, t, _| t.dims.size == 2 && BACKBONE_FORMATS.include?(TILES[t.type]&.first) && !shared_scales?(o) }
        @expanded ||= reserve(@batch * [meta('feed_forward_length'), @emb].max / 2)
      end
      @gate_up_rows = {}
      @swiglu_stats = {}
      @verify_peaks = {}
      # Attention partials outlive this schedule's preparation: schedules
      # with the same stride and slot count (the verification widths, all
      # at sixteen slots) share them, as only one runs at a time. A buffer
      # per width took 1.2 GiB more over the layer groups.
      @prompt_partials ||= {}
      @dispatches.each do |kernel, _, args|
        next unless kernel.is_a?(Integer)
        if kernel == 1
          stride = prompt_partial_stride(args)
          slots = prompt_partial_slots(stride)
          @prompt_partials[[stride, slots]] ||= begin
            buffer = reserve(stride * slots)
            @strides[buffer] = stride
            @partial_slots[buffer] = slots
            buffer
          end
        elsif kernel >= KERNELS.size && !args[5].zero?
          # Only the buffers of the pair's path (projection_route).
          rows = args[9]
          route = projection_route(*@variants.key(kernel), args)
          if route == :verify
            # Zero at setup; muse_verify_int8 clears them after each use.
            @verify_peaks[rows] ||= reserve(64*@batch).tap { |b| @strides[b] = 64; @zero << [b, 64*@batch] }
          elsif route.is_a?(String) && swiglu_stats_op(route, args)
            @swiglu_stats[rows] ||= reserve(rows/16*@batch).tap { |b| @strides[b] = rows/16 }
          elsif route.is_a?(String)
            @gate_up_rows[rows] ||= [reserve(rows*@batch), reserve(rows*@batch)].each { |b| @strides[b] = rows }
          end
        end
      end
    end

    # Each prompt token reads its own cache prefix in tiles of PROMPT_TILE
    # positions, for as many tokens at a time as the partials allow.
    def schedule_prompt_attention(groups, args, heads, merge)
      tiles = prompt_tiles(args)
      stride = prompt_partial_stride(args)
      partial = @prompt_partials.fetch([stride, prompt_partial_slots(stride)])
      slots = @partial_slots.fetch(partial)
      if matrix_prompt_attention?
        q, k, v, _, pos, _, kvheads, repeat, _, _, ring, window = args
        heads_total = kvheads * repeat
        split = prompt_split(args)
        kernel = ring.zero? ? 'muse_prompt_attention_full' : prompt_attention_kernel
        # Short batches build the queries in registers.
        kernel = prompt_kernel(@batch <= 16 ? "#{kernel}_short" : kernel, [0, 0])
        collect = merge.dup
        collect[1], collect[6], collect[7] = partial, tiles, split
        if @batch <= 16
          # Short batches size their splits from the batch's last position.
          split = 0
          collect[7], collect[11], collect[12], collect[13] = 1, 1, pos+@batch-1, ring
        end
        (0...@batch).step(slots) do |first|
          count = [slots, @batch-first].min
          params = [q, k, v, partial, pos, heads_total, kvheads, tiles, split, ring, window, first, @batch, noncausal? ? 1 : 0]
          # Up to eight tokens, a short kernel's wave covers two query heads.
          head_groups = heads_total/prompt_attention_waves/(@batch <= 8 ? 2 : 1)
          @prompt_dispatches << [kernel, params.fill(0, params.size...16).pack('L16'), [tiles, head_groups], (count+15)/16]
          # Op 31 merges a head's few splits in one workgroup. Short batches
          # (verification, the drafter) split 16 ways and keep op 13.
          if collect[0] == 13 && @batch > 16
            prompt_op(0, heads_total, [31, *collect.drop(1)], first, count)
          else
            prompt_op(0, heads, collect, first, count)
          end
        end
        return
      end
      chunks = (prompt_split(args) + 31) / 32
      tiled = args.dup
      tiled[3], tiled[8], tiled[9] = partial, tiles, chunks
      collect = merge.dup
      collect[1], collect[6], collect[7] = partial, tiles, 32*chunks
      (0...@batch).step(slots) do |first|
        count = [slots, @batch-first].min
        prompt_op(1, [tiles, groups.last], tiled, first, count)
        prompt_op(0, heads, collect, first, count)
      end
    end

    # Whether the Q4_K weights at a tensor offset share one scale and one
    # minimum across each super-block's eight sub-blocks (Muse Glimmer's
    # INT4 checkpoints), checked once per file and tensor.
    SHARED_SCALES = {}
    def shared_scales?(offset)
      t = weight_tensor(offset)
      return false unless t&.type == 'Q4_K'
      path = weight_source(offset)
      SHARED_SCALES.fetch([path, t.name]) { SHARED_SCALES[[path, t.name]] = Weights.shared_q4k_scales?(path, t) }
    end

    def weight_tensor(offset) = @weights.each_value.find { |o, _| o == offset }&.[](1)
    def weight_source(_offset) = @model.path

    def weight_row_bytes(t, expand)
      raise "unsupported weight format #{t.type} in #{t.name}" if expand
      Weights.row_size(t)
    end

    def upload_extra_parameters(arena)
      arena[@ones*4, @emb*4] = [1.0].pack('e') * @emb if @ones
    end

    # A branch normalized with its weight for the residual stream: block sums
    # of squares in parallel, then one RMS factor. Returns [weighted, factor].
    def branch_norm(x, name)
      blocks = @emb / 32
      weighted, qx, sums, inv = alloc(@emb), alloc(10 * blocks), alloc(blocks), alloc(1)
      branch_weight = weight(name + '.weight').first
      record(2, blocks, x, 0, 0, branch_weight, weighted, qx, sums)
      record(0, 1, 12, sums, inv, blocks, @emb, bits(POST_NORM_EPS))
      @branch_ops[weighted] = [@dispatches[-2], x, branch_weight]
      [weighted, inv]
    end

    # The model's activation quantization (int8, one scale per token) of a
    # norm's output, after adding a normalized branch to the residual stream
    # (op 26 block statistics, then op 33: in prompt batches op 30 the
    # token's scale and op 27 quantization). Returns [residual, Q8 input];
    # the Q8 input stands for the normalized vector in the projections.
    def input_norm(x, branch, name)
      raise ArgumentError, "quantized widths must be multiples of 256, not #{@emb}" unless (@emb % 256).zero?
      blocks = @emb / 32
      h = branch ? alloc(@emb) : 0
      stats, qx = alloc(2 * blocks), alloc(10 * blocks)
      b, factor = branch || [0, 0]
      norm_weight = weight(name + '.weight').first
      record(0, @emb / 256, 26, x, b, factor, h, norm_weight, stats)
      record(0, @emb / 256, 33, x, b, factor, norm_weight, stats, qx, blocks, @eps, @emb, alloc(2))
      @quantized[qx] = qx
      # Decode runs the branch norm, the residual addition and quantization
      # as one workgroup (muse_norm_scalar) when its four ops are consecutive
      # in this graph.
      first, branch_x, branch_weight = @branch_ops[b] if branch
      if first && @dispatches[-4].equal?(first) && @emb <= NORM_UNIT_WIDTH
        @norm_units << [first, @dispatches.last, 4, [branch_x, branch_weight, x, h, norm_weight, qx, bits(POST_NORM_EPS), @eps, @emb]]
      end
      [branch ? h : x, qx]
    end

    # The widest row muse_norm_scalar handles.
    NORM_UNIT_WIDTH = 8192

    # OPS with each norm unit's run of generic ops replaced by its
    # muse_norm_scalar dispatch (addresses through RESOLVE, once placed).
    # ROWS > 1: verification windows and the drafter's block, as direct
    # dispatches with one workgroup row per token row.
    def fuse_norm_units(ops, resolve = nil, rows: 1)
      return ops if @norm_units.empty?
      starts = @norm_units.to_h { |first, last, count, params| [first.object_id, [last, count, params]] }
      kernel = prompt_kernel('muse_norm_scalar')
      result = []
      i = 0
      while i < ops.size
        last, count, params = starts[ops[i].object_id]
        unless last
          result << ops[i]
          i += 1
          next
        end
        raise 'norm unit ops were rewritten' unless ops[i+count-1].equal?(last)
        params = params.map(&resolve) if resolve
        if rows == 1
          result << [kernel, 1, params + Array.new(16 - params.size, 0)]
        else
          # Token-local operands: the branch, residual, sum and Q8 out.
          strides = [params[0], params[2], params[3], params[5]].map { |addr| addr.zero? ? 0 : @strides.fetch(addr) }
          result << [:direct, nil, [kernel, (params + strides).fill(0, 13...16).pack('L16'), 1, rows]]
        end
        i += count
      end
      result
    end

    # Verification windows and the drafter's block run the norm units too.
    def prompt_operations
      return super unless @batch.between?(2, 16)
      fuse_norm_units(super, rows: @batch)
    end

    def extra_placement_schedules
      fused = fuse_norm_units(@dispatches)
      fused.equal?(@dispatches) ? [] : [['decode', fused]]
    end

    # The model's activation quantization of a projection input.
    def quantize_input(x, cols)
      raise ArgumentError, "quantized widths must be multiples of 256, not #{cols}" unless (cols % 256).zero?
      stats, qx = alloc(2 * cols / 32), alloc(10 * cols / 32)
      record(0, cols / 256, 26, x, 0, 0, 0, 0, stats)
      record(0, cols / 256, 33, x, 0, 0, 0, stats, qx, cols / 32, 0, cols, alloc(2))
      # One workgroup reading a wider row (the FFN's 19,968) takes longer than
      # the two ops.
      @norm_units << [@dispatches[-2], @dispatches.last, 2, [0, 0, x, 0, 0, qx, 0, 0, cols]] if cols <= NORM_UNIT_WIDTH
      qx
    end

    def add_normalized(residual, branch)
      weighted, inv = branch
      y = alloc(@emb)
      record(0, (@emb + 63) / 64, 10, residual, weighted, y, inv, @emb)
      y
    end

    # llama.cpp RMS-normalizes the token embeddings without a weight.
    def embedding_norm(x)
      @ones ||= reserve(@emb)
      out = alloc(@emb)
      record(0, 1, 0, x, @ones, out, @emb, @eps)
      out
    end

    def sliding?(layer) = meta('attention.sliding_window_pattern').fetch(layer) == 1

    # A layer leaves its normalized FFN branch pending, so that the next
    # layer's attention norm also adds it. The group's last layer adds it.
    def build_layer(x, layer)
      @layer = layer
      x = embedding_norm(x) if layer.zero?
      h, y = input_norm(x, @pending, 'attn_norm')
      layer_input(h, layer)
      h, y = input_norm(h, branch_norm(attention(y), 'post_attention_norm'), 'ffn_norm')
      ffn = fused_projection(y, weight('ffn_gate.weight'), second: weight('ffn_up.weight'))
      @pending = branch_norm(matrix('ffn_down', ffn), 'post_ffw_norm')
      return h unless layer == @last_layer
      @checkpoints[layer] = add_normalized(h, @pending)
    end

    # The model's cache formats. Sliding-window rings of `ring` slots hold
    # values rounded to BF16 as FP16 (op 28): keys key-major, values in
    # blocks of 16 slots, channel-major within a block, zeroed at setup so
    # that unwritten slots weigh nothing. Full caches hold 4-bit asymmetric
    # groups of 32 channels, five words each (op 29), at every position for
    # prompt-cache transfers.
    def write_attention_cache(vec, blocks, ring, value: false)
      if ring.zero?
        cache = reserve(@capacity * blocks * 5)
        @kv_layout << [cache, blocks * 5, 1]
        record(0, (blocks + 1) / 2, 29, vec, cache, @position, blocks)
      else
        cache = ring_cache(vec, blocks*32, ring, @position, value)
      end
      cache
    end

    # Allocations round up to whole 32-slot chunks, which prompt attention
    # loads as tiles.
    # 16-byte alignment lets prompt attention copy them in vector units.
    def ring_cache(vec, values, ring, position, value, cache = nil)
      cache ||= begin
        @words = (@words + 3) & ~3
        state((ring + 31) / 32 * 32 * values / 2)
      end
      record(0, (values + 63) / 64, 28, vec, cache, position, values, ring, value ? 1 : 0)
      cache
    end

    # The residual stream entering a layer, for subclasses that read it.
    def layer_input(h, layer); end

    def head_input(x) = input_norm(x, nil, 'output_norm').last
    def rms_eps = meta('attention.layer_norm_rms_epsilon')

    def attention(x)
      dim, heads, kvheads = %w[key_length head_count head_count_kv].map { |k| meta("attention.#{k}") }
      raise 'unsupported attention geometry' unless dim == 128 && meta('attention.value_length') == dim && heads % kvheads == 0 && (heads/kvheads) % 8 == 0
      q = matrix('attn_q', x)
      k = matrix('attn_k', x)
      v = matrix('attn_v', x)
      gate = matrix('attn_gate', x)
      sliding = sliding?(@layer)
      window = sliding ? meta('attention.sliding_window') : 0
      ring = sliding ? [@capacity, window + RING_SLACK].min : 0
      rot = sliding ? meta('rope.dimension_count') : 0
      freq = sliding ? meta('rope.freq_base_swa') : meta('rope.freq_base')
      blocks = kvheads * dim / 32
      # Only the K cache write depends on another of these four ops.
      vc = write_attention_cache(v, blocks, ring, value: true)
      @dispatches.last[3] = true
      qrot, krot = [[q, heads, 'q'], [k, kvheads, 'k']].map do |vec, n, name|
        y = alloc(dim * n)
        record(0, n, 5, vec, weight("attn_#{name}_norm.weight").first, y, dim, dim, rot, @position, @eps, bits(freq))
        y
      end
      @dispatches[-2][3] = true
      kc = write_attention_cache(krot, blocks, ring)
      # Longer caches give each workgroup more 32-position chunks, which keeps
      # the merge short while about 96 tiles per group of eight query heads
      # stay busy.
      positions = sliding ? ring : @capacity
      chunks = ((positions + 31) / 32 / 96.0).ceil.clamp(1, 8)
      tiles = (positions + 32*chunks - 1) / (32*chunks)
      stride = heads * tiles * (dim + 2)
      # Layers run in order, so a group's layers share one workspace per size.
      partial = (@attention_workspaces ||= {})[stride] ||= attention_workspace(stride, 1)
      @strides[partial] = stride
      @partial_slots[partial] = 1
      out = alloc(dim * heads)
      record(1, [tiles, heads/8], qrot, kc, vc, partial, @position, dim, kvheads, heads/kvheads, tiles, chunks, ring, window)
      record(0, heads * (dim/16), 13, partial, gate, out, dim, @position, tiles, 32*chunks)
      matrix('attn_output', out)
    end
  end
end
