require_relative 'r9700/base'
require_relative 'r9700/core'
require_relative 'r9700/models'
require_relative 'r9700/images'
require_relative 'r9700/muse_chat'
require_relative 'r9700/muse_prompt_cache'

class Citri::Engine::MuseGlimmer15::R9700
  include Citri::OpenAI

  def self.valid_options
    {
      '-m, --model SPEC' => "#{Models::DEFAULT} or unsloth:UD-QUANT (#{Models::UNSLOTH_QUANTS.join(', ')}), downloaded from the Hugging Face Hub, or a local GGUF (default #{Models::DEFAULT})",
      '--context-size N' => 'Context capacity in tokens (default 262144, or less to fit in GPU memory)',
      '--gpu INDEX' => 'Vulkan GPU index (default: first R9700 on RADV)',
      '--draft FILE' => 'Use this DFlash drafter GGUF (default: the preset\'s)',
      '--disable-draft' => 'Decode without a drafter',
      '--mmproj FILE' => 'Accept images, encoded with this vision projector GGUF (default: the preset\'s)',
      '--disable-vision' => 'Accept no images',
      '--model-id NAME' => 'Model ID reported by the API (default: the GGUF general.name)',
      '--max-output-tokens N' => 'Output token cap (default remaining context)',
      '--seed N' => 'Sampling seed (default random per request)',
      '--reasoning LEVEL' => "Reasoning strength: #{MuseSampling::EFFORTS.join(', ')} (default #{MuseSampling::DEFAULT_EFFORT})",
      '--temperature N' => 'Sampling temperature (default from the GGUF, 1.0; 0 for greedy)',
      '--reasoning-temperature N' => 'Temperature of messages to self (defaults to --temperature)',
      '--top-p P' => 'Nucleus probability (default from the GGUF, 0.95)',
      '--top-k K' => 'Candidate count from 1 to 64 (default from the GGUF, 64)',
      '--min-p P' => 'Minimum probability relative to the most likely token (default 0)',
      '--presence-penalty N' => 'Presence penalty for recent tokens (default 0)',
      '--repetition-penalty N' => 'Repetition penalty for recent tokens (default 1)',
      '--cache-sessions N' => 'Cached sessions including the active one (default 4)',
      '--cache-storage MODE' => 'Prompt cache storage: file or ram (default ram)',
      '--cache-size MIB' => 'Prompt cache budget in MiB (default 4096)'
    }
  end

  attr_reader :model_id, :context_size, :default_seed, :max_output_tokens

  # Options arrive as strings from the command line; Ruby callers may pass
  # numbers and symbols.
  # share_drafter: true makes the drafter share GPU memory with prefill even
  # when everything fits (for tests).
  def initialize(model: Models::DEFAULT, context_size: nil, gpu: nil, draft: nil, vision: nil, mmproj: nil, model_id: nil, max_output_tokens: nil, seed: nil,
                 reasoning: MuseSampling::DEFAULT_EFFORT, temperature: nil, reasoning_temperature: nil, top_p: nil, top_k: nil,
                 min_p: nil, presence_penalty: nil, repetition_penalty: nil, cache_sessions: 4, cache_storage: :ram, cache_size: 4096,
                 share_drafter: false)
    explicit = !context_size.nil?
    @context_size = integer('context-size', context_size) if explicit
    raise ArgumentError, 'draft must be a file, enabled or disabled' unless [nil, true, false].include?(draft) || draft.is_a?(String)
    raise ArgumentError, 'vision must be enabled or disabled' unless [nil, true, false].include?(vision)
    model, draft, mmproj = Models.resolve(model, draft, vision, mmproj)
    gpu_index = integer('gpu', gpu) if gpu
    raise ArgumentError, 'GPU index must be nonnegative' if gpu_index&.negative?
    raise ArgumentError, 'draft file not found' if draft && !File.file?(draft)
    raise ArgumentError, 'mmproj file not found' if mmproj && !File.file?(mmproj)
    unless MuseSampling::EFFORTS.include?(reasoning)
      raise ArgumentError, "Muse Glimmer reasoning must be one of #{MuseSampling::EFFORTS.join(', ')}"
    end
    @max_output_tokens = integer('max-output-tokens', max_output_tokens) if max_output_tokens
    raise ArgumentError, 'max-output-tokens must be positive' if @max_output_tokens && !@max_output_tokens.positive?
    @default_seed = integer('seed', seed) if seed
    sessions = integer('cache-sessions', cache_sessions)
    raise ArgumentError, 'cache-sessions must be positive' unless sessions.positive?
    storage = cache_storage.to_sym
    raise ArgumentError, 'cache-storage must be file or ram' unless %i[file ram].include?(storage)
    budget = integer('cache-size', cache_size)
    raise ArgumentError, 'cache-size must be nonnegative' if budget.negative?
    @sampling_options = {temperature: temperature, reasoning_temperature: reasoning_temperature, top_p: top_p, min_p: min_p,
                         presence_penalty: presence_penalty, repetition_penalty: repetition_penalty}
                        .compact.transform_values { |v| Float(v) }
    @sampling_options[:top_k] = integer('top-k', top_k) if top_k
    @reasoning = reasoning
    @model = GGUF.new(model)
    raise ArgumentError, 'expected a muse-glimmer checkpoint' unless @model.metadata['general.architecture'] == 'muse-glimmer'
    maximum = @model.metadata.fetch('muse-glimmer.context_length')
    raise ArgumentError, "context size must be between 1 and #{maximum}" if explicit && !@context_size.between?(1, maximum)
    requested = explicit ? @context_size : [DEFAULT_CONTEXT, maximum].min
    @defaults = MuseSampling.new(model: @model, draft: draft, **@sampling_options)
    @model_id = model_id || @model.metadata.fetch('general.name', File.basename(model, '.gguf'))
    @draft = draft
    @vocab = Vocab.open(model)
    # Longest first, the order in which llama.cpp matches them.
    @specials = Vocab.specials(@vocab).sort_by { |_, text, _| -text.bytesize }
    @message_start, @message_body, @message_end = %w[<|start|> <|message|> <|eom|>].map { |s| Vocab.tokens(@vocab, s, true, false).fetch(0) }
    @image_token = Vocab.tokens(@vocab, MuseChat::IMAGE_TOKEN, true, false).fetch(0)
    @images = Images.new(mmproj, @vocab, @model.metadata.fetch('muse-glimmer.embedding_length'), gpu: true) if mmproj
    build = plan_memory(draft, gpu_index, requested, explicit, share_drafter)
    @context_size = build.capacity
    @cache = MusePromptCache.new(@model, @vocab, @context_size, draft: draft, gpu_index: gpu_index, sessions: sessions,
                                 ram_mib: budget, storage: storage, images: @images, image_token: @image_token,
                                 share_drafter: build.share, build: build)
    @cache.allocate(@defaults)
    if @images&.gpu? && (room = @cache.room_for_images) < @images.gpu_bytes
      warn "warning: images need #{@images.gpu_bytes / 2**20} MiB of GPU memory and #{room / 2**20} MiB can be made free; " \
           'requests with images will be refused'
    end
  end

  DEFAULT_CONTEXT = 262_144

  # The graphs that fit any request (MusePromptCache.plan), with a warning
  # when the drafter shares GPU memory or the context is smaller than asked.
  def plan_memory(draft, gpu_index, requested, explicit, share_drafter)
    draft_model = GGUF.new(draft) if draft
    available = Compute.vram_available(gpu_index)
    build, how = MusePromptCache.plan(@model, draft_model, requested, explicit: explicit, available: available)
    if share_drafter && !build.share
      build = MusePromptCache.build(@model, draft_model, build.capacity, share: true)
      how = :shared
    end
    case how
    when :shared
      warn "warning: the drafter shares GPU memory with prefill to fit a context of #{build.capacity} tokens; " \
           'first tokens come about 0.2 s later'
    when :reduced
      warn "warning: the context is #{build.capacity} tokens, not #{requested}, to fit in GPU memory " \
           "(#{available / 2**20} MiB free)#{'; the drafter shares GPU memory with prefill' if build.share}"
    end
    build
  end
  private :plan_memory

  def close
    @cache&.close
    @images&.close
    Vocab.close(@vocab) if @vocab
  end

  def properties
    {model_path: File.basename(@model.path),
     modalities: {vision: !!@images, audio: false, video: false},
     chat_template: @model.metadata['tokenizer.chat_template'],
     chat_template_caps: {reasoning_effort_levels: MuseSampling::EFFORTS},
     default_generation_settings: {n_ctx: @context_size, params: {reasoning_effort: @reasoning, seed: @default_seed || -1,
       n_predict: @max_output_tokens || -1, temperature: @defaults.temperature, reasoning_temperature: @defaults.reasoning_temperature,
       top_k: @defaults.top_k, top_p: @defaults.top_p, min_p: @defaults.min_p,
       presence_penalty: @defaults.presence_penalty, repeat_penalty: @defaults.repetition_penalty}}}
  end

  Prepared = Struct.new(:ids, :sampling, :conversation) do
    def prompt_tokens = ids.size
  end

  def prepare(request)
    data = request.data
    if request.chat
      kwargs = data.fetch('chat_template_kwargs', {})
      raise ArgumentError, 'expected a chat_template_kwargs object' unless kwargs.is_a?(Hash)
      # The Muse template reads reasoning_effort and ignores enable_thinking.
      effort = @reasoning
      effort = kwargs['reasoning_effort'] if kwargs['reasoning_effort']
      effort = data['reasoning_effort'] if data['reasoning_effort']
    end
    sampling = MuseSampling.new(model: @model, draft: @draft, **@sampling_options.merge(request.sampling))
    conversation = MuseChat.new(data['messages'], data.fetch('tools',[]), data.fetch('tool_choice','auto'), reasoning: effort) if request.chat
    text = request.chat ? conversation.prompt : data['prompt']
    raise ArgumentError, 'expected a nonempty text prompt' unless text.is_a?(String) && !text.empty?
    ids = request.chat ? Chat.tokens(@vocab, @specials, text) : Vocab.tokens(@vocab, text)
    ids = with_images(ids, conversation.images) if request.chat
    Prepared.new(ids, sampling, conversation)
  end

  # A Muse Glimmer turn is a series of messages, each a header naming its
  # recipient, <|message|>, and a body ending at <|eom|> (or <|eot|>, which
  # ends generation). Messages to self are reasoning, to commentary or the
  # user content, and to a tool (with tools in a chat) function calls. Raw
  # completions stream every token.
  def complete(prepared, request, limit, timings)
    ids, conversation, stops = prepared.ids, prepared.conversation, request.stops
    output = nil
    header = conversation ? +''.b : nil
    call_bytes = nil
    calls = 0
    text = proc { |field| Output.new(stops) { |s| yield field, s } }
    output = text.call(:content) unless conversation
    finish = lambda do
      if call_bytes
        body = call_bytes.force_encoding('UTF-8').scrub
        if (call = conversation.parse_call(body))
          yield :tool_calls, [call.merge(index: calls)]
          calls += 1
        else
          content = text.call(:content)
          throw :stop, 'stop' unless content.write(body)
          content.finish
        end
        call_bytes = nil
      end
      output&.finish
      output = nil
    end
    reason = catch(:stop) do
      @cache.generate(ids, limit, sampling: prepared.sampling, seed: request.seed, reuse: request.reuse, key: request.cache_key,
                      timings: timings) do |id|
        timings.record_token
        if conversation && id == @message_body && header
          recipient = header.force_encoding('UTF-8').scrub[/\bto=(\S+)/, 1] || 'user'
          header = nil
          if %w[self commentary user].include?(recipient) || conversation.tools.empty?
            output = text.call(recipient == 'self' ? :reasoning_content : :content)
          else
            call_bytes = +''.b
          end
        elsif conversation && (id == @message_end || id == @message_start)
          finish.call
          header = id == @message_start ? +''.b : nil
        elsif header
          header << Vocab.piece(@vocab, id)
        elsif call_bytes
          call_bytes << Vocab.piece(@vocab, id)
        elsif output
          throw :stop, 'stop' unless output.write(Vocab.piece(@vocab, id))
        end
      end
      finish.call
      if timings.predicted_n == limit
        'length'
      elsif calls.positive?
        'tool_calls'
      else
        'stop'
      end
    end
    [reason, @cache.cached_tokens]
  end

  private

  def integer(name, value)
    value.is_a?(Integer) ? value : Integer(value, 10)
  rescue ArgumentError, TypeError
    raise ArgumentError, "#{name} must be an integer"
  end

  # Each <|patch|> of an image part becomes that image's tokens.
  def with_images(ids, images)
    return ids if images.empty?
    raise ArgumentError, 'images need a server started with --mmproj' unless @images
    raise ArgumentError, 'image markers do not match the images' unless ids.count(@image_token) == images.size
    # Encoding on the GPU may take the drafter's memory (MusePromptCache#make_room),
    # so it waits for any generation to end.
    expanded = SLOT.synchronize { images.map { |bytes| @images.ids(bytes) } }
    ids.flat_map { |id| id == @image_token ? expanded.shift : id }
  end
end
