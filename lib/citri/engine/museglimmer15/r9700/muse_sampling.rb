require_relative 'base'
require_relative 'sampling'

class Citri::Engine::MuseGlimmer15::R9700
  # Muse Glimmer's reasoning strengths, sampling defaults and chat format,
  # as its GGUF and chat template give them.
  class MuseSampling < Sampling
    STRENGTHS = { 'low' => 8, 'medium' => 32, 'high' => 256, 'xhigh' => 512 }.freeze
    EFFORTS = STRENGTHS.keys.freeze
    DEFAULT_EFFORT = 'xhigh'.freeze
    CUTOFF_DATE = '2026-02-28'.freeze
    # The chat template's system message without a caller's system prompt.
    RECIPIENTS = <<~TEXT.chomp.freeze
      Use the appropriate recipient for each message:

      - "self": private reasoning and tool planning.
      - "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.
      - "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.

      # Valid recipients: "self", "commentary", "user".
    TEXT

    def self.preformatted?(text) = text.start_with?('<|start|>', '<|begin_of_text|>')

    def self.for_prompt(text, model:, raw_prompt: false, reasoning: nil, **options)
      raise ArgumentError, '--raw-prompt and --reasoning cannot be combined' if raw_prompt && reasoning
      reasoning ||= DEFAULT_EFFORT unless raw_prompt || preformatted?(text)
      new(model: model, reasoning: reasoning, **options)
    end

    def initialize(model:, reasoning: nil, draft: nil, temperature: nil, top_p: nil, top_k: nil, presence_penalty: nil, **options)
      unless reasoning.nil? || EFFORTS.include?(reasoning)
        raise ArgumentError, "Muse Glimmer reasoning must be one of #{EFFORTS.join(', ')}"
      end
      meta = model.metadata
      super(temperature: temperature || meta.fetch('general.sampling.temp', 1.0),
            top_p: top_p || meta.fetch('general.sampling.top_p', 1.0),
            top_k: top_k || meta.fetch('general.sampling.top_k', 64),
            presence_penalty: presence_penalty || 0.0, **options)
      @reasoning = reasoning
    end

    # Plain text becomes one user turn, escaped as the template escapes it.
    # A preformatted chat keeps its turns; a reasoning level replaces its
    # system message's strength.
    def format_prompt(text)
      return text unless @reasoning
      strength = "Reasoning strength: #{STRENGTHS.fetch(@reasoning)}."
      unless MuseSampling.preformatted?(text)
        user = text.gsub('<|', '< |').gsub('<image>', '< image>').gsub('<video>', '< video>')
        return "<|start|>system<|message|>#{system_message(strength)}<|eot|><|start|>user<|message|>#{user}<|eot|><|start|>assistant"
      end
      raise ArgumentError, 'reasoning expects a system message with a reasoning strength' unless text.match?(/Reasoning strength: \d+\./)
      text = text.sub(/Reasoning strength: \d+\./, strength)
      text += '<|start|>assistant' if text.end_with?('<|eot|>')
      raise ArgumentError, 'reasoning expects a complete chat turn or an empty assistant prefix' unless text.end_with?('<|start|>assistant')
      text
    end

    def system_message(strength)
      ['You are an open source large language model trained by Meta Superintelligence Labs',
       "Knowledge cutoff: #{CUTOFF_DATE}.", "Current date: #{Time.now.strftime('%Y-%m-%d')}.",
       strength, RECIPIENTS].join("\n\n")
    end

    # The reasoning temperature applies to messages addressed to "self". A
    # message's header, up to <|message|>, names its recipient.
    def for_generation(vocab, ids)
      return self if @reasoning_temperature.nil? || @reasoning_temperature == @temperature
      dup.track(vocab)
    end

    protected def track(vocab)
      @vocab = vocab
      @marks = %w[<|message|> <|eom|> <|eot|> <|start|>].to_h { |t| [Vocab.tokens(vocab, t, true, false).fetch(0), t] }
      @answer_temperature = @temperature
      @header = +''
      self
    end

    def after_token(id)
      return self unless @vocab
      case @marks[id]
      when '<|message|>'
        @temperature = @header&.match?(/\bto=self\b/) ? @reasoning_temperature : @answer_temperature
        @header = nil
      when '<|eom|>', '<|eot|>', '<|start|>'
        @temperature = @answer_temperature
        @header = +''
      else
        @header << Vocab.piece(@vocab, id) if @header
      end
      self
    end

    def greedy_throughout? = [@answer_temperature || @temperature, @reasoning_temperature || @temperature].all?(&:zero?)
  end
end
