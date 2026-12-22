require 'minitest/autorun'
require 'minitest/mock'
require_relative '../lib/citri/engine/museglimmer15/r9700/native'
require_relative '../lib/citri/engine/museglimmer15/r9700/muse_sampling'

class MuseSamplingTest < Minitest::Test
  Model = Struct.new(:metadata)
  MODEL = Model.new({ 'general.sampling.temp' => 1.0, 'general.sampling.top_p' => 0.95, 'general.sampling.top_k' => 64 })

  def test_defaults_come_from_the_gguf
    settings = Citri::Engine::MuseGlimmer15::R9700::MuseSampling.new(model: MODEL, reasoning: 'xhigh')
    assert_equal [1.0, 0.95, 64, 0.0, 1.0], [settings.temperature, settings.top_p, settings.top_k,
                                              settings.presence_penalty, settings.repetition_penalty]
    settings = Citri::Engine::MuseGlimmer15::R9700::MuseSampling.new(model: MODEL, temperature: 0.6, top_p: 0.9, top_k: 20, presence_penalty: 0.5)
    assert_equal [0.6, 0.9, 20, 0.5], [settings.temperature, settings.top_p, settings.top_k, settings.presence_penalty]
  end

  def test_reasoning_levels_are_the_templates
    %w[low medium high xhigh].each { |level| Citri::Engine::MuseGlimmer15::R9700::MuseSampling.new(model: MODEL, reasoning: level) }
    assert_raises(ArgumentError) { Citri::Engine::MuseGlimmer15::R9700::MuseSampling.new(model: MODEL, reasoning: 'off') }
    assert_equal 'xhigh', Citri::Engine::MuseGlimmer15::R9700::MuseSampling.for_prompt('Hi', model: MODEL).instance_variable_get(:@reasoning)
    assert_nil Citri::Engine::MuseGlimmer15::R9700::MuseSampling.for_prompt('Hi', model: MODEL, raw_prompt: true).instance_variable_get(:@reasoning)
  end

  def test_plain_text_becomes_an_escaped_user_turn
    prompt = Citri::Engine::MuseGlimmer15::R9700::MuseSampling.new(model: MODEL, reasoning: 'low').format_prompt("a <|eot|> <image>\n")
    system = prompt[/\A<\|start\|>system<\|message\|>(.*?)<\|eot\|>/m, 1]
    assert_equal ['You are an open source large language model trained by Meta Superintelligence Labs',
                  'Knowledge cutoff: 2026-02-28.', "Current date: #{Time.now.strftime('%Y-%m-%d')}.",
                  'Reasoning strength: 8.'], system.split("\n\n").first(4)
    assert system.end_with?('# Valid recipients: "self", "commentary", "user".')
    assert prompt.end_with?("<|start|>user<|message|>a < |eot|> < image>\n<|eot|><|start|>assistant")
  end

  def test_preformatted_chat_keeps_its_turns
    chat = "<|start|>system<|message|>Reasoning strength: 512.<|eot|><|start|>user<|message|>Hi<|eot|>"
    assert_same chat, Citri::Engine::MuseGlimmer15::R9700::MuseSampling.for_prompt(chat, model: MODEL).format_prompt(chat)
    high = Citri::Engine::MuseGlimmer15::R9700::MuseSampling.for_prompt(chat, model: MODEL, reasoning: 'high')
    assert_equal chat.sub('512', '256') + '<|start|>assistant', high.format_prompt(chat)
    assert_raises(ArgumentError) { high.format_prompt('<|start|>user<|message|>Hi<|eot|>') }
  end

  def test_reasoning_temperature_follows_the_recipient
    marks = { '<|message|>' => 1, '<|eom|>' => 2, '<|eot|>' => 3, '<|start|>' => 4 }
    pieces = { 10 => ' to=', 11 => 'self', 12 => 'user', 13 => 'text' }
    settings = Citri::Engine::MuseGlimmer15::R9700::MuseSampling.new(model: MODEL, temperature: 0.8, reasoning_temperature: 0.4)
    refute settings.greedy_throughout?
    Citri::Engine::MuseGlimmer15::R9700::Vocab.stub(:tokens, ->(_, text, *) { [marks.fetch(text)] }) do
      Citri::Engine::MuseGlimmer15::R9700::Vocab.stub(:piece, ->(_, id) { pieces.fetch(id) }) do
        tracked = settings.for_generation(:vocab, [])
        temperatures = [10, 11, 1, 13, 13, 2, 4, 10, 12, 1, 13].map { |id| tracked = tracked.after_token(id); tracked.temperature }
        assert_equal [0.8, 0.8, 0.4, 0.4, 0.4, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8], temperatures
      end
    end
    same = Citri::Engine::MuseGlimmer15::R9700::MuseSampling.new(model: MODEL, temperature: 0.4, reasoning_temperature: 0.4)
    assert_same same, same.for_generation(:vocab, [])
    assert Citri::Engine::MuseGlimmer15::R9700::MuseSampling.new(model: MODEL, temperature: 0, reasoning_temperature: 0).greedy_throughout?
    refute Citri::Engine::MuseGlimmer15::R9700::MuseSampling.new(model: MODEL, temperature: 0, reasoning_temperature: 0.5).greedy_throughout?
  end
end
