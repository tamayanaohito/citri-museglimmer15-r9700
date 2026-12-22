require_relative 'base'
require_relative 'core'

class Citri::Engine::MuseGlimmer15::R9700
  # Models named by -m, fetched from the Hugging Face Hub into its cache,
  # with the drafter and the vision projector their repository ships.
  module Models
    META = 'meta-models/Muse-Glimmer-1.5-30B-GGUF'
    UNSLOTH = 'unsloth/Muse-Glimmer-1.5-30B-GGUF'
    # unsloth ships one drafter and projector for all its quantizations. Its
    # Q5 files leave no room for the drafter at a 64K context, larger ones
    # exceed the card's memory, and NVFP4 is not read.
    UNSLOTH_QUANTS = %w[IQ2_XXS IQ2_XS IQ2_M IQ3_XXS IQ3_M IQ4_XS Q2_K_XL Q3_K_XL Q4_K_XL]
    PRESETS = {
      'meta:int4' => {repo: META, model: 'Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf',
                      draft: 'dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf', mmproj: 'mmproj-Muse-Glimmer-1.5-30B-INT4.gguf'}
    }.merge(UNSLOTH_QUANTS.to_h do |quant|
      ["unsloth:UD-#{quant}", {repo: UNSLOTH, model: "Muse-Glimmer-1.5-30B-UD-#{quant}.gguf",
                               draft: 'dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf', mmproj: 'mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf'}]
    end).freeze
    DEFAULT = 'meta:int4'

    module_function

    # Returns local paths for the target, the drafter and the projector.
    # draft and vision: nil takes the preset's, true requires it, false
    # turns it off; a draft or mmproj path is used as given.
    def resolve(model, draft, vision, mmproj)
      preset = PRESETS[model]
      unless preset
        raise ArgumentError, "model not found: #{model} (presets: #{PRESETS.keys.join(', ')})" unless File.file?(model)
        raise ArgumentError, '--enable-draft needs a preset model; give --draft FILE' if draft == true
        raise ArgumentError, '--enable-vision needs a preset model; give --mmproj FILE' if vision == true && !mmproj
        return [model, draft.is_a?(String) ? draft : nil, vision == false ? nil : mmproj]
      end
      target = Citri::HFCache.fetch(preset[:repo], preset[:model])
      draft = Citri::HFCache.fetch(preset[:repo], preset[:draft]) unless draft == false || draft.is_a?(String)
      mmproj ||= Citri::HFCache.fetch(preset[:repo], preset[:mmproj]) unless vision == false
      [target, draft || nil, vision == false ? nil : mmproj]
    end
  end
end
