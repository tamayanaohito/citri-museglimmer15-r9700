# Citri • Muse Glimmer 1.5 on Radeon AI PRO R9700

**One 32 GB Radeon AI PRO R9700, Mesa RADV, Linux.** This independent engine registers as `MuseGlimmer15/R9700` in [Citri](https://github.com/kazuho/citri). The tested path uses Meta's Muse Glimmer 1.5 30B INT4 GGUF with the matching DFlash2 draft. No weights are included.

**日本語**　R9700専用の独立エンジンです。Ubuntu 24.04で公式INT4とDFlash2を使う場合は、[日本語の導入手順と実測データ](https://github.com/tamayanaohito/citri-muse-r9700) を参照してください。既存のモデルを再利用できます。文脈73,728トークン、Medium、テキスト入力で検証しています。画像入力や別GPUは検証対象外です。

## Install

Use [the Ubuntu setup guide](https://github.com/tamayanaohito/citri-muse-r9700/blob/main/README.en.md) for a pinned Citri server, local UI, compiler check and model verification. To install the engine separately, use the source gem distributed with this project on GitHub. The commands below use a private gem directory.

Requires Ruby 3.2+ and development headers, Git, CMake, GNU Make, C/C++ with OpenMP, Vulkan development files and **shaderc 2025.2+** on PATH. The stock Ubuntu 24.04 glslc is too old. Installation fetches the pinned llama.cpp revision and compiles the native extension and shaders locally.

```bash
git clone --branch v0.1.0 https://github.com/tamayanaohito/citri-museglimmer15-r9700.git
cd citri-museglimmer15-r9700
export GEM_HOME="$PWD/.gems"
export PATH="$GEM_HOME/bin:$PATH"
sha256sum -c pkg/SHA256SUMS
gem install --no-document ./pkg/citri-museglimmer15-r9700-0.1.0.gem
citri --engine MuseGlimmer15/R9700 --help
```

## Use local weights

Set the model directory to the location of both GGUFs. Keep the same GEM_HOME and PATH as above. Use this text-only example with a local prompt. For HTTP use the setup guide, which pins Citri core with the loopback Host check and long-prompt cache fixes merged after 0.1.3.

```bash
dir="$HOME/Models/GGUF-INT4"
file=Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
echo 'What is 3+4? Answer with one digit.' | citri --engine MuseGlimmer15/R9700 \
  --model "$dir/$file" --draft "$dir/dflash-$file" --disable-vision \
  --context-size 73728 --reasoning medium --temperature 0 --seed 42
```

## Build and test from the checkout

```bash
git submodule update --init --depth 1
rake compile
rake test
rake gem
```

The engine selects a discrete AMD GPU reporting PCI ID 1002:7551, RADV GFX1201 and at least 32 GB of local memory. It uses the RDNA4 fragment layout in five shader sources and checks the layout on the GPU. It does not change power, clock, voltage or system settings. Check that the card is free before starting.

## Credits

Based on [Kazuho Oku's RX 7900 XTX engine at 85ea37d](https://github.com/kazuho/citri-museglimmer15-rx7900xtx/tree/85ea37d769e2663ad5f9919b5c639100238cec48). Maintained separately by [tamayanaohito](https://github.com/tamayanaohito) following [the upstream discussion](https://github.com/kazuho/citri-museglimmer15-rx7900xtx/pull/5#issuecomment-7943731993). The original [benchmark notes](benchmark-muse-glimmer.md) cover the RX 7900 XTX. R9700 results are maintained in the [companion repository](https://github.com/tamayanaohito/citri-muse-r9700/tree/main/benchmarks).

[MIT license](LICENSE). The model files retain their respective distribution terms.
