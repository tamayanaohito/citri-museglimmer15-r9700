include ext/citri/engine/museglimmer15/r9700/shaders.mk

.PHONY: diagnostics
DIAGNOSTIC_SHADERS = f32_matvec iq4_xs_matvec q8_matvec read_bandwidth matrix_peak
diagnostics: all $(addprefix build/,$(addsuffix .spv,$(DIAGNOSTIC_SHADERS)))

build/q8_matvec.spv: diagnostics/shaders/matvec.comp | build
	glslc -Ishaders -O $< -o $@

build/iq4_xs_matvec.spv: diagnostics/shaders/matvec.comp | build
	glslc -Ishaders -O -DIQ4_XS $< -o $@

build/f32_matvec.spv: diagnostics/shaders/matvec.comp | build
	glslc -Ishaders -O -DF32_WEIGHT $< -o $@

build/read_bandwidth.spv: diagnostics/shaders/read_bandwidth.comp | build
	glslc -Ishaders --target-env=vulkan1.3 -O $< -o $@

build/matrix_peak.spv: diagnostics/shaders/matrix_peak.comp | build
	glslc --target-env=vulkan1.3 -O $< -o $@

HIPCC ?= hipcc
build/bench-cu-split: diagnostics/bench_cu_split.hip | build
	$(HIPCC) -O3 --offload-arch=gfx1201 $< -o $@

# Timing ablations of the Muse projection kernels (benchmark-muse-glimmer.md).
ABLATION_SHADERS = $(foreach a,0 1 2 3,muse_rows_ablation$(a) muse_rows_swiglu_ablation$(a)) \
    $(foreach a,0 1 2,tile_matvec_ablation$(a))
diagnostics: $(addprefix build/,$(addsuffix .spv,$(ABLATION_SHADERS)))

build/muse_rows_ablation%.spv: diagnostics/shaders/muse_rows_ablation.comp shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -Ishaders -DTOKENS=8 -DABL=$* -O $< -o $@

build/muse_rows_swiglu_ablation%.spv: diagnostics/shaders/muse_rows_ablation.comp shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -Ishaders -DSWIGLU -DTOKENS=8 -DABL=$* -O $< -o $@

build/tile_matvec_ablation%.spv: diagnostics/shaders/tile_matvec_ablation.comp shaders/tile_dot.glsl shaders/compact_dot.glsl shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -Ishaders -DABL=$* -O $< -o $@

ABLATION_SHADERS += $(foreach a,0 1 2 3 4,muse_matrix_ablation$(a))
diagnostics: $(addprefix build/,$(addsuffix .spv,$(foreach a,0 1 2 3 4,muse_matrix_ablation$(a))))

build/muse_matrix_ablation%.spv: diagnostics/shaders/muse_matrix_ablation.comp shaders/private_words.glsl | build
	glslc --target-env=vulkan1.3 -Ishaders -DABL=$* -O $< -o $@
