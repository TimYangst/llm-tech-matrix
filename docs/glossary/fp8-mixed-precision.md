# FP8 mixed precision (DeepSeek-V3 variant)

> 中文版：[fp8-mixed-precision.zh.md](./fp8-mixed-precision.zh.md)

**Slug:** `fp8-mixed-precision`
**Category:** quantization
**One-line:** A training-precision recipe that runs compute-density GEMMs in FP8 (E4M3) with fine-grained tile/block scaling, while keeping precision-sensitive ops (embedding, attention, normalization, optimizer state) in BF16/FP32.
**First introduced (in this form):** [DeepSeek-V3 Technical Report (DeepSeek-AI, 2024)](https://arxiv.org/abs/2412.19437) (Section 3.3). Builds on prior FP8 training proposals (e.g. NVIDIA Transformer Engine, Peng et al. 2023b).

## Description

DeepSeek-V3's mixed-precision recipe is the first reported successful application of
FP8 to a frontier-scale (671B-param MoE) pre-training run. Key design choices:

- **All-E4M3** rather than the standard E4M3-forward / E5M2-backward hybrid. The
  fine-grained scaling (below) compensates for E4M3's smaller dynamic range.
- **Fine-grained quantization scaling** — activations scaled per `1×128` tile (per
  token, per 128 channels); weights scaled per `128×128` block. This is what makes
  the all-E4M3 choice viable at scale.
- **Online quantization** — scaling factors recomputed each step rather than tracked
  via historical maxima.
- **CUDA-core promotion for accumulation** — Hopper Tensor Core FP8 GEMM accumulates
  at ~14 bits internally; DeepSeek-V3 promotes partial sums to FP32 registers on
  CUDA cores every Nc=128 elements to recover precision.
- **High precision retained** for: embedding, output head, MoE gating, normalization,
  attention. AdamW first/second moments stored in BF16; master weights and gradient
  accumulators in FP32. Activations cached in FP8 for the backward pass.

The reported relative loss error vs. BF16 is consistently below 0.25%.

## Reference materials

- DeepSeek-V3 paper, Section 3.3: <https://arxiv.org/abs/2412.19437>
- NVIDIA FP8 primer: <https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/index.html>

## Used by

| Model                   | Variation / details                                                                                                                                                                                                                                                                                                                                                                                                                          |
| ----------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| DeepSeek-V3             | Recipe described above. Validated on V2-Lite and V2-scale baselines for ~1T tokens before full V3 training.                                                                                                                                                                                                                                                                                                                                  |
| DeepSeek-V4-Pro         | Pre-training inherits V3's FP8 framework (E4M3, fine-grained 1×128 / 128×128 scaling, FP32 register accumulation every Nc=128 elements). Post-training adds **FP4 QAT** (MXFP4) on top: MoE expert weights (config.expert_dtype='fp4') and the CSA lightning-indexer QK path go to FP4 with lossless dequant to FP8; KV cache stores RoPE dims in BF16 + remaining dims in FP8 (~half size vs pure BF16). Inference uses native FP4 weights. |
| DeepSeek-V4-Flash       | Identical pre-train FP8 + post-train FP4 QAT recipe to V4-Pro (same config.quantization_config).                                                                                                                                                                                                                                                                                                                                             |
| mistral-large-4-1t-a52b | FP8 tensor-core pretraining; report section 2.3. Top-level dtype bfloat16 coexists with stored FP8 weights. [Record](../../data/extracted/mistral-large-4-1t-a52b.md)                                                                                                                                                                                                                                                                        |

<!-- BEGIN GENERATED: implemented-by-engines (synthesis.index) -->

## Implemented by (engines)

Generated from `technique_support[]` in the engine snapshots under [`data/extracted/engines/`](../../data/extracted/engines/) — do not edit. "Used by" above records models adopting the technique; this table records engines implementing it.

| Engine snapshot                                                                        | Roles                                 | Implementation                                                                                                                              | Flags                  | Evidence                                                                                                                                                                                                                                                                           |
| -------------------------------------------------------------------------------------- | ------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [`megatron-lm-core_v0.19.0`](../../data/extracted/engines/megatron-lm-core_v0.19.0.md) | training, rl_post_training, inference | FP8 training through Transformer Engine recipes, including block-wise scaling (Float8BlockScaling) alongside delayed, tensorwise and MXFP8. | `fp8_recipe=blockwise` | [fp8_utils.py#L743](https://github.com/NVIDIA/Megatron-LM/blob/5be9626709af2722333bf54797c954c09edeada3/megatron/core/fp8_utils.py#L743), [fp8_utils.py#L744](https://github.com/NVIDIA/Megatron-LM/blob/5be9626709af2722333bf54797c954c09edeada3/megatron/core/fp8_utils.py#L744) |
| [`verl-v0.9.0`](../../data/extracted/engines/verl-v0.9.0.md)                           | training, rl_post_training            | FP8 end-to-end: FP8 training in Megatron via Transformer Engine plus FP8 rollout in vLLM.                                                   | —                      | [fp8.md#L10](https://github.com/verl-project/verl/blob/483b8a009ba3a97563edee3a19887e4862b8094a/docs/low_precision/fp8.md#L10), [fp8.md#L163](https://github.com/verl-project/verl/blob/483b8a009ba3a97563edee3a19887e4862b8094a/docs/low_precision/fp8.md#L163)                   |

<!-- END GENERATED: implemented-by-engines -->

## Related techniques

- _Block-wise INT8 quantization (LLM.int8, GPTQ)_ — inference-time analogues
