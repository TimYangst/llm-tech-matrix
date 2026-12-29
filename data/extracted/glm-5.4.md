# GLM-5.4

> 中文版：[glm-5.4.zh.md](./glm-5.4.zh.md)

*Schema version: 10*

## Overview

| | |
|---|---|
| Family | GLM |
| Released | 2026-12 |
| Openness | Open weights |
| Total parameters | [Unknown/Not Disclosed] |
| Active parameters | [Unknown/Not Disclosed] |

**Variant policy:** Public weights inspected at e123c583d8cea643b7fec941d9b4b925a4ca4c2b; repository-creation month is used when no release date is stated in the model card. First flagship Loop Transformer (official card). Custom GLM-5.4 License: Model-as-a-Service businesses above USD 1B annual aggregate revenue require a Z.AI security review. BF16 and FP8 named repositories also exist.

## Sources

- <https://huggingface.co/zai-org/GLM-5.4/raw/e123c583d8cea643b7fec941d9b4b925a4ca4c2b/README.md>
- <https://huggingface.co/zai-org/GLM-5.4/raw/e123c583d8cea643b7fec941d9b4b925a4ca4c2b/config.json>
- <https://huggingface.co/zai-org/GLM-5.4/raw/e123c583d8cea643b7fec941d9b4b925a4ca4c2b/chat_template.jinja>
- <https://huggingface.co/zai-org/GLM-5.4/raw/e123c583d8cea643b7fec941d9b4b925a4ca4c2b/tokenizer_config.json>
- <https://huggingface.co/zai-org/GLM-5.4/raw/e123c583d8cea643b7fec941d9b4b925a4ca4c2b/processor_config.json>
- <https://huggingface.co/zai-org/GLM-5.4/raw/e123c583d8cea643b7fec941d9b4b925a4ca4c2b/generation_config.json>
- <https://huggingface.co/zai-org/GLM-5.4/raw/e123c583d8cea643b7fec941d9b4b925a4ca4c2b/LICENSE>
- <https://z.ai/blog/glm-5.4>
- <https://huggingface.co/api/models/zai-org/GLM-5.4>
- <https://cookbook.sglang.io/autoregressive/GLM/GLM-5.4>
- <https://recipes.vllm.ai/zai-org/GLM-5.4>
- <https://recipes.vllm.ai/zai-org/GLM-5.4.md>
- <https://cookbook.sglang.io/autoregressive/GLM/GLM-5.4.md>

## Architecture

### Backbone

| | |
|---|---|
| Layers | 78 |
| Hidden dim | 6144 |
| Context window | 1048576 |

**Layer recurrence:**

| | |
|---|---|
| Method | loop_transformer |
| Prelude layers | 26 |
| Recurrent layers | 28 |
| Coda layers | 24 |
| Cycles | 2 |

Config: loop_prelude_layers=26, loop_layers=28, loop_coda_layers=24, loop_cycles=2. Thus 78 unique layers execute 106 layer evaluations (26 + 28 × 2 + 24). Repeated evaluations do not increase the unique parameter count. loop_swa_window=128; execution details are not inferred from the config alone.

### Attention (MLA)

| | |
|---|---|
| Variant | MLA |
| Heads | 64 |
| KV heads | [Unknown/Not Disclosed] |
| Head dim | [Unknown/Not Disclosed] |

**RoPE:** type=`mrope`, base=`8000000`

**MLA-specific:**

| | |
|---|---|
| kv_lora_rank | 512 |
| q_lora_rank | 2048 |
| qk_nope_head_dim | 192 |
| qk_rope_head_dim | 64 |
| v_head_dim | 256 |

**Sparse attention:**

| | |
|---|---|
| Kind | `dsa` |
| Selected entries (top-k) | 2048 |
| Indexer heads | 32 |
| Indexer head dim | 128 |

**Selection rule:** Top-k entries chosen by the DSA indexer; config uses Full and Shared indexer layers.

_Notes:_ IndexShare layer partition is taken from indexer_types.

**Cross-layer sharing:**

| Kind | Shared state | Source layers | Consumer layers |
|---|---|---|---|
| `indexshare` | `topk_indices` | [0, 1, 2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 62, 66, 70, 74] | [3, 4, 5, 7, 8, 9, 11, 12, 13, 15, 16, 17, 19, 20, 21, 23, 24, 25, 27, 28, 29, 31, 32, 33, 35, 36, 37, 39, 40, 41, 43, 44, 45, 47, 48, 49, 51, 52, 53, 55, 56, 57, 59, 60, 61, 63, 64, 65, 67, 68, 69, 71, 72, 73, 75, 76, 77] |

- **`indexshare`** (topk_indices)
    - _Notes:_ Config contains 21 Full and 57 Shared indexers; cross-layer sharing and loop weight sharing are independent mechanisms.

### FFN (hybrid)

**Dense intermediate size:** `12288`

**MoE:**

| | |
|---|---|
| Routed experts | 256 |
| Active experts per token | 8 |
| Shared experts | 1 |
| Per-expert intermediate size | 2048 |

**Routing:** Config: scoring_func=sigmoid, topk_method=noaux_tc, topk_group=1, n_group=1, routed_scaling_factor=2.5, norm_topk_prob=True, moe_router_dtype=float32

**Layer partition:** First 3 dense layers, remaining layers MoE.

### Components

| | |
|---|---|
| Activation | silu |
| Normalization | RMSNorm (`rms_norm_eps=1e-05`) |

**Embedding notes:** vocab_size=154880; tie_word_embeddings=False.

### Auxiliary modules

**MTP head**

| | |
|---|---|
| Purpose | `multi_token_prediction` |
| Shipped in checkpoint | `[Unknown/Not Disclosed]` |

**Architecture:** num_nextn_predict_layers=1

### Parallelism / infra

[Unknown/Not Disclosed]

## Training

| | |
|---|---|
| Optimizer | [Unknown/Not Disclosed] |
| Total training tokens | [Unknown/Not Disclosed] |

**LR schedule:** [Unknown/Not Disclosed]

**Data mix notes:** [Unknown/Not Disclosed]

### Training objectives (beyond next-token prediction)

**Multi-Token Prediction (MTP):**

| | |
|---|---|
| Depth (D) | 1 |
| Loss weight schedule | [Unknown/Not Disclosed] |

_Shared modules:_ [Unknown/Not Disclosed]

### Alignment

**SFT:** [Unknown/Not Disclosed]

**RL method:** [Unknown/Not Disclosed]

**RLAIF:** `[Unknown/Not Disclosed]`

**Inference modes (runtime-switchable):**

| Name | Trigger | Description |
|---|---|---|
| `reasoning_effort=low` | Pass reasoning_effort="low". | Reasoning level low. |
| `reasoning_effort=high` | Pass reasoning_effort="high". | Reasoning level high. |
| `reasoning_effort=max` | Default. | Reasoning level max. |
| `preserved thinking` | clear_thinking defaults to false. | Prior reasoning is retained; pass clear_thinking=true for chat scenarios. |

- **`reasoning_effort=low`**
    - Kwargs: `reasoning_effort=low`
- **`reasoning_effort=high`**
    - Kwargs: `reasoning_effort=high`
- **`reasoning_effort=max`**
    - Kwargs: `reasoning_effort=max`
- **`preserved thinking`**
    - Kwargs: `clear_thinking=false`

**Reasoning effort:**

| | |
|---|---|
| API parameter | `reasoning_effort` |
| Delivery | `prompt_prefix` |
| Scale | `discrete` |

| Level | Numeric value | Default | Rendering | Notes |
|---|---|---|---|---|
| `low` | — |  | <\|system\|>Reasoning Effort: Low | — |
| `high` | — |  | <\|system\|>Reasoning Effort: High | — |
| `max` | — | ✓ | <\|system\|>Reasoning Effort: Max | — |

**Applies when:** Always rendered before the message history.

**Unrecognized value:** The template accepts low and high; all other values (including an omitted value) fall back to max.

**Tool-call protocol:**

| | |
|---|---|
| Format | `xml-like` |
| Start token | `<tool_call>` |
| End token | `</tool_call>` |
| Arguments schema | Function name followed by <arg_key> and <arg_value> pairs; tools declared in a <tools> system block. |

### Advanced

**Self-distillation:** [Unknown/Not Disclosed]

**Mixed precision:** [Unknown/Not Disclosed]

### Quantization (shipped weights)

| | |
|---|---|
| Weight format | `mxfp8` |
| Activation format | `dynamic scaling` |
| Method | `[Unknown/Not Disclosed]` |
| Granularity | 1 × 32 blocks; scale_fmt=ue8m0 |

_Notes:_ Primary config specifies quant_method=mxfp8; the card does not identify a QAT or PTQ recipe.

## Multimodal

| | |
|---|---|
| Modalities | text, image, video |
| Fusion | `[Unknown/Not Disclosed]` |

**Fusion notes:** GlmLoopForConditionalGeneration ships vision_config and image/video control tokens. The card does not disclose multimodal training chronology.

### Vision encoder

| | |
|---|---|
| Architecture | glm_loop_vision |
| Depth (layers) | 24 |
| Hidden size | 1024 |
| Intermediate size | 4096 |
| Num heads | 16 |
| Patch size | 14 |
| Input channels | 3 |
| Output dim → LM | 6144 |
| Spatial merge size | 2 |
| Temporal patch size | 2 |

_Notes:_ Config: image_size=448, projection_intermediate_size=10240

### Vision token anchors (LM vocab IDs)

| | |
|---|---|
| image_token_id | 154854 |
| video_token_id | 154855 |
| vision_start_token_id | 154830 |
| vision_end_token_id | 154831 |

## Speculative decoding: official guidance

| | |
|---|---|
| Assessment | documented |
| Model-wide default enabled | [Unknown/Not Disclosed] |

Native draft design, framework algorithm name, physical module count, drafted-token count and recipe default are separate fields. No model-wide default-on behavior is inferred; hardware/workload-specific recipes can enable or disable speculation.

### mtp

| | |
|---|---|
| Draft weights | in_checkpoint |
| Draft model | [Unknown/Not Disclosed] |
| Recipe IDs | mtp-tp, mtp-dp |

Native parameter-shared NextN/MTP head. SGLang may expose it under EAGLE; that interface name is not the draft architecture.

- [Speculative decoding, caching, routing, and determinism](https://cookbook.sglang.io/autoregressive/GLM/GLM-5.4.md): MegaMoE DP-Attention defaults to 5 steps (5/1/6) ... pure TP defaults to 3 steps (3/1/4)
- [Speculative decoding, caching, routing, and determinism](https://cookbook.sglang.io/autoregressive/GLM/GLM-5.4.md): MegaMoE DP-Attention defaults to 5 steps (5/1/6) ... pure TP defaults to 3 steps (3/1/4)

### dflash

| | |
|---|---|
| Draft weights | [Unknown/Not Disclosed] |
| Draft model | [Unknown/Not Disclosed] |
| Recipe IDs | — |

The vLLM recipe mentions DFlash2, but the inspected Markdown does not give a draft repository or a complete enable command. Keep these details UNKNOWN.

- [NVFP4 on Blackwell](https://recipes.vllm.ai/zai-org/GLM-5.4.md): Verified on one GB300 tray (TP4, with DFlash2)

**mtp-tp:** Built-in NextN MTP (pure tensor parallel serving)

| | |
|---|---|
| Engine algorithm | EAGLE |
| Draft tokens | 4 |
| Token-count parameter | --speculative-num-draft-tokens |
| Recipe default enabled | [Unknown/Not Disclosed] |
| Engine | sglang |
| Conditions | pure tensor parallel serving |

| | |
|---|---|
| --speculative-algorithm | EAGLE |
| --speculative-eagle-topk | 1 |
| --speculative-num-steps | 3 |
| --speculative-num-draft-tokens | 4 |

**mtp-dp:** Built-in NextN MTP (MegaMoE with DP-Attention)

| | |
|---|---|
| Engine algorithm | EAGLE |
| Draft tokens | 6 |
| Token-count parameter | --speculative-num-draft-tokens |
| Recipe default enabled | [Unknown/Not Disclosed] |
| Engine | sglang |
| Conditions | MegaMoE with DP-Attention |

| | |
|---|---|
| --speculative-algorithm | EAGLE |
| --speculative-eagle-topk | 1 |
| --speculative-num-steps | 5 |
| --speculative-num-draft-tokens | 6 |

## Inference execution

Assessment: documented

Each rule preserves source/version/engine scope. Reported deployment policy, inspected implementation and independent runtime measurements are distinct. Missing query limits remain UNKNOWN; a KV window is not treated as a query cap.

### Reuse Cycle 0 Top-K in Cycle 1 (`loop-cycle1-index-reuse`)

| | |
|---|---|
| Kind | index_reuse |
| Phases | prefill, decode |
| Physical layers | [26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53] |
| Cycle | 1 |
| Operations | indexer |
| Query rows | none (current_step) |
| Approximation | [Unknown/Not Disclosed] |
| Training adaptation | [Unknown/Not Disclosed] |
| Provenance scope | engine |
| Implementation status | reported_only |

**cycle0_topk_indices:** reuse, read

| | |
|---|---|
| Variant | current (current_step) |
| Cycle | 0 |
| Precision | [Unknown/Not Disclosed] |
| Storage | [Unknown/Not Disclosed] |

Engine: sglang; hardware: [Unknown/Not Disclosed]

The engine recipe describes reuse in the recurrent block. The inspected main-branch Transformers/SGLang/vLLM loop-code paths were unavailable, so implementation is reported_only, not code_verified.

**Evidence:**

- [1. Model introduction / Dual-bank MLA + DSA](https://cookbook.sglang.io/autoregressive/GLM/GLM-5.4.md): Cycle 1 reuses Cycle 0’s sparse Top-K indices

### Read a global Cycle 0 bank and local Cycle 1 bank (`loop-dual-bank`)

| | |
|---|---|
| Kind | dual_bank_attention |
| Phases | prefill, decode |
| Physical layers | [26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53] |
| Cycle | 1 |
| Operations | attention |
| Query rows | [Unknown/Not Disclosed] (prompt) |
| Approximation | [Unknown/Not Disclosed] |
| Training adaptation | [Unknown/Not Disclosed] |
| Provenance scope | engine |
| Implementation status | reported_only |

128 limits the Cycle 1 KV window; this source does not establish a 128-query prefill tail or skipped full-prompt layers.

**cycle0_global_kv:** read

| | |
|---|---|
| Variant | all (prompt) |
| Cycle | 0 |
| Precision | [Unknown/Not Disclosed] |
| Storage | [Unknown/Not Disclosed] |

**cycle1_local_kv:** read

| | |
|---|---|
| Variant | window ≤ 128 (current_step) |
| Cycle | 1 |
| Precision | [Unknown/Not Disclosed] |
| Storage | [Unknown/Not Disclosed] |

Engine: sglang; hardware: [Unknown/Not Disclosed]

Requires: `loop-cycle1-index-reuse`

Physical recurrent layers 26–53 come from the disclosed 26/28/24 partition. Do not transfer DeepSeek bounded-replay approximation or encoder-only execution to this model.

**Evidence:**

- [1. Model introduction / Dual-bank MLA + DSA](https://cookbook.sglang.io/autoregressive/GLM/GLM-5.4.md): attending over both Cycle 0’s full-context KV bank and Cycle 1’s 128-token sliding-window (loop_swa_window = 128) KV bank
- [text_config.loop_swa_window](https://huggingface.co/zai-org/GLM-5.4/raw/e123c583d8cea643b7fec941d9b4b925a4ca4c2b/config.json): "loop_swa_window": 128

### Built-in NextN MTP (pure tensor parallel serving) (`mtp-tp`)

| | |
|---|---|
| Kind | speculative_decoding |
| Phases | speculative_decode |
| Physical layers | — |
| Cycle | — |
| Operations | speculative_draft |
| Query rows | — |
| Approximation | [Unknown/Not Disclosed] |
| Training adaptation | [Unknown/Not Disclosed] |
| Provenance scope | engine |
| Implementation status | reported_only |

Engine: sglang; hardware: NVIDIA Blackwell

| | |
|---|---|
| --speculative-algorithm | EAGLE |
| --speculative-eagle-topk | 1 |
| --speculative-num-steps | 3 |
| --speculative-num-draft-tokens | 4 |

Conditions: pure tensor parallel serving

Loads the in-checkpoint NextN draft without a separate draft-model path. Top-k >1 is rejected. Some long-context recipes disable MTP to reserve KV capacity; these flags are not universal defaults.

**Evidence:**

- [Speculative decoding, caching, routing, and determinism](https://cookbook.sglang.io/autoregressive/GLM/GLM-5.4.md): MegaMoE DP-Attention defaults to 5 steps (5/1/6) ... pure TP defaults to 3 steps (3/1/4)

### Built-in NextN MTP (MegaMoE with DP-Attention) (`mtp-dp`)

| | |
|---|---|
| Kind | speculative_decoding |
| Phases | speculative_decode |
| Physical layers | — |
| Cycle | — |
| Operations | speculative_draft |
| Query rows | — |
| Approximation | [Unknown/Not Disclosed] |
| Training adaptation | [Unknown/Not Disclosed] |
| Provenance scope | engine |
| Implementation status | reported_only |

Engine: sglang; hardware: NVIDIA Blackwell

| | |
|---|---|
| --speculative-algorithm | EAGLE |
| --speculative-eagle-topk | 1 |
| --speculative-num-steps | 5 |
| --speculative-num-draft-tokens | 6 |

Conditions: MegaMoE with DP-Attention

Loads the in-checkpoint NextN draft without a separate draft-model path. Top-k >1 is rejected. Some long-context recipes disable MTP to reserve KV capacity; these flags are not universal defaults.

**Evidence:**

- [Speculative decoding, caching, routing, and determinism](https://cookbook.sglang.io/autoregressive/GLM/GLM-5.4.md): MegaMoE DP-Attention defaults to 5 steps (5/1/6) ... pure TP defaults to 3 steps (3/1/4)

### Offload KV and dual-bank DSA state to host memory (`host-hicache`)

| | |
|---|---|
| Kind | kv_cache |
| Phases | prefill, prefix_cache_replay |
| Physical layers | all physical layers |
| Cycle | — |
| Operations | state_offload |
| Query rows | — |
| Approximation | [Unknown/Not Disclosed] |
| Training adaptation | [Unknown/Not Disclosed] |
| Provenance scope | engine |
| Implementation status | reported_only |

**kv_and_dual_bank_state:** offload, read, reuse

| | |
|---|---|
| Variant | all (prompt) |
| Cycle | — |
| Precision | [Unknown/Not Disclosed] |
| Storage | host DRAM / Grace memory |

Engine: sglang; hardware: NVIDIA Blackwell

| | |
|---|---|
| --enable-hierarchical-cache | true |
| --hicache-write-policy | write_back |

Conditions: multi-turn prefix reuse beyond HBM capacity

Host-memory sizing and L3 linker configuration are deployment choices. HiCache size units are memory capacity; they do not imply a 128-token execution limit.

**Evidence:**

- [3.5 Hierarchical KV cache and external linker](https://cookbook.sglang.io/autoregressive/GLM/GLM-5.4.md): offload evicted L1 KV pages and dual-bank DSA states to host DRAM / Grace memory

## Open questions

- The release-specific pretraining token count, learning-rate schedule and full post-training recipe are not disclosed in the registered sources.
- The card compares intelligence to 2T–3T models; this is not a disclosed parameter count. Total and active parameters stay UNKNOWN.
- The release blog is a client-rendered shell without extractable article text. The February GLM-5 report cited by the card predates Loop Transformer and is not used as evidence for its training recipe.
- The exact attention/KV-cache behavior between recurrent passes and the placement of loop_swa_window require an authoritative implementation or report.
- The engine recipe documents Cycle 1 Top-K reuse and a local 128-token KV bank, but does not specify query-row pruning, exact pass-wise cache updates or equivalence of numerical implementations. The inspected main-branch loop implementation paths returned 404.
- Engine recipes disagree on parameter accounting (SGLang target/physical/compute-equivalent counts versus vLLM total/active counts). They are not used to fill vendor-undisclosed metadata parameter fields.

---

_Generated from `data/extracted/glm-5.4.json` by `python -m llm_tech_matrix.extraction.render`. Edit the JSON, not this file._
