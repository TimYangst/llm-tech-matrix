# GLM-5.3

> 中文版：[glm-5.3.zh.md](./glm-5.3.zh.md)

*Schema version: 10*

## Overview

| | |
|---|---|
| Family | GLM |
| Released | 2026-08 |
| Openness | Open weights |
| Total parameters | [Unknown/Not Disclosed] |
| Active parameters | [Unknown/Not Disclosed] |

**Variant policy:** Public weights inspected at ba32f8c19c8738e2c57c71798c601d477a7bf844; repository-creation month is used when no release date is stated in the model card. Same base model as GLM-5.2; the official card attributes every gain to post-training. The custom GLM-5.3 License includes a security-review condition for Model-as-a-Service businesses above USD 10B annual aggregate revenue. FP8 config and BF16 sibling are distinct precision variants.

## Sources

- <https://huggingface.co/zai-org/GLM-5.3/raw/ba32f8c19c8738e2c57c71798c601d477a7bf844/README.md>
- <https://huggingface.co/zai-org/GLM-5.3/raw/ba32f8c19c8738e2c57c71798c601d477a7bf844/config.json>
- <https://huggingface.co/zai-org/GLM-5.3/raw/ba32f8c19c8738e2c57c71798c601d477a7bf844/chat_template.jinja>
- <https://huggingface.co/zai-org/GLM-5.3/raw/ba32f8c19c8738e2c57c71798c601d477a7bf844/tokenizer_config.json>
- <https://huggingface.co/zai-org/GLM-5.3/raw/ba32f8c19c8738e2c57c71798c601d477a7bf844/generation_config.json>
- <https://huggingface.co/zai-org/GLM-5.3/raw/ba32f8c19c8738e2c57c71798c601d477a7bf844/LICENSE>
- <https://huggingface.co/api/models/zai-org/GLM-5.3>
- <https://raw.githubusercontent.com/huggingface/transformers/312d00aad03056da5ae56c1302b5db594b92e711/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py>
- <https://raw.githubusercontent.com/huggingface/transformers/312d00aad03056da5ae56c1302b5db594b92e711/docs/source/en/model_doc/glm_moe_dsa.md>
- <https://cookbook.sglang.io/autoregressive/GLM/GLM-5.3>
- <https://recipes.vllm.ai/zai-org/GLM-5.3>
- <https://recipes.vllm.ai/zai-org/GLM-5.3.md>

## Architecture

### Backbone

| | |
|---|---|
| Layers | 78 |
| Hidden dim | 6144 |
| Context window | 1048576 |

### Attention (MLA)

| | |
|---|---|
| Variant | MLA |
| Heads | 64 |
| KV heads | [Unknown/Not Disclosed] |
| Head dim | [Unknown/Not Disclosed] |

**RoPE:** type=`standard`, base=`8000000`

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

**Post-training stages:**

| # | Name | Method | Description |
|---|---|---|---|
| 1 | GLM-5.3 post-training | `[Unknown/Not Disclosed]` | Card: same GLM-5.2 base; improvements in complex coding and long-horizon tasks come entirely from post-training. |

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
| Weight format | `FP8 (e4m3)` |
| Activation format | `dynamic scaling` |
| Method | `[Unknown/Not Disclosed]` |
| Granularity | 128 × 128 weight blocks |

**Scope:** Config exclusion list governs conversion.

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
| Recipe IDs | mtp-vllm |

Native parameter-shared NextN/MTP head. SGLang may expose it under EAGLE; that interface name is not the draft architecture.

- [FP8 on 8xH200 (standard)](https://recipes.vllm.ai/zai-org/GLM-5.3.md): --speculative-config.num_speculative_tokens 5

### dspark

| | |
|---|---|
| Draft weights | separate_checkpoint |
| Draft model | RedHatAI/GLM-5.3-speculator.dspark |
| Recipe IDs | dspark-vllm-opt-in |

Explicit opt-in in the vLLM recipe.

- [DSpark (opt-in)](https://recipes.vllm.ai/zai-org/GLM-5.3.md): DSpark is an external confidence-scheduled drafter. Serve zai-org/GLM-5.3 and attach RedHatAI/GLM-5.3-speculator.dspark with eight speculative tokens.

**mtp-vllm:** vLLM five-token MTP recipe

| | |
|---|---|
| Engine algorithm | mtp |
| Draft tokens | 5 |
| Token-count parameter | --speculative-config.num_speculative_tokens |
| Recipe default enabled | [Unknown/Not Disclosed] |
| Engine | vllm |
| Conditions | — |

| | |
|---|---|
| --speculative-config.method | mtp |
| --speculative-config.num_speculative_tokens | 5 |

**dspark-vllm-opt-in:** External DSpark opt-in

| | |
|---|---|
| Engine algorithm | dspark |
| Draft tokens | 8 |
| Token-count parameter | --speculative-config:num_speculative_tokens |
| Recipe default enabled | False |
| Engine | vllm |
| Conditions | — |

| | |
|---|---|
| --speculative-config | {"method": "dspark", "model": "RedHatAI/GLM-5.3-speculator.dspark", "num_speculative_tokens": 8} |

## Inference execution

Assessment: documented

Each rule preserves source/version/engine scope. Reported deployment policy, inspected implementation and independent runtime measurements are distinct. Missing query limits remain UNKNOWN; a KV window is not treated as a query cap.

### Reuse Full-layer Top-K in Shared layers (`indexshare`)

| | |
|---|---|
| Kind | index_reuse |
| Phases | prefill, decode |
| Physical layers | [3, 4, 5, 7, 8, 9, 11, 12, 13, 15, 16, 17, 19, 20, 21, 23, 24, 25, 27, 28, 29, 31, 32, 33, 35, 36, 37, 39, 40, 41, 43, 44, 45, 47, 48, 49, 51, 52, 53, 55, 56, 57, 59, 60, 61, 63, 64, 65, 67, 68, 69, 71, 72, 73, 75, 76, 77] |
| Cycle | — |
| Operations | indexer |
| Query rows | none (current_step) |
| Approximation | [Unknown/Not Disclosed] |
| Training adaptation | [Unknown/Not Disclosed] |
| Provenance scope | release |
| Implementation status | code_verified |

**topk_indices:** reuse, read

| | |
|---|---|
| Variant | current (current_step) |
| Cycle | — |
| Precision | [Unknown/Not Disclosed] |
| Storage | [Unknown/Not Disclosed] |

**main_kv:** write, read

| | |
|---|---|
| Variant | all (prompt) |
| Cycle | — |
| Precision | [Unknown/Not Disclosed] |
| Storage | [Unknown/Not Disclosed] |

Main KV stays layer-local; only selections are reused.

Engine: transformers; hardware: [Unknown/Not Disclosed]

Config-derived counts: 21 Full indexers and 57 Shared layers. Shared layers still execute main attention queries; this is not encoder-only prefill.

**Evidence:**

- [indexer_types / index_topk_freq](https://huggingface.co/zai-org/GLM-5.3/raw/ba32f8c19c8738e2c57c71798c601d477a7bf844/config.json): "index_topk_freq": 4
- [GlmMoeDsaAttention.__init__ / forward](https://raw.githubusercontent.com/huggingface/transformers/312d00aad03056da5ae56c1302b5db594b92e711/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py): self.indexer = None if self.skip_topk else GlmMoeDsaIndexer(config, layer_idx)

### Share index selections across MTP iterations (`mtp-indexshare`)

| | |
|---|---|
| Kind | index_reuse |
| Phases | speculative_decode |
| Physical layers | — |
| Cycle | — |
| Operations | indexer |
| Query rows | — |
| Approximation | [Unknown/Not Disclosed] |
| Training adaptation | [Unknown/Not Disclosed] |
| Provenance scope | release |
| Implementation status | reported_only |

Config declares MTP index sharing. The exact engine activation and iteration schedule are not established by the config flag alone.

**Evidence:**

- [index_share_for_mtp_iteration](https://huggingface.co/zai-org/GLM-5.3/raw/ba32f8c19c8738e2c57c71798c601d477a7bf844/config.json): "index_share_for_mtp_iteration": true

### vLLM five-token MTP recipe (`mtp-vllm`)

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

Engine: vllm; hardware: 8x NVIDIA H200

| | |
|---|---|
| --speculative-config.method | mtp |
| --speculative-config.num_speculative_tokens | 5 |

An engine recipe, not the number of physical MTP layers. Rust-frontend/tokenizer requirements are scoped to the recipe build.

**Evidence:**

- [FP8 on 8xH200 (standard)](https://recipes.vllm.ai/zai-org/GLM-5.3.md): --speculative-config.num_speculative_tokens 5

### External DSpark opt-in (`dspark-vllm-opt-in`)

| | |
|---|---|
| Kind | speculative_decoding |
| Phases | speculative_decode |
| Physical layers | — |
| Cycle | — |
| Operations | speculative_draft, target_verification |
| Query rows | — |
| Approximation | [Unknown/Not Disclosed] |
| Training adaptation | [Unknown/Not Disclosed] |
| Provenance scope | engine |
| Implementation status | reported_only |

Engine: vllm; hardware: [Unknown/Not Disclosed]

| | |
|---|---|
| --speculative-config | {"method": "dspark", "model": "RedHatAI/GLM-5.3-speculator.dspark", "num_speculative_tokens": 8} |

External draft must be supplied; this does not replace the native in-checkpoint MTP head or make DSpark the default.

**Evidence:**

- [DSpark (opt-in)](https://recipes.vllm.ai/zai-org/GLM-5.3.md): DSpark is an external confidence-scheduled drafter. Serve zai-org/GLM-5.3 and attach RedHatAI/GLM-5.3-speculator.dspark with eight speculative tokens.

## Open questions

- The release-specific pretraining token count, learning-rate schedule and full post-training recipe are not disclosed in the registered sources.
- The card does not restate total or active parameter counts. They remain UNKNOWN instead of being copied from a related model; the same-base relationship is recorded separately.

---

_Generated from `data/extracted/glm-5.3.json` by `python -m llm_tech_matrix.extraction.render`. Edit the JSON, not this file._
