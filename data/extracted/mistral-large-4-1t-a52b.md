# Mistral Large 4 (1T-A52B)

> 中文版：[mistral-large-4-1t-a52b.zh.md](./mistral-large-4-1t-a52b.zh.md)

*Schema version: 8*

## Overview

| | |
|---|---|
| Family | Mistral |
| Released | 2026-10 |
| Openness | Open weights |
| Total parameters | Approximately 1T (model card; product documentation also reports 1.05T) |
| Active parameters | 49B per token; 52B including embeddings/output layers |

**Variant policy:** Released October 29 under the Mistral Ecosystem Open-Weight License; the October 6 API preview is distinct. This record describes the FP8 reference checkpoint. NVFP4 is a separate calibrated deployment sibling, not QAT evidence. The 49B/52B distinction is explicitly explained in the card.

## Sources

- <https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/resolve/6c0166e17ab8a3d504ff1553804abec9fb0993dc/config.json>
- <https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/resolve/6c0166e17ab8a3d504ff1553804abec9fb0993dc/README.md>
- <https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/resolve/6c0166e17ab8a3d504ff1553804abec9fb0993dc/LICENSE>
- <https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/resolve/6c0166e17ab8a3d504ff1553804abec9fb0993dc/chat_template.jinja>
- <https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/resolve/6c0166e17ab8a3d504ff1553804abec9fb0993dc/params.json>
- <https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/resolve/6c0166e17ab8a3d504ff1553804abec9fb0993dc/assets/technical_report.pdf>
- <https://huggingface.co/api/models/mistralai/Mistral-Large-4-1T-A52B>
- <https://legal.mistral.ai/ai-governance/models/mistral-large-4/>
- <https://docs.mistral.ai/models/mistral-large>

## Architecture

### Backbone

| | |
|---|---|
| Layers | 72 |
| Hidden dim | 6144 |
| Context window | 1048576 |

### Attention (mla)

| | |
|---|---|
| Variant | mla |
| Heads | 64 |
| KV heads | [Unknown/Not Disclosed] |
| Head dim | [Unknown/Not Disclosed] |

**RoPE:** type=`yarn`, base=`10000`

RoPE scaling:

```json
{
  "attention_factor": 1.0,
  "beta_fast": 32,
  "beta_slow": 1,
  "factor": 2048,
  "original_max_position_embeddings": 512,
  "rope_theta": 10000.0,
  "rope_type": "yarn"
}
```

**MLA-specific:**

| | |
|---|---|
| kv_lora_rank | 512 |
| q_lora_rank | [Unknown/Not Disclosed] |
| qk_nope_head_dim | 64 |
| qk_rope_head_dim | 64 |
| v_head_dim | 128 |

**Layer pattern:** All 72 layers use indexed attention. The native params.json explicitly specifies rope,rope,rope,nope per four-layer group: 54 rotary and 18 NoPE layers. The HF field no_rope_layers uses ones at the rotary positions, so its name is not interpreted as a Boolean NoPE mask.

**Attention notes:** Report sections 3.2.1-3.2.2 describe learned rotary frequencies (LeRoPE), SSMax, and retained YOCO sharing in the final model. YaRN config factor=2048 and original_max_position_embeddings=512 are serialized rotary settings; 512 is not a claim about pretraining sequence length.

**Sparse attention:**

| | |
|---|---|
| Kind | `dsa` |
| Selected entries (top-k) | 2048 |
| Indexer heads | 32 |
| Indexer head dim | 128 |

**Selection rule:** Top-2048 key tokens via a lightweight indexer.

**Training recipe:** Report section 3.2.3: about 15.1B-token frozen-backbone indexer warm-up, then 198B-token joint sparse training.

_Notes:_ 44 full indexers and 28 shared indexers in config; sharing reduces redundant indexer work.

**Cross-layer sharing:**

| Kind | Shared state | Source layers | Consumer layers |
|---|---|---|---|
| `yoco` | `kv` | [35] | [39, 43, 47, 51, 55, 59, 63, 67, 71] |
| `indexshare` | `other` | [Unknown/Not Disclosed] | [17, 18, 21, 22, 25, 26, 29, 30, 33, 34, 37, 38, 41, 42, 45, 46, 49, 50, 53, 54, 57, 58, 61, 62, 65, 66, 69, 70] |

- **`yoco`** (kv)
    - _Notes:_ Exact config kv_source_layers mapping: {"35": [39, 43, 47, 51, 55, 59, 63, 67, 71]}. Retained YOCO among original second-half global layers; the report explicitly says CLA and SWA were removed.
- **`indexshare`** (other)
    - _Notes:_ Shared DSA indexer across former SWA members of original hybrid groups starting at L16 (report section 3.2.3). The sources do not separately specify indexer producer IDs or whether every intermediate/top-k tensor is reused.

### FFN (hybrid)

**Dense intermediate size:** `24576`

**MoE:**

| | |
|---|---|
| Routed experts | 128 |
| Active experts per token | 4 |
| Shared experts | 1 |
| Per-expert intermediate size | 6144 |

**Routing:** Granularity 4; load-balancing auxiliary loss aggregated over expert-parallel groups, not a claim of auxiliary-loss-free routing.

**Layer partition:** Layer 0 dense; layers 1-71 sparse MoE (config.mlp_layer_types).

### Components

| | |
|---|---|
| Activation | SiLU/SwiGLU. |
| Normalization | RMSNorm epsilon 1e-5; final logit softcap 30. |

**Embedding notes:** Vocabulary 204800, untied embeddings.

### Auxiliary modules

**Embedded DSpark draft head**

| | |
|---|---|
| Purpose | `speculative_decoding` |
| Shipped in checkpoint | `True` |

**Architecture:** Three dense MLA draft layers in BF16; three-token draft block, recurrent rank-512 Markov head, target activation layers [1,18,36,54,71] in params.json.

**How to enable:** vLLM --speculative-config with method=dspark and num_speculative_tokens=3.

_Notes:_ Shipped draft architecture is not evidence of a multi-token-prediction training objective; the objective remains undisclosed.

### Parallelism / infra

Report: PyTorch/CUDA pretraining on 3840 GB200 GPUs, expert parallelism, ZeRO-2, activation recomputation/offload and communication overlap. These are vendor-reported training conditions.

## Training

| | |
|---|---|
| Optimizer | AdamW, beta1=beta2=0.975 (pretraining). |
| Total training tokens | [Unknown/Not Disclosed] |

**LR schedule:** Scaling-law predictor sets peak LR from width, depth, training horizon, expert expansion and batch size; LR rescaled per batch-size stage. Exact peak LR and full decay schedule undisclosed.

**Data mix notes:** Report phase 1 (65% of curriculum): web/docs/code/misc 56.3/18.7/16.9/8.1%; phase 2 (35%): 32/19/39/10%. Interleaved text-image pretraining; sequence length 4K to 40K. Vision encoder separately pretrained for 8T tokens; this is not the LM total token budget.

### Alignment

**SFT:** Vision encoder unfrozen for SFT; agent-authored tasks and executable verifiers support post-training.

**RL method:** Large-scale asynchronous RL; precise algorithm is not named in this extraction.

**RLAIF:** `[Unknown/Not Disclosed]`

**Post-training stages:**

| # | Name | Method | Description |
|---|---|---|---|
| 1 | Supervised fine-tuning | `sft` | Instruction, multimodal and agent tasks; unfreeze vision encoder. |
| 2 | Reinforcement learning | `rl` | Agent-authored executable environments for coding, cyber and knowledge work, with verification and reward-hacking checks. |
| 3 | Reasoning-effort consolidation | `distillation` | Multiple teachers with different verbosity levels consolidated into high/medium/low effort modes. |

**Inference modes (runtime-switchable):**

| Name | Trigger | Description |
|---|---|---|
| `low` | reasoning_effort=low | Published low inference setting. |
| `medium` | reasoning_effort=medium | Published medium inference setting. |
| `high` | reasoning_effort=high (default) | Published high inference setting. |

- **`low`**
    - Kwargs: `reasoning_effort=low`
    - Recommended sampling: `temperature=1.0`, `top_p=0.95`
- **`medium`**
    - Kwargs: `reasoning_effort=medium`
    - Recommended sampling: `temperature=1.0`, `top_p=0.95`
- **`high`**
    - Kwargs: `reasoning_effort=high`
    - Recommended sampling: `temperature=1.0`, `top_p=0.95`

**Reasoning effort:**

| | |
|---|---|
| API parameter | `reasoning_effort` |
| Delivery | `control_token` |
| Scale | `discrete` |

| Level | Numeric value | Default | Rendering | Notes |
|---|---|---|---|---|
| `low` | — |  | [MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS] | — |
| `medium` | — |  | [MODEL_SETTINGS]{"reasoning_effort": "medium"}[/MODEL_SETTINGS] | — |
| `high` | — | ✓ | [MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS] | — |

**Unrecognized value:** Template raises for values outside low/medium/high.

**Training method:** Multi-teacher distillation from checkpoints with different verbosity.

_Notes:_ Template uses a model-settings control block; it can also contain JSON output schema settings.

### Advanced

**Self-distillation:** [Unknown/Not Disclosed]

**Mixed precision:** FP8 tensor-core pretraining; report section 2.3. Top-level dtype bfloat16 coexists with stored FP8 weights.

### Quantization (shipped weights)

| | |
|---|---|
| Weight format | `FP8 (e4m3)` |
| Activation format | `Dynamic FP8; exponent/mantissa format not separately disclosed for activations.` |
| Method | `[Unknown/Not Disclosed]` |
| Granularity | 128x128 weight blocks. |

**Scope:** Reference release; quant_method=fp8.

_Notes:_ NVFP4 results in the report refer to the sibling checkpoint and are not measurements made by this project.

## Multimodal

| | |
|---|---|
| Modalities | text, image |
| Fusion | `native_early` |

**Fusion notes:** Interleaved text-image pretraining with a frozen vision encoder, later unfrozen during SFT. Pixel features merge 2x2 before an MLP projector.

### Vision encoder

| | |
|---|---|
| Architecture | Pixtral-style vision transformer, 1.6B |
| Depth (layers) | 30 |
| Hidden size | 2048 |
| Intermediate size | 6144 |
| Num heads | 16 |
| Patch size | 14 |
| Input channels | 3 |
| Output dim → LM | [Unknown/Not Disclosed] |
| Spatial merge size | [Unknown/Not Disclosed] |
| Temporal patch size | [Unknown/Not Disclosed] |

### Vision token anchors (LM vocab IDs)

| | |
|---|---|
| image_token_id | 10 |
| video_token_id | [Unknown/Not Disclosed] |
| vision_start_token_id | [Unknown/Not Disclosed] |
| vision_end_token_id | [Unknown/Not Disclosed] |

## Open questions

- Total LM training tokens and exact full LR schedule are not disclosed; the vision encoder's 8T-token horizon must not be substituted for them.
- Product-level 1.05T and card-level approximately 1T accounting are preserved as source disagreement rather than resolved by arithmetic.
- Config uses an MLA-style compressed KV path with kv_lora_rank=512 but no q_lora_rank; the missing Q rank remains unknown.

---

_Generated from `data/extracted/mistral-large-4-1t-a52b.json` by `python -m llm_tech_matrix.extraction.render`. Edit the JSON, not this file._
