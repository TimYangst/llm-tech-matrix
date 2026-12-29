# Mistral-Large-4-1T-A52B

> 中文版：[mistral-large-4-1t-a52b.zh.md](./mistral-large-4-1t-a52b.zh.md)

*Schema version: 10*

## Overview

| | |
|---|---|
| Family | Mistral |
| Released | 2026-09 |
| Openness | Open weights |
| Total parameters | ~1T |
| Active parameters | 49B (52B including embeddings and output layers) |

**Variant policy:** Public weights inspected at 6c0166e17ab8a3d504ff1553804abec9fb0993dc; repository-creation month is used when no release date is stated in the model card. Mistral Ecosystem Open-Weight License: operating a Model-as-a-Service business requires a separate commercial license. Official card uses ~3,800 training GPUs; report gives exact 3,840 GB200 GPUs.

## Sources

- <https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/raw/6c0166e17ab8a3d504ff1553804abec9fb0993dc/README.md>
- <https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/raw/6c0166e17ab8a3d504ff1553804abec9fb0993dc/config.json>
- <https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/raw/6c0166e17ab8a3d504ff1553804abec9fb0993dc/params.json>
- <https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/raw/6c0166e17ab8a3d504ff1553804abec9fb0993dc/chat_template.jinja>
- <https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/raw/6c0166e17ab8a3d504ff1553804abec9fb0993dc/tokenizer_config.json>
- <https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/raw/6c0166e17ab8a3d504ff1553804abec9fb0993dc/processor_config.json>
- <https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/raw/6c0166e17ab8a3d504ff1553804abec9fb0993dc/generation_config.json>
- <https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/raw/6c0166e17ab8a3d504ff1553804abec9fb0993dc/LICENSE>
- <https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/raw/6c0166e17ab8a3d504ff1553804abec9fb0993dc/assets/technical_report.pdf>
- <https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/resolve/6c0166e17ab8a3d504ff1553804abec9fb0993dc/assets/technical_report.pdf>
- <https://huggingface.co/api/models/mistralai/Mistral-Large-4-1T-A52B>

## Architecture

### Backbone

| | |
|---|---|
| Layers | 72 |
| Hidden dim | 6144 |
| Context window | 1048576 |

**Context extension:**

| | |
|---|---|
| Method | yarn |
| Trained max | [Unknown/Not Disclosed] |
| Extended max | 1048576 |
| Factor | 2048.0 |
| Original max (RoPE) | 512 |

_Notes:_ Config YaRN fields; original_max=512 is a RoPE scaling reference, not the model’s training sequence limit.

### Attention (MLA)

| | |
|---|---|
| Variant | MLA |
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

**Attention notes:** no_rope_layers repeats [1,1,1,0]; periodic RoPE-bearing layers. Config kv_source_layers points every layer to itself, so no deployed CLA/YOCO reuse is asserted.

**Sparse attention:**

| | |
|---|---|
| Kind | `dsa` |
| Selected entries (top-k) | 2048 |
| Indexer heads | 32 |
| Indexer head dim | 128 |

**Selection rule:** Lightweight indexer selects top-2048 keys; all deployed layers use indexed_attention.

**Training recipe:** Technical report §3.2.3: 15.1B-token indexer KL warmup with main model frozen/full attention; then 198B-token joint sparse adaptation.

_Notes:_ Initial SWA/CLA/YOCO choices were surgically changed before the deployed checkpoint. Do not index those ablations as deployed adoption.

### FFN (hybrid)

**Dense intermediate size:** `24576`

**MoE:**

| | |
|---|---|
| Routed experts | 128 |
| Active experts per token | 4 |
| Shared experts | 1 |
| Per-expert intermediate size | 6144 |

**Routing:** Config: topk_group=1, n_group=1, routed_scaling_factor=1.0

**Layer partition:** First 1 dense layers, remaining layers MoE.

### Components

| | |
|---|---|
| Activation | silu |
| Normalization | RMSNorm (`rms_norm_eps=1e-05`) |

**Embedding notes:** vocab_size=204800; tie_word_embeddings=False.

### Auxiliary modules

**DSpark draft head**

| | |
|---|---|
| Purpose | `speculative_decoding` |
| Shipped in checkpoint | `True` |

**Architecture:** 3 dense MLA layers in BF16, proposing 3 tokens with a recurrent Markov head (card).

### Parallelism / infra

[Unknown/Not Disclosed]

## Training

| | |
|---|---|
| Optimizer | AdamW pretraining (betas 0.975,0.975); Muon RL (momentum 0.95, 10 Newton–Schulz iterations). |
| Total training tokens | [Unknown/Not Disclosed] |

**LR schedule:** Pretraining: scaling-law predicted peak LR and batch ramp-up. RL: 25-step warmup, constant LR 8e-7, no weight decay, gradient norm clipping 10 (report §4.4.1).

**Data mix:**

| | |
|---|---|
| phase1_web | 56.3% |
| phase1_docs | 18.7% |
| phase1_code | 16.9% |
| phase1_misc | 8.1% |
| phase2_web | 32% |
| phase2_docs | 19% |
| phase2_code | 39% |
| phase2_misc | 10% |

**Data mix notes:** Report §2.2: 65% broad multilingual/multimodal phase; 35% higher-quality STEM-focused phase, 4K→40K sequence length. Vision-encoder 8T tokens and RL 162.5B output tokens are separate budgets, not total LM pretraining tokens.

### Alignment

**SFT:** Vision encoder frozen in LM pretraining, unfrozen for SFT; SFT recipe selected with a scaling ladder.

**RL method:** CISPO-style REINFORCE with capped importance weights; asynchronous rollout/trainer pipeline.

**RLAIF:** `[Unknown/Not Disclosed]`

**Post-training stages:**

| # | Name | Method | Description |
|---|---|---|---|
| 1 | Midtraining and SFT | `SFT` | Vision encoder frozen in LM pretraining, unfrozen for SFT; SFT recipe selected with a scaling ladder. |
| 2 | Joint RL | `CISPO` | 5.36M rollouts, 162.5B output tokens; execution checks, LLM judges, reward model and programmatic signals; per-segment advantage correction. |
| 3 | Multi-teacher distillation | `On-policy distillation` | Technical report: teachers with different competence levels yield high/medium/low reasoning behavior in one model. |

**Inference modes (runtime-switchable):**

| Name | Trigger | Description |
|---|---|---|
| `reasoning_effort=low` | Pass reasoning_effort="low". | Reasoning level low. |
| `reasoning_effort=medium` | Pass reasoning_effort="medium". | Reasoning level medium. |
| `reasoning_effort=high` | Default. | Reasoning level high. |

- **`reasoning_effort=low`**
    - Kwargs: `reasoning_effort=low`
- **`reasoning_effort=medium`**
    - Kwargs: `reasoning_effort=medium`
- **`reasoning_effort=high`**
    - Kwargs: `reasoning_effort=high`

**Reasoning effort:**

| | |
|---|---|
| API parameter | `reasoning_effort` |
| Delivery | `typed_option_message` |
| Scale | `discrete` |

| Level | Numeric value | Default | Rendering | Notes |
|---|---|---|---|---|
| `low` | — |  | [MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS] (may also include json_schema) | — |
| `medium` | — |  | [MODEL_SETTINGS]{"reasoning_effort": "medium"}[/MODEL_SETTINGS] (may also include json_schema) | — |
| `high` | — | ✓ | [MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS] (may also include json_schema) | — |

**Applies when:** Per-request reasoning; exact wire encoding is taken from the template when available.

**Unrecognized value:** Template raises an exception unless the value is low, medium or high; missing/null defaults to high.

**Training method:** Three-teacher on-policy distillation (technical report §4.5.2).

**Tool-call protocol:**

| | |
|---|---|
| Format | `function-call-token` |
| Start token | `[TOOL_CALLS]` |
| End token | `[Unknown/Not Disclosed]` |
| Arguments schema | Mistral function-call format; exact template tokens recorded from pinned chat_template.jinja. |

**Serving parser flags:**

- `--tool-call-parser`: `mistral`
- `--reasoning-parser`: `mistral`

### Advanced

**Self-distillation:** High-effort teacher is the initialization checkpoint; medium/low teachers come from length-penalized RL (report §4.5.2).

**Mixed precision:** Fine-grained FP8 training; FP8 inference and blockwise scales match rollout and trainer.

### Quantization (shipped weights)

| | |
|---|---|
| Weight format | `fp8` |
| Activation format | `dynamic scaling` |
| Method | `[Unknown/Not Disclosed]` |
| Granularity | 128 × 128 weight blocks |

**Scope:** Primary checkpoint; NVFP4 sibling separately released.

_Notes:_ Config and report disclose FP8 without specifying its exponent/mantissa format. The separately released NVFP4 sibling is not the primary checkpoint.

**Stability tricks:** Router replay, blockwise FP8 scales and retokenization handling address asynchronous train–inference mismatch.

## Multimodal

| | |
|---|---|
| Modalities | text, image |
| Fusion | `native_early` |

**Fusion notes:** Vision encoder and language backbone are shipped together in the conditional-generation checkpoint; projector shape comes from the config.

### Vision encoder

| | |
|---|---|
| Architecture | Pixtral / NaViT-style encoder trained from scratch; 1.6B parameters, 8T-token captioning pretraining (report §2.3.2). |
| Depth (layers) | 30 |
| Hidden size | 2048 |
| Intermediate size | 6144 |
| Num heads | 16 |
| Patch size | 14 |
| Input channels | 3 |
| Output dim → LM | 6144 |
| Spatial merge size | [Unknown/Not Disclosed] |
| Temporal patch size | [Unknown/Not Disclosed] |

_Notes:_ Config: image_size=1540

### Vision token anchors (LM vocab IDs)

| | |
|---|---|
| image_token_id | 10 |
| video_token_id | [Unknown/Not Disclosed] |
| vision_start_token_id | [Unknown/Not Disclosed] |
| vision_end_token_id | [Unknown/Not Disclosed] |

## Speculative decoding: official guidance

| | |
|---|---|
| Assessment | documented |
| Model-wide default enabled | [Unknown/Not Disclosed] |

Native draft design, framework algorithm name, physical module count, drafted-token count and recipe default are separate fields. No model-wide default-on behavior is inferred; hardware/workload-specific recipes can enable or disable speculation.

### dspark

| | |
|---|---|
| Draft weights | in_checkpoint |
| Draft model | [Unknown/Not Disclosed] |
| Recipe IDs | dspark-vllm, dspark-sglang |

- [Speculative decoding (DSpark)](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/raw/6c0166e17ab8a3d504ff1553804abec9fb0993dc/README.md): --speculative-config '{"method": "dspark", "num_speculative_tokens": 3}'
- [SGLang / Serve the Model](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/raw/6c0166e17ab8a3d504ff1553804abec9fb0993dc/README.md): --speculative-algorithm DSPARK

**dspark-vllm:** Enable embedded DSpark with vLLM

| | |
|---|---|
| Engine algorithm | dspark |
| Draft tokens | 3 |
| Token-count parameter | --speculative-config:num_speculative_tokens |
| Recipe default enabled | False |
| Engine | vllm |
| Conditions | — |

| | |
|---|---|
| --speculative-config | {"method": "dspark", "num_speculative_tokens": 3} |

**dspark-sglang:** SGLang DSpark recipe

| | |
|---|---|
| Engine algorithm | DSPARK |
| Draft tokens | 3 |
| Token-count parameter | [Unknown/Not Disclosed] |
| Recipe default enabled | True |
| Engine | sglang |
| Conditions | — |

| | |
|---|---|
| --speculative-algorithm | DSPARK |
| --max-running-requests | 64 |

## Inference execution

Assessment: documented

Only source-documented inference guidance is asserted.

### Enable embedded DSpark with vLLM (`dspark-vllm`)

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
| --speculative-config | {"method": "dspark", "num_speculative_tokens": 3} |

Card instructs adding the argument to the base command; three dense MLA BF16 draft layers propose three tokens.

**Evidence:**

- [Speculative decoding (DSpark)](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/raw/6c0166e17ab8a3d504ff1553804abec9fb0993dc/README.md): --speculative-config '{"method": "dspark", "num_speculative_tokens": 3}'

### SGLang DSpark recipe (`dspark-sglang`)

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

Engine: sglang; hardware: [Unknown/Not Disclosed]

| | |
|---|---|
| --speculative-algorithm | DSPARK |
| --max-running-requests | 64 |

Speculation is on in this card recipe; removing DSPARK serves without speculation. The target is not claimed to change.

**Evidence:**

- [SGLang / Serve the Model](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/raw/6c0166e17ab8a3d504ff1553804abec9fb0993dc/README.md): --speculative-algorithm DSPARK

## Open questions

- The total LM pretraining token count, complete phase budgets and pretraining peak learning rate are not disclosed; the report separately specifies the RL learning-rate schedule.
- The report contains architecture ablations and surgery. Only the shipped all-DSA, self-owned KV configuration is indexed as adoption.

---

_Generated from `data/extracted/mistral-large-4-1t-a52b.json` by `python -m llm_tech_matrix.extraction.render`. Edit the JSON, not this file._
