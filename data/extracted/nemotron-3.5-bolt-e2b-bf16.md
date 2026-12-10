# NVIDIA Nemotron 3.5 Bolt E2B (BF16)

> 中文版：[nemotron-3.5-bolt-e2b-bf16.zh.md](./nemotron-3.5-bolt-e2b-bf16.zh.md)

*Schema version: 8*

## Overview

| | |
|---|---|
| Family | Nemotron |
| Released | 2026-12 |
| Openness | Open weights |
| Total parameters | 5B |
| Active parameters | 2B effective (vendor terminology; dense, not top-k expert activation) |

**Variant policy:** BF16 Gemma-4-E2B-it derivative released December 4 under OpenMDW-1.1 (base Gemma 4 terms also described in the card). The 2GB GGUF sibling is separate. Vendor declares text input/output and explicitly disables image/video/audio in its serving recipe even though inherited multimodal configs remain in config.json.

## Sources

- <https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16/resolve/a72c56a64fbff24246ca8ffb44e7e445c1d08631/config.json>
- <https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16/resolve/a72c56a64fbff24246ca8ffb44e7e445c1d08631/README.md>
- <https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16/resolve/a72c56a64fbff24246ca8ffb44e7e445c1d08631/chat_template.jinja>
- <https://huggingface.co/api/models/nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16>
- <https://raw.githubusercontent.com/huggingface/transformers/4e572ec9c9b543a15b5cacdb775037f6d43ea845/src/transformers/models/gemma4/modeling_gemma4.py>

## Architecture

### Backbone

| | |
|---|---|
| Layers | 35 |
| Hidden dim | 1536 |
| Context window | 65536 |

**Context notes:** Card and reference serving command use a 65536-token total sequence cap; card separately says up to 64K input and up to 64K output. Inherited max_position_embeddings=131072 is retained here as a config discrepancy, not silently advertised as validated input+output capacity.

### Attention (hybrid)

| | |
|---|---|
| Variant | hybrid |
| Heads | 8 |
| KV heads | 1 |
| Head dim | 512 |

**RoPE:** type=`standard`, base=`[Unknown/Not Disclosed]`

RoPE scaling:

```json
{
  "full_attention": {
    "partial_rotary_factor": 0.25,
    "rope_theta": 1000000.0,
    "rope_type": "proportional"
  },
  "sliding_attention": {
    "rope_theta": 10000.0,
    "rope_type": "default"
  }
}
```

**Hybrid attention variants:**

| Name | Family | Q heads | KV heads | Head dim | RoPE | Notes |
|---|---|---|---|---|---|---|
| `sliding_window_attention` | `sliding_window` | 8 | 1 | 256 | Default RoPE theta 10000. | 28 sliding blocks, window 512. |
| `gqa` | `gqa` | 8 | 1 | 512 | Proportional partial RoPE theta 1000000, partial_rotary_factor=0.25. | 7 global blocks. |

**Layer pattern:** Four sliding-attention layers followed by one global layer, repeated seven times.

**Attention notes:** No MoE: enable_moe_block=false; expert counts are null. The card's effective count must not be interpreted as sparse expert activation.

**Cross-layer sharing:**

| Kind | Shared state | Source layers | Consumer layers |
|---|---|---|---|
| `cla` | `kv` | [Unknown/Not Disclosed] | [Unknown/Not Disclosed] |

- **`cla`** (kv)
    - _Notes:_ Config num_kv_shared_layers=20. Pinned Transformers implementation reuses the last non-sharing KV state of the matching attention type; exact IDs are not reconstructed from an unregistered config implementation.

### FFN (dense)

**Dense intermediate size:** `6144 base; 12288 on KV-reuse layers (use_double_wide_mlp=true)`

**Layer partition:** All FFNs are dense. Pinned Gemma4 implementation doubles the base intermediate width on KV-reuse layers; config reserves 20 of 35 layers for KV sharing.

### Components

| | |
|---|---|
| Activation | GELU (gelu_pytorch_tanh). |
| Normalization | RMSNorm epsilon 1e-6; final logit softcap 30. |

**Embedding notes:** Tied vocabulary 262144. Per-layer token inputs have width 256; their lookup capacity contributes to total versus effective parameter accounting.

### Memory modules

**Gemma per-layer token inputs**

| | |
|---|---|
| Kind | `per_layer_embedding` |
| Parameters | [Unknown/Not Disclosed] |
| Injected at layers | [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34] |

**Addressing:** Token-ID lookup (not n-gram hashing); per-layer input path in pinned Gemma4 implementation.

**Table configuration:** hidden_size_per_layer_input=256; vocab_size_per_layer_input=262144; gated projection into the 1536-wide hidden stream.

_Notes:_ This is separate from ordinary token embeddings. The model card does not separately quantify these parameters.

### Parallelism / infra

[Unknown/Not Disclosed]

## Training

| | |
|---|---|
| Optimizer | [Unknown/Not Disclosed] |
| Total training tokens | [Unknown/Not Disclosed] |

**LR schedule:** [Unknown/Not Disclosed]

**Data mix notes:** Post-training data cutoff May 2026. The card's >20T-token dataset inventory is not a measurement of this derivative's additional post-training tokens.

### Alignment

**SFT:** [Unknown/Not Disclosed]

**RL method:** On-policy distillation from Nemotron 3.5 Bolt E4B-BF16; same environments as the teacher's GRPO training, without evidence that E2B itself ran GRPO.

**RLAIF:** `[Unknown/Not Disclosed]`

**Post-training stages:**

| # | Name | Method | Description |
|---|---|---|---|
| 1 | Teacher on-policy distillation | `distillation` | Further post-train Gemma-4-E2B-it from Bolt E4B teacher on a reward-reprofiled environment blend using NeMo RL and NeMo Gym. |

**Inference modes (runtime-switchable):**

| Name | Trigger | Description |
|---|---|---|
| `thinking` | enable_thinking=true | Thinking mode; runtime thinking budget is separately controllable. |
| `non-thinking` | enable_thinking=false | Direct-answer mode. |
| `conversational` | conversational_mode=true | Low-latency conversational prompt behavior, independent of the thinking toggle. |

- **`thinking`**
    - Kwargs: `enable_thinking=true`
    - Recommended sampling: `temperature=1.0`, `top_p=0.95`
- **`non-thinking`**
    - Kwargs: `enable_thinking=false`
    - Recommended sampling: `temperature=1.0`, `top_p=0.95`
- **`conversational`**
    - Kwargs: `conversational_mode=true`

### Advanced

**Self-distillation:** [Unknown/Not Disclosed]

**Mixed precision:** [Unknown/Not Disclosed]

## Open questions

- Card total/effective count is 5B/2B; this is a dense Gemma-derived decoder, not a MoE active-parameter pair.
- The release serving cap is 64K, while inherited config permits 128K positions. No independent long-context run was performed.
- Carried vision/audio configs do not establish supported multimodal inputs for the text-only release.
- Post-training token count, optimizer, learning-rate schedule, and exact parameter accounting are undisclosed.

---

_Generated from `data/extracted/nemotron-3.5-bolt-e2b-bf16.json` by `python -m llm_tech_matrix.extraction.render`. Edit the JSON, not this file._
