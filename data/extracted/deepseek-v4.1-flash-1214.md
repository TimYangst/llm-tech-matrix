# DeepSeek-V4.1-Flash-1214

> 中文版：[deepseek-v4.1-flash-1214.zh.md](./deepseek-v4.1-flash-1214.zh.md)

*Schema version: 10*

## Overview

| | |
|---|---|
| Family | DeepSeek |
| Released | 2026-12 |
| Openness | Open weights |
| Total parameters | [Unknown/Not Disclosed] |
| Active parameters | [Unknown/Not Disclosed] |

**Variant policy:** Public weights inspected at 1589ebaad349c28fa53ee02584ff0b48c1728522; repository-creation month is used when no release date is stated in the model card. MIT. Parsed config is identical to the pinned October checkpoint; architecture copied only after this comparison. The December card highlights parallel tool calling and shorter wall-clock completion at comparable output lengths.

## Sources

- <https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/raw/1589ebaad349c28fa53ee02584ff0b48c1728522/README.md>
- <https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/raw/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json>
- <https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/raw/1589ebaad349c28fa53ee02584ff0b48c1728522/chat_template.jinja>
- <https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/raw/1589ebaad349c28fa53ee02584ff0b48c1728522/tokenizer_config.json>
- <https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/raw/1589ebaad349c28fa53ee02584ff0b48c1728522/LICENSE>
- <https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/raw/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/README.md>
- <https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/raw/1589ebaad349c28fa53ee02584ff0b48c1728522/encoding/encoding.py>
- <https://huggingface.co/api/models/deepseek-ai/DeepSeek-V4.1-Flash-1214>
- <https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/raw/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py>
- <https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/raw/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/engram.py>
- <https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/raw/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/vision.py>
- <https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/resolve/dba1be0a40aa45a94ad051997016db3960a90277/DeepSeek_V41_Tech_Report.pdf>

## Architecture

### Backbone

| | |
|---|---|
| Layers | 40 |
| Hidden dim | 5120 |
| Context window | 1048576 |

**Context notes:** config.json max_position_embeddings=1048576 (1M tokens). Training curriculum for this dated checkpoint is not disclosed.

**Context extension:**

| | |
|---|---|
| Method | yarn |
| Trained max | [Unknown/Not Disclosed] |
| Extended max | 1048576 |
| Factor | 16.0 |
| Original max (RoPE) | 65536 |

_Notes:_ Config-declared YaRN; this does not establish a current-checkpoint pre-training curriculum.

### Attention (hybrid)

| | |
|---|---|
| Variant | hybrid |
| Heads | 64 |
| KV heads | 1 |
| Head dim | 512 |

**RoPE:** type=`yarn`, base=`10000`

RoPE scaling:

```json
{
  "rope_type": "yarn",
  "factor": 16,
  "beta_fast": 32,
  "beta_slow": 1,
  "original_max_position_embeddings": 65536,
  "compress_rope_theta": 160000
}
```

**Hybrid attention variants:**

| Name | Family | Q heads | KV heads | Head dim | RoPE | Notes |
|---|---|---|---|---|---|---|
| `sliding_window_attention` | `sliding_window` | 64 | 1 | 512 | 64 rotary dimensions; compressed branch theta=160000. | 128-token layer-local window in every layer; layers 0-1 are SWA only. |
| `csa2_full` | `other` | 64 | 1 | 512 | 64 rotary dimensions; compressed branch theta=160000. | Computes shared global KV and indexer keys; layers 2,8,14,20. |
| `csa2_reindex` | `other` | 64 | 1 | 512 | 64 rotary dimensions; compressed branch theta=160000. | Reuses global KV/indexer keys but computes fresh top-512; layers 24,28,32,36. |
| `csa2_reuse` | `other` | 64 | 1 | 512 | 64 rotary dimensions; compressed branch theta=160000. | Reuses preceding global KV and top-k; remaining 30 global-attention layers. |

**Layer pattern:** 40 backbone layers: 0-1 SWA only; 2-19 encoder CSA2 with ratio 2 and [Full, Reuse×5] repeated three times; 20-39 decoder ratio 1 with Full at 20, Reindex at 24/28/32/36 and Reuse otherwise. All layers retain local SWA. December config is identical to the pinned October config; the earlier family report provides explicitly inherited architecture context.

**Attention notes:** Current config: query low-rank projection 1280; grouped output projection 8 groups × rank 1024; partial RoPE width 64 of 512.

**Sparse attention:**

| | |
|---|---|
| Kind | `csa2` |
| Selected entries (top-k) | 512 |
| Indexer heads | 32 |
| Indexer head dim | 128 |
| KV compression ratio | 2 (encoder) / 1 (decoder) |

**Selection rule:** Full/Reindex layers score indexer keys projected from shared main KV; Reuse layers inherit top-512 indices. Layer 20 builds a candidate pool of top 2048 blocks × 8 positions (at most 16384 positions); decoder Reindex layers select within that pool (config + reference Indexer).

_Notes:_ Shapes and sharing topology from current config and reference code; the family report is earlier architecture background.

**Cross-layer sharing:**

| Kind | Shared state | Source layers | Consumer layers |
|---|---|---|---|
| `ced` | `kv_from_encoder_output` | [19] | [20] |
| `csa2` | `kv`, `indexer_keys` | [2, 8, 14, 20] | All other global-attention layers read the most recent Full layer state. |
| `csa2` | `topk_indices` | [2, 8, 14, 20, 24, 28, 32, 36] | The other 30 global-attention layers reuse the most recent index-source top-k. |

- **`ced`** (kv_from_encoder_output)
    - **Effect:** Family report: full-prompt computation is limited to the 20-layer encoder plus global-KV projection; decoder forward/replay is limited to the last 128 prompt tokens. This is a reported recipe, not a measured saving for this dated checkpoint.
    - _Notes:_ Linked family report: decoder global KV is projected from final encoder output; under CSA2, Full layer 20 materializes it for decoder reuse. The minimal current reference runs the full stack and does not implement the optimized encoder-only prefill schedule. Query-tail execution and approximate SWA replay are detailed in inference.optimizations; full-context global KV remains available.
- **`csa2`** (kv, indexer_keys)
    - _Notes:_ Current config kv_source_layer_ids and reference SharedAttentionRuntime.
- **`csa2`** (topk_indices)
    - _Notes:_ Current config index_source_layer_ids; candidate_source_layer_id=20 is an additional shared search-domain restriction.

### FFN (moe)

**MoE:**

| | |
|---|---|
| Routed experts | 384 |
| Active experts per token | 6 |
| Shared experts | 1 |
| Per-expert intermediate size | 2304 |

**Routing:** Current config: top-6 routed experts + 1 shared expert; SqrtSoftplus affinity (scoring_func=sqrtsoftplus); topk_method=noaux_tc; norm_topk_prob=true; routed_scaling_factor=1.5. Reference Gate uses correction biases for selection and unbiased scores for output weights. Current Gate has separate text/image selection biases (bias and bias_vl).

**Layer partition:** All backbone blocks instantiate MoE FFNs in inference/model.py.

### Components

| | |
|---|---|
| Activation | SwiGLU (hidden_act=silu), swiglu_limit=10.0 in current config and reference Expert. |
| Normalization | RMSNorm, rms_norm_eps=1e-20; separate hc_eps=1e-06 for Hyper-Connections. |

**Embedding notes:** vocab_size=129280; tie_word_embeddings=false. Image positions are replaced by visual embeddings in the reference Transformer.

### Residual connections

| | |
|---|---|
| Kind | `mhc` |
| Expansion factor (n_hc) | 4 |
| Solver iterations | 20 |
| Dynamic parameterization | `True` |

**Constraint:** Doubly stochastic residual mixing via Sinkhorn normalization in the current reference implementation.

_Notes:_ Current config hc_mult=4, hc_sinkhorn_iters=20.

### Auxiliary modules

**DSpark draft module**

| | |
|---|---|
| Purpose | `speculative_decoding` |
| Shipped in checkpoint | `True` |

**Architecture:** 3 draft blocks (reference inference/config.json n_mtp_layers=3), window-only attention; block_size=5; Markov rank 256; target layers [37, 38, 39].

_Notes:_ The reference Transformer constructs DSparkBlock modules when dspark_block_size is nonzero; this does not establish an MTP training objective.

### Memory modules

**Engram conditional memory**

| | |
|---|---|
| Kind | `engram` |
| Parameters | 196B (linked V4.1 family report; current table dimensions imply 196.614B embedding elements before projections) |
| Injected at layers | [1, 14] |

**Addressing:** Current config and inference/engram.py: n-gram orders 2,3,4 with 8 hash heads per order over tokenizer-compressed IDs; text only, image tokens masked.

**Table configuration:** engram_num_embeddings=[384006168,384016682]; head_dim=256; compressed vocab=99092; base vocab per hash=16000000. Current Engram projects retrieved vectors to per-HC-copy keys plus shared values and gates the update.

**Storage:** The December reference ParallelEngramEmbedding uses FP8 weights; production offload policy is not separately specified.

_Notes:_ Family-report memory count is inherited architecture context, not a December training budget.

### Parallelism / infra

Config declares CED/CSA2/Engram and DSpark components; no new December-specific parallelism recipe is disclosed. See inference.optimizations for row selection and prefix-cache replay policy.

## Training

| | |
|---|---|
| Optimizer | [Unknown/Not Disclosed] |
| Total training tokens | [Unknown/Not Disclosed] |

**LR schedule:** [Unknown/Not Disclosed]

**Data mix notes:** [Unknown/Not Disclosed]

### Alignment

**SFT:** [Unknown/Not Disclosed]

**RL method:** [Unknown/Not Disclosed]

**RLAIF:** `[Unknown/Not Disclosed]`

**Post-training stages:**

| # | Name | Method | Description |
|---|---|---|---|
| 1 | December release update | `[Unknown/Not Disclosed]` | Upgraded release; card emphasizes parallel tool calling. No December RL algorithm, training budget or reward recipe disclosed. |

**Inference modes (runtime-switchable):**

| Name | Trigger | Description |
|---|---|---|
| `reasoning_effort=low` | Pass reasoning_effort='low'. | Reasoning level low. |
| `reasoning_effort=high` | Default (numeric budget 75). | Reasoning level high. |
| `reasoning_effort=max` | Pass reasoning_effort='max'. | Reasoning level max. |

- **`reasoning_effort=low`**
    - Kwargs: `reasoning_effort=low`
- **`reasoning_effort=high`**
    - Kwargs: `reasoning_effort=high`
- **`reasoning_effort=max`**
    - Kwargs: `reasoning_effort=max`

**Reasoning effort:**

| | |
|---|---|
| API parameter | `reasoning_effort` |
| Delivery | `prompt_prefix` |
| Scale | `continuous` |
| Range | 1–100 |

| Level | Numeric value | Default | Rendering | Notes |
|---|---|---|---|---|
| `low` | 50 |  | Reasoning Effort: 50 (range 1-100, the higher the value, the more thorough the reasoning)\n\n | — |
| `high` | 75 | ✓ | Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n | — |
| `max` | 100 |  | Reasoning Effort: 100 (range 1-100, the higher the value, the more thorough the reasoning)\n\n | — |

**Applies when:** Thinking mode at conversation index 0 only.

**Unrecognized value:** Reference encoder accepts exact ints in [1,100] or named aliases; invalid values assert.

_Notes:_ Reference encoder aliases: low=50, high=75 (default), max=100; exact integer budgets 1–100 also accepted.

**Tool-call protocol:**

| | |
|---|---|
| Format | `xml-like` |
| Start token | `<｜DSML｜calls>` |
| End token | `</｜DSML｜calls>` |
| Arguments schema | DSML invoke/parameter blocks; encoding/encoding.py is authoritative over Jinja. Tool-result blocks are associated with prior calls and ordered by the call list. |

### Advanced

**Self-distillation:** [Unknown/Not Disclosed]

**Mixed precision:** [Unknown/Not Disclosed]

## Multimodal

| | |
|---|---|
| Modalities | text, image |
| Fusion | `native_early` |

**Fusion notes:** Linked V4.1 family report describes multimodal training from the start; current 1017 code retains the same architecture. Current inference/vision.py: 3×3 spatial merging followed by two linear aligner layers with GELU; projected image features replace image positions in the shared LM stream.

### Vision encoder

| | |
|---|---|
| Architecture | DeepSeek ViT with full bidirectional attention, 2D RoPE, linear RGB patch embedding, RMSNorm and SwiGLU (current inference/vision.py) |
| Depth (layers) | 32 |
| Hidden size | 1024 |
| Intermediate size | 2816 |
| Num heads | 16 |
| Patch size | 14 |
| Input channels | 3 |
| Output dim → LM | 5120 |
| Spatial merge size | 3 |
| Temporal patch size | [Unknown/Not Disclosed] |

_Notes:_ max image tokens=1024; min pixels=295936; max width/height ratio=None. No video/audio path disclosed.

### Vision token anchors (LM vocab IDs)

| | |
|---|---|
| image_token_id | 129264 |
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
| Recipe IDs | dspark-draft |

DSpark replaces a backbone MTP objective in this family; release-specific runtime activation still requires engine instructions.

- [DSpark draft training / backbone pretraining](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/resolve/dba1be0a40aa45a94ad051997016db3960a90277/DeepSeek_V41_Tech_Report.pdf): We omit the MTP module during backbone pre-training and use DSpark

**dspark-draft:** Released DSpark drafter

| | |
|---|---|
| Engine algorithm | DSpark |
| Draft tokens | [Unknown/Not Disclosed] |
| Token-count parameter | [Unknown/Not Disclosed] |
| Recipe default enabled | [Unknown/Not Disclosed] |
| Engine | [Unknown/Not Disclosed] |
| Conditions | — |

## Inference execution

Assessment: documented

Each rule preserves source/version/engine scope. Reported deployment policy, inspected implementation and independent runtime measurements are distinct. Missing query limits remain UNKNOWN; a KV window is not treated as a query cap.

### Full-length encoder prefill (`encoder-prefill`)

| | |
|---|---|
| Kind | prefill_execution |
| Phases | prefill |
| Physical layers | [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19] |
| Cycle | — |
| Operations | backbone |
| Query rows | all (prompt) |
| Approximation | [Unknown/Not Disclosed] |
| Training adaptation | [Unknown/Not Disclosed] |
| Provenance scope | family |
| Implementation status | reported_only |

Conditions: full prompt prefill without prefix-cache reuse

Family report: 8B active per prompt token versus 16B per generated token.

Zero-indexed layers 0–19. Global KV projection and decoder-tail replay remain separate work.

**Evidence:**

- [§2.2 Causal Encoder-Decoder](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/resolve/dba1be0a40aa45a94ad051997016db3960a90277/DeepSeek_V41_Tech_Report.pdf): This design allows CED to compute only the first half of the layers during the prefill phase, acquiring the upper-layer global KV cache with minimal computational cost.

### Project decoder global KV from encoder output (`decoder-global-kv`)

| | |
|---|---|
| Kind | prefill_execution |
| Phases | prefill |
| Physical layers | [20] |
| Cycle | — |
| Operations | kv_projection |
| Query rows | — |
| Approximation | [Unknown/Not Disclosed] |
| Training adaptation | [Unknown/Not Disclosed] |
| Provenance scope | family |
| Implementation status | reported_only |

**decoder_global_kv:** project, write

| | |
|---|---|
| Variant | all (prompt) |
| Cycle | — |
| Precision | [Unknown/Not Disclosed] |
| Storage | [Unknown/Not Disclosed] |

The complete causally visible encoder-output context remains available; CSA2 Full layer 20 materializes the shared decoder bank.

Requires: `encoder-prefill`

**Evidence:**

- [§2.2 / §2.3.2](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/resolve/dba1be0a40aa45a94ad051997016db3960a90277/DeepSeek_V41_Tech_Report.pdf): For the upper half layers (i.e., the decoder, l > L/2), the KV entries are not derived from their respective hidden states.

### Decoder SWA bounded replay (`decoder-bounded-replay`)

| | |
|---|---|
| Kind | bounded_replay |
| Phases | prefill |
| Physical layers | [20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39] |
| Cycle | — |
| Operations | attention, indexer, ffn, state_reconstruction |
| Query rows | tail ≤ 128 (prompt) |
| Approximation | approximate |
| Training adaptation | True |
| Provenance scope | family |
| Implementation status | not_in_inspected_reference |

Also bounds Full/Reindex indexer query rows; Reuse layers perform no indexer scoring. This does not cap global KV or the sparse top-k budget.

**decoder_global_kv:** read, reuse

| | |
|---|---|
| Variant | all (prompt) |
| Cycle | — |
| Precision | [Unknown/Not Disclosed] |
| Storage | [Unknown/Not Disclosed] |

**decoder_swa_kv:** write, read

| | |
|---|---|
| Variant | window ≤ 128 (replay_segment) |
| Cycle | — |
| Precision | [Unknown/Not Disclosed] |
| Storage | [Unknown/Not Disclosed] |

Local keys cannot precede the replay start. Used for decoding, not persisted as prefix-cache state.

Requires: `decoder-global-kv`

The report explicitly says reconstructed decoder SWA is not mathematically equivalent to a full decoder forward; it simulates the same replay during post-training. The pinned December minimal reference runs the full stack without decoder-tail row selection; this is reported deployment context, not a claim that that reference implements it.

**Evidence:**

- [§3.2.2 Decoder SWA Bounded Replay](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/resolve/dba1be0a40aa45a94ad051997016db3960a90277/DeepSeek_V41_Tech_Report.pdf): At every prefill, we replay the last nwin tokens of the prompt, feed their encoder outputs through the decoder layers under the same SWA truncation.
- [Transformer.forward](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/raw/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py): for i, layer in enumerate(self.layers):

### Reconstruct missing encoder SWA after a prefix-cache hit (`encoder-cache-replay`)

| | |
|---|---|
| Kind | bounded_replay |
| Phases | prefix_cache_replay |
| Physical layers | [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19] |
| Cycle | — |
| Operations | state_reconstruction |
| Query rows | — |
| Approximation | approximate |
| Training adaptation | [Unknown/Not Disclosed] |
| Provenance scope | family |
| Implementation status | reported_only |

**replayed_prefix_swa:** recompute

| | |
|---|---|
| Variant | tail ≤ 128 (cached_prefix) |
| Cycle | — |
| Precision | [Unknown/Not Disclosed] |
| Storage | [Unknown/Not Disclosed] |

**cached_global_kv:** read, reuse

| | |
|---|---|
| Variant | all (cached_prefix) |
| Cycle | — |
| Precision | [Unknown/Not Disclosed] |
| Storage | [Unknown/Not Disclosed] |

Replayed prefix global KV is not recomputed or overwritten.

**suffix_global_and_swa_kv:** write

| | |
|---|---|
| Variant | all (uncached_suffix) |
| Cycle | — |
| Precision | [Unknown/Not Disclosed] |
| Storage | [Unknown/Not Disclosed] |

Conditions: prefix-cache hit with missing encoder SWA KV

Query work is the replay tail plus an arbitrary-length uncached suffix, so query_rows is not falsely capped at 128. Cache values can depend on the hit boundary.

**Evidence:**

- [§3.2.2 Encoder SWA Bounded Replay](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/resolve/dba1be0a40aa45a94ad051997016db3960a90277/DeepSeek_V41_Tech_Report.pdf): When the encoder SWA KV is missing, we replay the last nwin tokens of the cached prefix and process them together with the uncached suffix.

### Skip indexer work in CSA2 Reuse layers (`csa2-index-reuse`)

| | |
|---|---|
| Kind | index_reuse |
| Phases | prefill, decode |
| Physical layers | [3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 15, 16, 17, 18, 19, 21, 22, 23, 25, 26, 27, 29, 30, 31, 33, 34, 35, 37, 38, 39] |
| Cycle | — |
| Operations | indexer |
| Query rows | none (current_step) |
| Approximation | [Unknown/Not Disclosed] |
| Training adaptation | [Unknown/Not Disclosed] |
| Provenance scope | family |
| Implementation status | reported_only |

**main_kv:** reuse, read

| | |
|---|---|
| Variant | all (prompt) |
| Cycle | — |
| Precision | [Unknown/Not Disclosed] |
| Storage | [Unknown/Not Disclosed] |

**topk_indices:** reuse, read

| | |
|---|---|
| Variant | current (current_step) |
| Cycle | — |
| Precision | [Unknown/Not Disclosed] |
| Storage | [Unknown/Not Disclosed] |

Only indexer-Q projection/scoring is skipped here; each layer still computes its own attention query and layer-local SWA KV.

**Evidence:**

- [§2.3.2 Reuse Mode](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/resolve/dba1be0a40aa45a94ad051997016db3960a90277/DeepSeek_V41_Tech_Report.pdf): Both main KV entries and Top-K indices are shared with the previous layer.

### Released DSpark drafter (`dspark-draft`)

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
| Provenance scope | family |
| Implementation status | reported_only |

Family-reported DSpark draft. Three draft blocks and dspark_block_size=5 are architecture/config facts, not a universal engine draft-token setting. No default-on runtime instruction is inferred from shipped weights.

**Evidence:**

- [DSpark draft training / backbone pretraining](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/resolve/dba1be0a40aa45a94ad051997016db3960a90277/DeepSeek_V41_Tech_Report.pdf): We omit the MTP module during backbone pre-training and use DSpark

## Open questions

- The release-specific pretraining token count, learning-rate schedule and full post-training recipe are not disclosed in the registered sources.
- The December card does not restate total/active parameter counts. No new counts or inherited December training facts are assumed from the unchanged config.
- The December minimal reference implements a full-stack forward rather than the reported optimized prefill/replay path. No independent benchmark or version-specific production-implementation verification is claimed.

---

_Generated from `data/extracted/deepseek-v4.1-flash-1214.json` by `python -m llm_tech_matrix.extraction.render`. Edit the JSON, not this file._
