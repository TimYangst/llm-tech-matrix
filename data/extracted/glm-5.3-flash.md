# GLM-5.3-Flash

> 中文版：[glm-5.3-flash.zh.md](./glm-5.3-flash.zh.md)

*Schema version: 10*

## Overview

| | |
|---|---|
| Family | GLM-5 |
| Released | 2026-08 |
| Openness | Open weights |
| Total parameters | 320B |
| Active parameters | 18B |

**Variant policy:** **A new architecture line, not a 5.2 refresh.** HF class is `Glm5NextForConditionalGeneration` (model_type `glm5_next`) versus `GlmMoeDsaForCausalLM` for GLM-5 / 5.1 / 5.2 — the 'Next' naming mirrors Qwen's `qwen4_exp` move of shipping a next-generation architecture under a current version number. README: 'GLM-5.3-Flash starts from a newly trained base model, with its architecture and training recipe redesigned around capability and efficiency.' It is also **the first natively multimodal model in the GLM-5 series**. Distribution differs from every prior GLM record: the primary `GLM-5.3-Flash` repo ships **FP8-quantized weights** (`quantization_config`: e4m3, dynamic activation scaling) with a separate `GLM-5.3-Flash-BF16` repo for the unquantized checkpoint — the reverse of the GLM-5 / 5.1 / 5.2 pattern where bf16 was primary and FP8 the sibling. MIT licence, as with 5.2. Runtime modes: `reasoning_effort` ∈ {low, high, max} (max default) — the low level is new — and **`enable_thinking` is gone**: the template always opens a `<think>` block, so there is no non-thinking mode. `clear_thinking` now defaults to false, i.e. **full reasoning history is preserved by default**. Full-size GLM-5.3 is a separate GLM-5.2-base post-training release, not the 320B glm5_next Flash backbone; see the GLM-5.3 record.

## Sources

- <https://huggingface.co/zai-org/GLM-5.3-Flash/raw/main/config.json>
- <https://huggingface.co/zai-org/GLM-5.3-Flash/raw/main/chat_template.jinja>
- <https://huggingface.co/zai-org/GLM-5.3-Flash/raw/main/tokenizer_config.json>
- <https://huggingface.co/zai-org/GLM-5.3-Flash/raw/main/README.md>
- <https://arxiv.org/pdf/2602.15763>
- <https://huggingface.co/zai-org/GLM-5.3-Flash/raw/main/processor_config.json>
- <https://z.ai/blog/glm-5.3-flash>
- <https://huggingface.co/zai-org/GLM-5.3/raw/ba32f8c19c8738e2c57c71798c601d477a7bf844/README.md>
- <https://cookbook.sglang.io/autoregressive/GLM/GLM-5.3-Flash>
- <https://recipes.vllm.ai/zai-org/GLM-5.3-Flash>
- <https://huggingface.co/zai-org/GLM-5.3-Flash/raw/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/config.json>
- <https://huggingface.co/zai-org/GLM-5.3-Flash/raw/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/README.md>
- <https://cookbook.sglang.io/autoregressive/GLM/GLM-5.3-Flash.md>

## Architecture

### Backbone

| | |
|---|---|
| Layers | 45 |
| Hidden dim | 4096 |
| Context window | 1048576 |

**Context notes:** 1,048,576 native, carried over from GLM-5.2's 1M window. No YaRN or other scaling block is documented — the window is native. Long-context serving cost is the stated design driver: 'we introduce a hybrid architecture combining sparse and linear attention, sharply reducing long-context serving costs while preserving precise long-context capabilities'.

### Attention (hybrid)

| | |
|---|---|
| Variant | hybrid |
| Heads | 64 |
| KV heads | [Unknown/Not Disclosed] |
| Head dim | [Unknown/Not Disclosed] |

**RoPE:** type=`none`, base=`[Unknown/Not Disclosed]`

**MLA-specific:**

| | |
|---|---|
| kv_lora_rank | 512 |
| q_lora_rank | 1536 |
| qk_nope_head_dim | 256 |
| qk_rope_head_dim | 0 |
| v_head_dim | 256 |

**Hybrid attention variants:**

| Name | Family | Q heads | KV heads | Head dim | RoPE | Notes |
|---|---|---|---|---|---|---|
| `kda_linear_attention` | `linear_attention` | 64 | 64 | 128 | Not applicable — linear attention carries position implicitly in its recurrent state. | **Z.AI adopts Kimi Delta Attention.** `config.text_config.linear_attn_config` = {num_heads: 64, head_dim: 128, short_conv_kernel_size: 4, gate_lower_bound: -5.0}, and the layer list is literally named `kda_layers`. This is the first time in this repo that a KDA-family linear attention appears outside Moonshot's own models (Kimi Linear → Kimi K3). `gate_lower_bound=-5.0` bounds the decay gate from below, capping how fast the recurrent state can be forgotten. 34 of 45 layers. |
| `dsa_mla` | `sparse_softmax_attention` | 64 | [Unknown/Not Disclosed] | 256 | **NoPE** — `mla_use_nope: true` with `qk_rope_head_dim: 0` and `qk_nope_head_dim: 256`. GLM's MLA path drops rotary position encoding entirely, relying on the interleaved KDA layers to carry position. This is the same choice Kimi K3 made and the opposite of Qwen3.8-Flash-Next, which tested NoPE and rejected it for post-training generation behaviour. | MLA with DSA sparsification (config layer type `deepseek_sparse_attention`). Down-projections `kv_lora_rank=512` / `q_lora_rank=1536` (narrower q path than GLM-5.2's 2048), `v_head_dim=256`. 11 of 45 layers. |

**Layer pattern:** (K,K,K,S)×11 + K with K=kda_linear_attention, S=dsa_mla. `config.text_config.layer_types` is 34 `linear_attention` + 11 `deepseek_sparse_attention`, with the sparse layers at indices 3, 7, 11, … 43 and a trailing KDA layer at 44. The same **3:1 linear-to-full cadence** Qwen uses in its hybrid line and Kimi K3 uses for KDA:Gated-MLA — three vendors independently converged on 3:1.

**Attention notes:** Three separate efficiency mechanisms compose in this stack: 3:1 KDA linear attention (constant-state token mixing on 34 layers), NoPE MLA (no rotary, low-rank KV) on the remaining 11, and key-pooled DSA on top of those 11. `head_dim` is set to 0 in the config because neither path uses the plain per-head dim.

**Sparse attention:**

| | |
|---|---|
| Kind | `dsa` |
| Selected entries (top-k) | 2048 |
| Indexer heads | 32 |
| Indexer head dim | 128 |
| KV compression ratio | 4 (indexer keys pooled 4:1 before scoring — `index_kpool=4`, `index_kpool_compress=true`) |

**Selection rule:** Top-k by lightning-indexer score, but over **pooled key blocks** rather than individual tokens: `index_kpool=4` with `index_kpool_compress=true` compresses the key sequence 4:1 before scoring, and `index_kpool_always_select_tail=true` forces the trailing (incomplete) block to always be selected.

**Training recipe:** [Unknown/Not Disclosed] — the model is described as starting from a newly trained base, so DSA is presumably trained in rather than retrofitted, but no recipe is given for either the indexer or the key-pooling.

_Notes:_ **This is the same idea Qwen shipped as QSA, appearing at another vendor within days.** GLM-5.2's answer to DSA's residual $`O(L^2)`$ indexer cost was cross-layer index sharing (IndexShare); GLM-5.3-Flash's answer is within-layer key compression — which is precisely the trade Qwen's Qwen3.8-Flash-Next report argued for, on the grounds that cross-layer sharing weakens in hybrid stacks where full-attention layers are separated by linear-attention layers. GLM-5.3-Flash *is* such a hybrid stack, and it switched sides accordingly: `index_share_for_mtp_iteration=true` remains (index reuse into MTP steps), but the per-layer `indexer_types` Full/Shared partition of GLM-5.2 is gone — every one of the 11 sparse layers computes its own selection. See [qsa](../../docs/glossary/qsa.md) and [indexshare](../../docs/glossary/indexshare.md).

### FFN (hybrid)

**Dense intermediate size:** `12288`

**MoE:**

| | |
|---|---|
| Routed experts | 288 |
| Active experts per token | 8 |
| Shared experts | 1 |
| Per-expert intermediate size | 2048 |

**Routing:** Auxiliary-loss-free routing (`topk_method='noaux_tc'`) with sigmoid affinity scoring, `routed_scaling_factor=2.5`, `norm_topk_prob=true`, `n_group=1` / `topk_group=1`, `moe_router_dtype='float32'` — the GLM-5 line's routing carried over unchanged. Expert count rises 256 → **288** while per-expert width stays 2048 and top-k stays 8, so sparsity increases (8/288 ≈ 2.8% vs 8/256 = 3.1%). A `router_aux_loss_coef=0.001` key is also present alongside `noaux_tc`; under aux-loss-free routing this coefficient is not the primary balancing mechanism.

**Layer partition:** First 3 of 45 layers are dense FFN (intermediate_size=12288); the remaining 42 are MoE. `first_k_dense_replace=3`, and the config also enumerates `mlp_layer_types` (3 `dense` + 42 `sparse`). Note the dense layers coincide with KDA layers 0-2, so the bottom of the stack is linear-attention + dense-FFN throughout.

### Components

| | |
|---|---|
| Activation | SwiGLU with **clamping** — `swiglu_limit: 10.0`, present in both the text config and the vision config. This is the same guard DeepSeek-V4 introduced as SwiGLU Clamping and that Qwen3.8-Flash-Next explicitly reports *not* needing; GLM adopts it here. |
| Normalization | RMSNorm, `rms_norm_eps=1e-05`. `attention_bias=false` on the text side; the vision encoder sets `attention_bias=true`. |

**Embedding notes:** `tie_word_embeddings=false`, `vocab_size=154880` — the GLM-5 line's vocabulary, unchanged, now carrying multimodal control ids: image 154854, video 154855, image_start/end 154830/154831, video_start/end 154832/154833. Three EOS ids (154820 / 154827 / 154829) and `pad_token_id=154820` as before.

### Residual connections

| | |
|---|---|
| Kind | `mhc` |
| Expansion factor (n_hc) | 4 |
| Solver iterations | 20 |
| Dynamic parameterization | `[Unknown/Not Disclosed]` |

**Constraint:** Manifold constraint via Sinkhorn-Knopp projection onto doubly stochastic matrices, `hc_eps=1e-06`.

_Notes:_ **Z.AI adopts DeepSeek-V4's Manifold-Constrained Hyper-Connections.** `mhc: true`, `hc_mult: 4` (4× widened residual stream), `hc_sinkhorn_iters: 20`, `hc_eps: 1e-06`. README: 'The model also adopts Manifold-Constrained Hyper-Connections (mHC) to further improve scaling efficiency.' The FP8 `modules_to_not_convert` list confirms the implementation ships per-layer `hc_attn_base` / `hc_attn_fn` / `hc_attn_scale` and `hc_ffn_*` tensors, all held out of quantization, plus a `hyper_connection` module — i.e. a separate mHC block for the attention and FFN sublayers of every layer, matching DeepSeek-V4's structure. Whether the read/write operators are data-dependent (as in mHC's dynamic form) is not stated. This is the **second vendor to ship mHC**, and it lands the same month Qwen shipped Gated Residual — a third design in the same widened-residual family that deliberately drops the Sinkhorn-constrained mixing operator GLM keeps here.

### Auxiliary modules

**MTP layer**

| | |
|---|---|
| Purpose | `multi_token_prediction / speculative_decoding` |
| Shipped in checkpoint | `True` |

**Architecture:** `num_nextn_predict_layers=1`, parameter-shared MTP as in the GLM-5 line.

**How to enable:** [Unknown/Not Disclosed] — README links SGLang / vLLM / TokenSpeed / KTransformers recipes rather than printing flags.

_Notes:_ `index_share_for_mtp_iteration=true` carries over from GLM-5.2: the DSA top-k selections are reused across MTP speculative-decoding iterations rather than recomputed per step.

### Parallelism / infra

[Unknown/Not Disclosed]. The model card defers to the GLM-5 family report (arXiv 2602.15763), which predates this architecture.

## Training

| | |
|---|---|
| Optimizer | [Unknown/Not Disclosed] for GLM-5.3-Flash specifically. The GLM-5 family report documents Muon with Z.AI's 'Muon Split' per-head adaptation; whether that carries into the redesigned recipe is not stated. |
| Total training tokens | 30T (multimodal pre-training corpus; README: 'our latest 30T-token multimodal pre-training corpus') |

**LR schedule:** [Unknown/Not Disclosed]

**Data mix notes:** The one concrete pre-training disclosure is the corpus size: a **30T-token multimodal corpus**, described as 'our latest'. No modality split, no domain mix, no curriculum. The model is explicitly a fresh base: 'GLM-5.3-Flash starts from a newly trained base model, with its architecture and training recipe redesigned around capability and efficiency.' The efficiency claim is the headline: 320B total / 18B active, outperforming GLM-5.2 'across benchmarks and real-world workloads at one-tenth the price, while approaching Claude Opus 4.8 on coding and agentic benchmarks'. No benchmark table is inlined in the model card (results are shipped as an image), so no numeric deltas are recorded here — see open_questions.

### Training objectives (beyond next-token prediction)

**Multi-Token Prediction (MTP):**

| | |
|---|---|
| Depth (D) | [Unknown/Not Disclosed] |
| Loss weight schedule | [Unknown/Not Disclosed] |

_Shared modules:_ `num_nextn_predict_layers=1`, parameter-shared, as in the GLM-5 line.

### Alignment

**SFT:** [Unknown/Not Disclosed]

**RL method:** [Unknown/Not Disclosed]

**RLAIF:** `[Unknown/Not Disclosed]`

**Inference modes (runtime-switchable):**

| Name | Trigger | Description |
|---|---|---|
| `thinking / reasoning_effort=max` | Default, and unconditional — the template resolves `effective_reasoning_effort` before any thinking check and emits `<|system|>Reasoning Effort: Max` as the prompt prefix. Unlike GLM-5.2, the effort line is no longer guarded by `enable_thinking`, because there is no `enable_thinking`. | Deepest reasoning level. |
| `thinking / reasoning_effort=high` | `reasoning_effort="high"`. The template accepts `'low'` and `'high'` and silently falls back to `max` for anything else. | Intermediate reasoning level. |
| `thinking / reasoning_effort=low` | `reasoning_effort="low"`. **New in 5.3-Flash** — GLM-5.2 accepted only {high, max}. | Cheapest reasoning level, extending the effort axis downward as the model targets Flash-tier cost. |
| `preserved thinking (default ON)` | Default. `clear_thinking` now defaults to `false` (`clear_thinking if clear_thinking is defined else false`), so `<think>` blocks from the entire history are retained unless the caller passes `clear_thinking=true`. GLM-5.2's default was the opposite — latest-turn-only. | Full multi-turn reasoning carryover by default. The same default flip Qwen made with `preserve_thinking` in the Qwen3.8 generation, arrived at independently and expressed through the inverse-polarity kwarg. |

- **`thinking / reasoning_effort=max`**
    - Kwargs: `reasoning_effort=max`
    - Recommended sampling: `temperature=1.0`, `top_p=0.95`
- **`thinking / reasoning_effort=high`**
    - Kwargs: `reasoning_effort=high`
- **`thinking / reasoning_effort=low`**
    - Kwargs: `reasoning_effort=low`
- **`preserved thinking (default ON)`**
    - Kwargs: `clear_thinking=false`

**Reasoning effort:**

| | |
|---|---|
| API parameter | `reasoning_effort` |
| Delivery | `prompt_prefix` |
| Scale | `discrete` |

| Level | Numeric value | Default | Rendering | Notes |
|---|---|---|---|---|
| `max` | — | ✓ | '<\|system\|>Reasoning Effort: Max' as the prompt prefix | — |
| `high` | — |  | [Unknown/Not Disclosed] | — |
| `low` | — |  | [Unknown/Not Disclosed] | New in 5.3-Flash; GLM-5.2 accepted only {high, max}. |

**Applies when:** Unconditional — resolved before any thinking check; there is no enable_thinking in this template.

**Unrecognized value:** Accepts 'low' and 'high'; anything else silently falls back to 'max'.

**Tool-call protocol:**

| | |
|---|---|
| Format | `xml-like` |
| Start token | `<tool_call>` |
| End token | `</tool_call>` |
| Arguments schema | GLM-line XML-like format with per-arg key/value blocks and tool schemas declared as JSON in a `<tools>` system block. The template adds a `tool_references_to_response` macro that expands a `tool_reference` back into a full `<tool_response><tools>…</tools></tool_response>` payload — the MCP-style lazy tool-loading mechanism introduced in GLM-5.1, now with an explicit rehydration path. |

_Notes:_ The README links SGLang / vLLM / TokenSpeed / KTransformers cookbooks rather than printing parser flags.

### Advanced

**Self-distillation:** [Unknown/Not Disclosed]

**Mixed precision:** [Unknown/Not Disclosed] for training. Notably the **primary released checkpoint is FP8** (e4m3, dynamic activation scaling) with bf16 shipped separately as `GLM-5.3-Flash-BF16`, inverting the GLM-5 / 5.1 / 5.2 convention.

### Quantization (shipped weights)

| | |
|---|---|
| Weight format | `FP8 (e4m3)` |
| Activation format | `dynamic per-tensor scaling (`activation_scheme: dynamic`)` |
| Method | `[Unknown/Not Disclosed] — the config records the released format but not whether it came from QAT or post-hoc conversion. Z.AI used INT4 QAT during SFT for GLM-5; no equivalent statement is made here.` |

**Scope:** Backbone linear layers. Held out of quantization (`modules_to_not_convert`): the full mHC apparatus (`hyper_connection`, per-layer `hc_attn_base/fn/scale`, `hc_ffn_base/fn/scale`), all KDA state-path tensors (`A_log`, `dt_bias`, conv1d kernels, the a/b/f/g low-rank projections, `o_norm`), every layernorm, `lm_head`, `model.embed_tokens`, `mapping_proj`, and the `attn_mha` / `attn_mqa` paths.

**Pipeline stage:** Released-checkpoint format; the primary repo ships FP8 and `GLM-5.3-Flash-BF16` ships the unquantized weights.

_Notes:_ The exclusion list is itself informative: it is a precise inventory of the components Z.AI considers numerically fragile — the widened-residual mHC operators and the linear-attention recurrent state path, exactly the two newest parts of the architecture.

**Stability tricks:** Three guards visible in the config, all borrowed rather than invented: `swiglu_limit=10.0` (SwiGLU clamping, from DeepSeek-V4), `moe_router_dtype='float32'` (carried from GLM-5.2), and `gate_lower_bound=-5.0` on the KDA decay gate. The mHC Sinkhorn projection (`hc_sinkhorn_iters=20`) is also a stability-bearing constraint. No narrative stability discussion is published for this model.

## Multimodal

| | |
|---|---|
| Modalities | text, image, video |
| Fusion | `native_early` |

**Fusion notes:** **The first natively multimodal model in the GLM-5 series** (README). Vision tokens are inlined into the shared backbone via dedicated control ids (`<|begin_of_image|>` / `<|image|>` / `<|end_of_image|>` and the video equivalents), and `vision_config.out_hidden_size=4096` matches the LM hidden size. A `projection_intermediate_size=10240` indicates an MLP projector between encoder and backbone rather than direct dimension matching. Note the HF `pipeline_tag` is still `text-generation` despite the multimodal class and processor config — a metadata lag, not a capability statement.

### Vision encoder

| | |
|---|---|
| Architecture | ViT (`vision_config.model_type = glm5_next_vision`), 24 layers, `attention_bias=true`, SwiGLU with the same `swiglu_limit=10.0` clamp as the text side. Fixed `image_size=448` rather than the native-resolution approach Qwen and Moonshot use. |
| Depth (layers) | 24 |
| Hidden size | 1024 |
| Intermediate size | 4096 |
| Num heads | 16 |
| Patch size | 14 |
| Input channels | 3 |
| Output dim → LM | 4096 |
| Spatial merge size | 2 |
| Temporal patch size | 2 |

_Notes:_ `hidden_act=silu`, `rms_norm_eps=1e-05`, `projection_intermediate_size=10240`. A compact encoder relative to the models it sits alongside (Qwen3.8's is 27 layers / 1152 hidden; Kimi's MoonViT-V2 is trained from scratch at larger scale), consistent with the Flash-tier cost target.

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
| Recipe IDs | mtp-sglang-low-latency |

Native parameter-shared NextN/MTP head. SGLang may expose it under EAGLE; that interface name is not the draft architecture.

- [num_nextn_predict_layers](https://huggingface.co/zai-org/GLM-5.3-Flash/raw/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/config.json): "num_nextn_predict_layers": 1

### dflash

| | |
|---|---|
| Draft weights | separate_checkpoint |
| Draft model | incoai/GLM-5.3-Flash-DFlash2 |
| Recipe IDs | dflash2-sglang |

- [Change the speculative algorithm](https://cookbook.sglang.io/autoregressive/GLM/GLM-5.3-Flash.md): DFlash2 swaps the in-checkpoint MTP head for the trained block-diffusion draft in incoai/GLM-5.3-Flash-DFlash2

**mtp-sglang-low-latency:** SGLang low-latency MTP

| | |
|---|---|
| Engine algorithm | EAGLE |
| Draft tokens | 6 |
| Token-count parameter | --speculative-num-draft-tokens |
| Recipe default enabled | True |
| Engine | sglang |
| Conditions | Low Latency; excluding MI355X concurrency 1–8; without DP-Attention |

| | |
|---|---|
| --speculative-algorithm | EAGLE |
| --speculative-num-steps | 5 |
| --speculative-eagle-topk | 1 |
| --speculative-num-draft-tokens | 6 |

**dflash2-sglang:** External DFlash2 option

| | |
|---|---|
| Engine algorithm | DFLASH |
| Draft tokens | [Unknown/Not Disclosed] |
| Token-count parameter | [Unknown/Not Disclosed] |
| Recipe default enabled | False |
| Engine | sglang |
| Conditions | colocated serving without DP-Attention; not MI355X |

| | |
|---|---|
| --speculative-draft-model-path | incoai/GLM-5.3-Flash-DFlash2 |

## Inference execution

Assessment: documented

Each rule preserves source/version/engine scope. Reported deployment policy, inspected implementation and independent runtime measurements are distinct. Missing query limits remain UNKNOWN; a KV window is not treated as a query cap.

### Pool indexer keys before DSA scoring (`indexer-key-pooling`)

| | |
|---|---|
| Kind | indexer_execution |
| Phases | prefill, decode |
| Physical layers | 11 DSA/MLA layers in the hybrid backbone |
| Cycle | — |
| Operations | indexer |
| Query rows | [Unknown/Not Disclosed] (prompt) |
| Approximation | [Unknown/Not Disclosed] |
| Training adaptation | [Unknown/Not Disclosed] |
| Provenance scope | release |
| Implementation status | reported_only |

Pooling reduces the key sequence; no last-128 query instruction is disclosed.

**indexer_keys:** project, read

| | |
|---|---|
| Variant | compressed / 4:1 (prompt) |
| Cycle | — |
| Precision | [Unknown/Not Disclosed] |
| Storage | [Unknown/Not Disclosed] |

index_kpool_compress=true; the trailing incomplete block is always selected by config.

**Evidence:**

- [index_kpool / index_kpool_compress](https://huggingface.co/zai-org/GLM-5.3-Flash/raw/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/config.json): "index_kpool": 4

### Share DSA selections into MTP iterations (`mtp-indexshare`)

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

Config declaration; per-layer IndexShare is absent from this hybrid stack.

**Evidence:**

- [index_share_for_mtp_iteration](https://huggingface.co/zai-org/GLM-5.3-Flash/raw/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/config.json): "index_share_for_mtp_iteration": true

### Size KDA recurrent-state and attention-KV pools separately (`hybrid-cache-pools`)

| | |
|---|---|
| Kind | kv_cache |
| Phases | prefill, decode, prefix_cache_replay |
| Physical layers | hybrid KDA and sparse-attention layers |
| Cycle | — |
| Operations | state_caching |
| Query rows | — |
| Approximation | [Unknown/Not Disclosed] |
| Training adaptation | [Unknown/Not Disclosed] |
| Provenance scope | engine |
| Implementation status | reported_only |

**attention_kv:** write, read

| | |
|---|---|
| Variant | all (prompt) |
| Cycle | — |
| Precision | [Unknown/Not Disclosed] |
| Storage | GPU KV pool |

**kda_recurrent_state:** write, read, reuse

| | |
|---|---|
| Variant | current (current_step) |
| Cycle | — |
| Precision | [Unknown/Not Disclosed] |
| Storage | KDA state pool |

Engine: sglang; hardware: [Unknown/Not Disclosed]

| | |
|---|---|
| --mamba-radix-cache-strategy | extra_buffer_lazy |

The default ratio 0.25 favors KV capacity; listed high-throughput GPU recipes pin 0.9 when recurrent-state slots cap concurrency. These are memory-pool ratios, not token-window sizes. The recipe says to tune from request length and printed pool capacities.

**Evidence:**

- [Change the speculative algorithm / Size both memory pools](https://cookbook.sglang.io/autoregressive/GLM/GLM-5.3-Flash.md): GLM-5.3-Flash defaults to --mamba-full-memory-ratio 0.25 with --mamba-radix-cache-strategy extra_buffer_lazy

### SGLang low-latency MTP (`mtp-sglang-low-latency`)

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
| --speculative-algorithm | EAGLE |
| --speculative-num-steps | 5 |
| --speculative-eagle-topk | 1 |
| --speculative-num-draft-tokens | 6 |

Conditions: Low Latency; excluding MI355X concurrency 1–8; without DP-Attention

High Throughput starts speculation off. MI355X at concurrency 1–8 uses 3/1/4; the listed 5/1/6 is not universal.

**Evidence:**

- [Change the speculative algorithm](https://cookbook.sglang.io/autoregressive/GLM/GLM-5.3-Flash.md): SGLang serves MTP through --speculative-algorithm EAGLE

### External DFlash2 option (`dflash2-sglang`)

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
| --speculative-draft-model-path | incoai/GLM-5.3-Flash-DFlash2 |

Conditions: colocated serving without DP-Attention; not MI355X

Draft checkpoint is access-gated; block size comes from that checkpoint. The cookbook marks this combination unmeasured; no access or weight download was attempted.

**Evidence:**

- [Change the speculative algorithm](https://cookbook.sglang.io/autoregressive/GLM/GLM-5.3-Flash.md): DFlash2 swaps the in-checkpoint MTP head for the trained block-diffusion draft in incoai/GLM-5.3-Flash-DFlash2

## Open questions

- **No numeric benchmark table is published in the model card** — results ship only as a rendered image (`bench_53.png`), so no GLM-5.3-Flash vs GLM-5.2 deltas are recorded in this extraction. The card's prose claims are: outperforms GLM-5.2 across benchmarks and real-world workloads at one-tenth the price, and approaches Claude Opus 4.8 on coding and agentic benchmarks. If Z.AI publishes a text table (as it did for 5.2), re-extract.
- **The chat template handles audio but nothing else does.** `emit_audio()` renders audio control tokens, yet there is no audio encoder in the config, no audio token id, and no audio claim in the README. Whether this is forward-looking scaffolding or an undocumented capability is unresolved.
- Post-training is entirely undisclosed — no SFT, no RL algorithm, no reward design, no agentic-environment description, despite agentic capability being the headline claim.
- Optimizer and training recipe for the redesigned architecture are undisclosed. The model card defers to the February GLM-5 report, which predates this architecture and cannot cover it. Given how much changed (KDA, NoPE MLA, mHC, key-pooled DSA), the deferral leaves the entire optimization story unknown.
- Whether the FP8 primary checkpoint came from quantization-aware training or post-hoc conversion is not stated. Z.AI used INT4 QAT during SFT for GLM-5, so a QAT path would be in character, but `training.quantization.method` is recorded UNKNOWN rather than assumed.
- mHC's read/write operators may be static or data-dependent; the config exposes only `mhc`, `hc_mult`, `hc_sinkhorn_iters` and `hc_eps`, so `dynamic_parameterization` is UNKNOWN. DeepSeek-V4's own records would predict dynamic, but that is a cross-model prior, not evidence.
- The 30T-token corpus is described as multimodal but no text/image/video split is given, and it is not stated how it relates to the corpus behind GLM-5 / 5.2.
- HF `pipeline_tag` is `text-generation` while the model is natively multimodal with a processor config. Treated as vendor metadata lag; worth re-checking if downstream tooling routes on the tag.
- Cached blog.html at z.ai/blog/glm-5.3-flash is a client-side-rendered SPA shell (0 characters of extractable text), so blog content was unavailable at extraction time.

---

_Generated from `data/extracted/glm-5.3-flash.json` by `python -m llm_tech_matrix.extraction.render`. Edit the JSON, not this file._
