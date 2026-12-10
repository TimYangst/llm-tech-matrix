# Comparing the current model design points

> 中文版：[model-trends.zh.md](model-trends.zh.md)

Maintained interpretation, not generated output. Evidence snapshot: December 9,
2026 Pacific / December 10 UTC. The question is: **what actually changes the
memory and computation represented by a model's name?** The catalog contains 43
LLM/VL records; this comparison focuses on the eight records in the
[release refresh](../../tasks/projects/late-2026-model-refresh.md). Vendor
performance claims have not been reproduced here.

## Parameter counts need an accounting boundary

| Record                                                                    | Disclosed accounting                                                                  | Comparison consequence                                                                                                                    |
| ------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| [Qwen4-35B-A3B](../extracted/qwen4-35b-a3b.md)                            | 35B main model, 3B activated; separate 20B n-gram tables and 2B MTP                   | The name is not the size of the complete checkpoint. Lookup tables and a draft head have different per-token work from backbone matrices. |
| [Kimi K3.1 Pro](../extracted/kimi-k3.1-pro.md)                            | 2.8T total / 104B activated; latent routed-expert width 3584 versus hidden width 7168 | Total capacity, selected experts and dispatch width are separate quantities.                                                              |
| [Mistral Large 4](../extracted/mistral-large-4-1t-a52b.md)                | About 1T; 49B active, or 52B including embeddings/output layers                       | Two active counts can describe the same checkpoint under different boundaries.                                                            |
| [Nemotron Super VL](../extracted/nemotron-3.5-super-vl-120b-a12b-bf16.md) | 120B / 12B; 88 heterogeneous blocks                                                   | The block count decomposes into 40 Mamba-2, 40 MoE and 8 attention blocks.                                                                |
| [Nemotron Bolt E2B](../extracted/nemotron-3.5-bolt-e2b-bf16.md)           | 5B total / 2B effective, dense Gemma-derived decoder                                  | “Effective” is not a top-k MoE active-parameter count. Per-layer lookup tables contribute capacity.                                       |
| [Molmo3-8B](../extracted/molmo3-8b.md)                                    | 8B-class language backbone; exact combined total unknown                              | Vision, pointing and mask heads must not disappear into an assumed 8B pipeline total.                                                     |

Qwen's n-gram PLE and Gemma's per-layer token PLE also have different addressing
rules. The glossary distinguishes [n-gram tables](../../docs/glossary/ngram-embedding.md)
from [per-layer token inputs](../../docs/glossary/per-layer-embedding.md).

## Attention changes within a family and across families

[Kimi K3](../extracted/kimi-k3.md) to [K3.1 Pro](../extracted/kimi-k3.1-pro.md)
retains 69 KDA layers but changes the 24 global Gated MLA positions to Gated DSA.
[MiniMax M3](../extracted/minimax-m3.md) to
[M3.1 Flash](../extracted/minimax-m3.1-flash.md) changes the first three full-attention
layers to MSA, while retaining their dense FFNs. Attention type and FFN type are
independent axes.

[Qwen4](../extracted/qwen4-35b-a3b.md) combines 30 linear-attention layers with ten
QSA layers. [MiMo Flash MOPD](../extracted/mimo-v2.6-flash-mopd.md) instead uses
39 local SWA layers and nine global GQA layers. A content-blind sliding window is
not the same operation as a learned sparse selector. MiniMax's top-k uses
128-token blocks; DSA and QSA token budgets must not be compared with that raw
block count.

Mistral Large 4's final checkpoint uses DSA, shares indexers and retains selected
YOCO KV relations. Its report says the full-scale model removed SWA and CLA;
those discarded design experiments are not adoption claims. See
[cross-layer KV sharing](../../docs/glossary/cross-layer-kv-sharing.md) for the
distinction between KV reuse and sparse-indexer reuse.

**Interpretation:** one “attention family” label no longer describes the whole
memory path. Compare recurrent state, local KV, global/sparse KV and cross-layer
reuse separately. This is an architectural comparison, not a throughput ranking.

## Reasoning controls and speculative decoding are separate

Qwen4 exposes `xhigh/high/low/off`; Kimi K3.1 exposes `low/high/max`; MiniMax M3.1
exposes five effort labels. Mistral serializes three levels into a model-settings
block. Nemotron Super implements regular/medium/off with two Boolean controls,
and appends an efficient-effort instruction to the last user message. None of
these labels establishes an equal token budget or equivalent quality across vendors.

Checkpoint modules also differ: Qwen4's one-layer MTP head, MiniMax's five-layer
DSpark, Mistral's three-layer DSpark, and MiMo's five-layer DFlash are distinct
artifacts. A module layer count does not establish the number of additional MTP
training targets. MiMo's report separately documents the earlier MTP objective
and its replacement by DFlash for RL rollout acceleration.

**Interpretation:** comparisons should record effort, token budget and draft
configuration independently. The [reasoning-effort](../../docs/glossary/reasoning-effort.md)
and [speculative-decoding](../../docs/glossary/speculative-decoding.md) entries
provide the source-backed adoption tables.

## Weight availability and complete pipelines differ

MiniMax M3.1 Flash is now an extracted open-weight record. Announced GLM-5.4,
MiniMax M4 and Nemotron 4 remain release follow-ups; the
[audit](../../tasks/projects/late-2026-model-refresh.md#release-follow-ups)
preserves their different availability states. Amazon Ergo's official open-weight
claim needs an exact official checkpoint verification rather than being relabeled
as a future-weight promise.

[H3-Image](../extracted/media/minimax-h3-image.md) has an open six-step image DiT,
but its model index loads a separate H3 text encoder without a pinned revision.
Its optional local prompt expander and hosted Context-IR are different components.
[Bolt E2B](../extracted/nemotron-3.5-bolt-e2b-bf16.md) carries inherited audio/vision
configs while its declared release inputs are text only.

**Interpretation:** a released config, downloadable weights, supported modalities,
and a reproducible full pipeline are separate claims. The current records preserve
unknowns and source disagreements instead of making one stand in for another.
