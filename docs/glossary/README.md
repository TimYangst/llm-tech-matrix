# Glossary

> 中文版：[README.zh.md](./README.zh.md)

Short reference entries for the techniques that appear across extracted models. Each
entry explains what the technique is, where it came from, and which models in this
repo use it.

The goal is **not** to replace the original papers — entries are 1-2 paragraphs. The
goal is to make `data/extracted/<slug>.md` readable without the reader needing to know
every acronym, and to support synthesis ("which models use auxiliary-loss-free routing?")
by collecting cross-model adoption in one place.

## How to add an entry

1. Copy [`_template.md`](./_template.md) to `<slug>.md` (kebab-case).
2. Fill it in. Keep it short — link to the canonical paper rather than re-explaining.
   Formulas are written as LaTeX, following
   [Math notation](../conventions.md#math-notation).
3. Add a row to the relevant section below.
4. When extracting a new model that uses the technique, add a row to the entry's
   "Used by" table.

The "Used by" tables remain hand-maintained. Existing synthesis maps typed
assertions through [`registry.json`](./registry.json), not arbitrary prose mentions.
[`coverage.md`](../../data/reports/coverage.md) compares those edges with adoption
rows; prose-only techniques remain explicitly listed in the registry.

The **"Implemented by (engines)"** sections are different: they are generated from engine
snapshots' `technique_support[]` rows by `uv run python -m llm_tech_matrix.synthesis.index`,
between `<!-- BEGIN GENERATED ... -->` / `<!-- END GENERATED ... -->` markers. Do not edit
inside the markers; CI fails when they are stale.

## Index

### Attention

- [Lightning Attention](./lightning-attention.md)

- [MiniMax Sparse Attention (MSA)](./msa.md)

- [Multi-head Latent Attention (MLA)](./mla.md)

- [Grouped Query Attention (GQA)](./gqa.md)

- [QK-Norm](./qk-norm.md)

- [Gated DeltaNet](./gated-deltanet.md)

- [DeepSeek Sparse Attention (DSA)](./dsa.md)

- [Compressed Sparse Attention + Heavily Compressed Attention (CSA + HCA)](./csa-hca.md)

- [Kimi Delta Attention (KDA)](./kda.md)

- [Qwen Sparse Attention (QSA)](./qsa.md)

- [IndexShare / IndexCache (cross-layer index reuse)](./indexshare.md)

- [Compressed Sparse Attention 2 (CSA2) — cross-layer KV + index reuse](./csa2.md)

- [Causal Encoder-Decoder (CED) + SWA Bounded Replay](./causal-encoder-decoder.md)

- [GDP linear attention](./gdp.md)

- [Multi-Query Attention (MQA)](./mqa.md)

### FFN / MoE

- [DeepSeekMoE (fine-grained + shared experts)](./deepseekmoe.md)
- [Auxiliary-loss-free routing](./aux-loss-free-routing.md)
- [Global-batch load balancing](./global-batch-load-balancing.md)
- [Stable LatentMoE (LatentMoE + SiTU-GLU + Quantile Balancing)](./latentmoe.md)
- [N-gram Embedding (off-accelerator capacity scaling)](./ngram-embedding.md)

### Training objectives

- [Multi-Token Prediction (MTP)](./mtp.md)
- [Fill-in-Middle (FIM)](./fim.md)

### Alignment / RL

- [Group Relative Policy Optimization (GRPO)](./grpo.md)
- [Hybrid Thinking (chat-template thinking-mode fusion)](./hybrid-thinking.md)
- [On-Policy Distillation (multi-teacher OPD)](./on-policy-distillation.md)
- [Agent Swarm — Parallel-Agent RL (PARL)](./agent-swarm.md)
- [Reasoning-effort control](./reasoning-effort.md)

### Position embedding / long context

- [YaRN RoPE scaling](./yarn-rope.md)
- [Dual Chunk Attention (DCA)](./dual-chunk-attention.md)
- [Multimodal RoPE (mRoPE)](./mrope.md)

### Quantization / mixed precision

- [FP8 mixed precision (DeepSeek-V3 variant)](./fp8-mixed-precision.md)
- [FP4 Quantization-Aware Training (MXFP4)](./fp4-qat.md)
- [Native INT4 Quantization-Aware Training](./int4-qat.md)

### Vision encoders

- [MoonViT — native-resolution + 3D temporal vision encoder](./moonvit.md)

### Distributed training

- [DualPipe pipeline scheduling](./dualpipe.md)
- [Speculative decoding modules (MTP-1 → EAGLE-3 / DSpark)](./speculative-decoding.md)

### Optimizers

- [Muon (per-matrix Newton-Schulz orthogonalization)](./muon.md)

### Residual connections

- [Manifold-Constrained Hyper-Connections (mHC)](./mhc.md)
- [Attention Residuals (AttnRes)](./attnres.md)
- [Gated Residual (GR)](./gated-residual.md)

### Backbone topology

- [Loop Transformer](./loop-transformer.md)
- [Mamba2 state-space blocks](./mamba2.md)
- [Wide residual streams](./wide-residual.md)
