# Kimi Delta Attention (KDA)

> 中文版：[kda.zh.md](./kda.zh.md)

**Slug:** `kda`
**Category:** attention
**One-line:** A linear-attention layer that extends the delta-rule recurrence with a *channel-wise* forget gate, giving $`O(L)`$ long-sequence mixing that carries positional information implicitly — so a model built on it can drop RoPE entirely.
**First introduced in:** [Kimi Linear (Moonshot AI, 2025)](https://arxiv.org/abs/2510.26692); extended and scaled to a flagship in the [Kimi K3 technical report §2.1.1 (Moonshot AI, 2026)](https://arxiv.org/abs/2607.24653).

## Description

Linear attention replaces softmax attention's $`O(L^2)`$ score matrix with a recurrent state
$`S_t \in \mathbb{R}^{d_k \times d_v}`$ updated once per token, making cost linear in sequence length. The
*delta rule* variant writes into that state associatively — $`S_t = (I - \beta_t k_t k_t^\top) S_{t-1} + \beta_t k_t v_t^\top`$
— which lets a new key overwrite what an old, similar key wrote. KDA adds a **channel-wise
retention factor** $`\alpha_t \in (0,1)^{d_k}`$, so each key channel forgets at its own learned rate
rather than the whole state decaying uniformly:

```math
S_t = (I - \beta_t k_t k_t^\top) \, \mathrm{Diag}(\alpha_t) \, S_{t-1} + \beta_t k_t v_t^\top
```

Q/K/V come from a ShortConv followed by Swish, with L2Norm on Q and K; $`\beta_t = \mathrm{Sigmoid}(W_\beta x_t)`$
controls write strength; the decay logit comes from a low-rank projection plus a per-head bias.
The layer is computed chunkwise — recurrent across chunks, parallel within a chunk.

**Kimi K3's two changes** (§2.1.1) are both about making the chunkwise form fast and
numerically safe at 1M-token scale:

1. **Lower-bounded decay.** Kimi Linear mapped decay logits through an unbounded
   negative-Softplus, so the reciprocal cumulative decay $`1/\Gamma`$ used to rescale keys within a
   chunk could overflow. K3 uses $`g = g_{\min} \, \mathrm{Sigmoid}(e^{A} z)`$ with a learnable per-head log-scale $`A`$
   and fixed $`g_{\min} = -5`$. Every retention factor is then $`> e^{-5}`$, cumulative log-decay over a
   16-token tile stays in $`(-80, 0)`$, and the rescaling factor stays inside BF16 range. The
   payoff is not just stability: with a bounded range, *both* diagonal and off-diagonal chunk
   tiles can use dense Tensor Core matmuls, eliminating Kimi Linear's explicit position-pair
   diagonal path — which was the main intra-chunk bottleneck.
2. **Full-rank output gate.** The output gate moves from a low-rank parameterization to an
   input-dependent full-rank projection: $`y_t = W_o[\mathrm{Sigmoid}(W_g x_t) \odot \mathrm{RMSNorm}(\tilde{o}_t)]`$.

The architectural consequence worth noting for cross-model comparison: because KDA's decay
recurrence is inherently position-sensitive, a stack that interleaves KDA with global layers
can run **NoPE** — no RoPE, no YaRN, no interpolation — and still extrapolate to 1M tokens.
Kimi K3 does exactly this, which is why its `rope.type` is `"none"`.

## Reference materials

- Kimi Linear paper: <https://arxiv.org/abs/2510.26692>
- Kimi K3 technical report §2.1.1: <https://arxiv.org/abs/2607.24653>
- Reference implementation: `flash-linear-attention` (FLA) — the KDA kernels and KDA context parallelism were upstreamed in FLA PR #691

## Used by

| Model         | Variation / details                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| ------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Kimi K3       | 69 of 93 layers are KDA, interleaved 3:1 with Gated MLA (`config.linear_attn_config.kda_layers` / `full_attn_layers`). 96 heads, head_dim 128, `short_conv_kernel_size=4`, `gate_lower_bound=-5.0`, `use_full_rank_gate=true`. Both K3 deltas vs Kimi Linear live here: lower-bounded scaled-sigmoid decay (kills the position-pair diagonal path) and the full-rank output gate. Enables NoPE across the whole model. Serving needed dedicated work — fused kernels, KDA Context Parallelism for 1M-token training, and KDA-aware prefix-cache management (K3 paper §5.1.1 / §5.1.2 / §5.4.1). |
| GLM-5.3-Flash | **First KDA deployment outside Moonshot.** `linear_attn_config` = 64 heads, head_dim 128, short causal conv 4, `gate_lower_bound=-5.0` (a floor on the decay gate, bounding how fast the recurrent state can forget). The layer list in the config is literally named `kda_layers`: 34 of 45 layers, interleaved 3:1 with DSA-MLA layers. Z.AI pairs it with **NoPE** MLA, the same combination Kimi K3 uses — the linear layers carry position, so the softmax layers don't need rotary.                                                                                                       |
| kimi-k3.1-pro | 69 KDA layers, interleaved with 24 Gated DSA layers; 96 heads, head_dim=128. [Record](../../data/extracted/kimi-k3.1-pro.md)                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |

<!-- BEGIN GENERATED: implemented-by-engines (synthesis.index) -->

## Implemented by (engines)

Generated from `technique_support[]` in the engine snapshots under [`data/extracted/engines/`](../../data/extracted/engines/) — do not edit. "Used by" above records models adopting the technique; this table records engines implementing it.

| Engine snapshot                                                    | Roles     | Implementation                                                                                                                                      | Flags                                                                          | Evidence                                                                                                                                                                                                                      |
| ------------------------------------------------------------------ | --------- | --------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [`sglang-v0.5.19`](../../data/extracted/engines/sglang-v0.5.19.md) | inference | Linear-attention kernel backends include flashkda, nvidia_kda and ptx_kda; v0.5.19 adds a fused-accept state advance for FlashInfer KDA MTP verify. | `--linear-attn-kernel-backend (choices include flashkda, nvidia_kda, ptx_kda)` | [server_args.py#L341](https://github.com/sgl-project/sglang/blob/0bcd822377da7b5718e674eaf9c870d349424dd1/python/sglang/srt/server_args.py#L341), [release notes](https://github.com/sgl-project/sglang/releases/tag/v0.5.19) |
| [`vllm-v0.29.0`](../../data/extracted/engines/vllm-v0.29.0.md)     | inference | Fused KDA decode kernel on AMD MI325X (ROCm), per the release notes.                                                                                | —                                                                              | [release notes](https://github.com/vllm-project/vllm/releases/tag/v0.29.0)                                                                                                                                                    |

<!-- END GENERATED: implemented-by-engines -->

## Related techniques

- [Gated DeltaNet](./gated-deltanet.md) — the closest sibling. Qwen3.5/3.6 interleave Gated DeltaNet with Gated Attention at the *same* 3:1 ratio; the mechanisms differ mainly in gating parameterization and in whether the hybrid partner keeps RoPE (Qwen does, K3 does not).
- [MLA (Multi-head Latent Attention)](./mla.md) — KDA's hybrid partner in Kimi K3, where MLA supplies the periodic global-attention layers.
- [Attention Residuals (AttnRes)](./attnres.md) — the depth-axis counterpart in the same model.
