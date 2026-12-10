# QK-Norm

> 中文版：[qk-norm.zh.md](./qk-norm.zh.md)

**Slug:** `qk-norm`
**Category:** attention
**One-line:** Apply normalization (typically RMSNorm or LayerNorm) to the query and key projections inside attention before the dot product, to stabilize training by preventing attention-logit scale blow-ups.
**First introduced in:** [Scaling Vision Transformers to 22 Billion Parameters (Dehghani et al., 2023)](https://arxiv.org/abs/2302.05442)

## Description

In standard attention, raw query and key projections can grow to large magnitudes
during training, producing attention logits whose softmax saturates and gradients
collapse. QK-Norm inserts a normalization op on Q and K (per-head, before computing
$`Q \cdot K^\top / \sqrt{d}`$), so the logit magnitude is bounded by construction. The fix is cheap
(one extra norm per attention) and removes a class of training instabilities that
otherwise force tricks like attention scaling, embedding clipping, or Q/KV biases.

Originally proposed for ViT-22B, QK-Norm has been gradually adopted by LLM
trainers as a no-regret stabilizer when scaling. Qwen3 explicitly cites it as
the replacement for the QKV-bias used in Qwen2.

## Reference materials

- Original paper: <https://arxiv.org/abs/2302.05442>

## Used by

| Model              | Variation / details                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| ------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Qwen3-32B          | RMSNorm-style QK-Norm inside each attention block. Replaces the QKV-bias used in Qwen2 (config `attention_bias=false`). Cited by Qwen3 paper as a stability requirement for the deeper / larger Qwen3 architectures.                                                                                                                                                                                                                                                                                                                                                                                                                |
| Qwen3-235B-A22B    | Same architectural choice as the rest of Qwen3 (dense and MoE share the QK-Norm + no-QKV-bias decision).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| DeepSeek-V4-Pro    | Per-head RMSNorm on each query head and on the single shared KV head before core attention (paper §2.3.3). Explicitly noted as the replacement for the QK-Clip technique.                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| DeepSeek-V4-Flash  | Identical per-head Q/KV RMSNorm recipe as V4-Pro.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| GLM-4.7            | RMSNorm-style QK-Norm in every attention block (`config.use_qk_norm=true`). GLM-4.5 ARC paper §2.1: "We also incorporate QK-Norm to stabilize the range of attention logits." Among the four models compared in paper Table 1 (GLM-4.5, GLM-4.5-Air, DeepSeek-V3, Kimi K2), only GLM-4.5 has QK-Norm=Yes — the other three rely on different stability tricks (DSV3: none disclosed; K2: MuonClip QK-Clip). Note: GLM-4.7 uses both QK-Norm *and* `attention_bias=true`, distinguishing it from Qwen3 (QK-Norm only, no QKV bias). GLM-5 then drops QK-Norm because Muon Split already keeps logits stable (see [Muon](./muon.md)). |
| minimax-m3.1-flash | Per-head QK normalization; attention_output_gate=false. All 60 sparse_attention_freq entries are enabled. [Record](../../data/extracted/minimax-m3.1-flash.md)                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| molmo3-8b          | Qwen3-style QK norm. Same-image/frame vision tokens attend bidirectionally; the decoder is otherwise causal. This is not a switchable reasoning-effort model. [Record](../../data/extracted/molmo3-8b.md)                                                                                                                                                                                                                                                                                                                                                                                                                           |

## Related techniques

- [GQA](./gqa.md) — orthogonal: GQA shapes the KV cache, QK-Norm fixes logit magnitudes
