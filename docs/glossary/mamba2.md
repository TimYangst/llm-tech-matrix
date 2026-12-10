# Mamba-2 state-space layers

> 中文版：[mamba2.zh.md](./mamba2.zh.md)

**Slug:** `mamba2`
**Category:** attention
**One-line:** Use a selective recurrent state alongside attention to retain sequence information with bounded recurrent storage.

## Description

Mamba-2 is the state-space-duality architecture described by Dao and Gu. A model can interleave these recurrent blocks with conventional attention and MoE blocks; the presence of a transformer component does not make every block a transformer layer.

Nemotron 3.5 Super VL exposes 88 heterogeneous blocks: 40 Mamba-2, 40 MoE and 8 attention. Its Mamba state dimensions and head count belong to the recurrent path and must not be substituted for the GQA geometry.

## Reference materials

- [Original paper](https://arxiv.org/abs/2405.21060)
- [NVIDIA model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16)

## Used by

| Model                                | Variation / details                                                                                                                                      |
| ------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| nemotron-3.5-super-vl-120b-a12b-bf16 | 40 Mamba-2 / 40 MoE / 8 attention blocks; state_size=128, heads=128, head_dim=64. [Record](../../data/extracted/nemotron-3.5-super-vl-120b-a12b-bf16.md) |

## Related techniques

- [GQA](./gqa.md)
- [N-gram embedding](./ngram-embedding.md)
