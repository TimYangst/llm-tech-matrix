# NVIDIA Nemotron 3.5 Super VL 120B-A12B (BF16)

Slug: `nemotron-3.5-super-vl-120b-a12b-bf16`
Family: `Nemotron`
Status: `extracted`
Source snapshot: `2026-12-10 UTC` (December 9 Pacific).

Canonical data: [nemotron-3.5-super-vl-120b-a12b-bf16.json](../../data/extracted/nemotron-3.5-super-vl-120b-a12b-bf16.json).
Views: [English](../../data/extracted/nemotron-3.5-super-vl-120b-a12b-bf16.md) / [中文](../../data/extracted/nemotron-3.5-super-vl-120b-a12b-bf16.zh.md).

## Scope

BF16 VL reference: 40 Mamba-2, 40 latent-MoE and 8 GQA blocks; MTP, three trained reasoning modes and multi-teacher OPD.

BF16 full-precision post-trained vision-language reference, released October 15 under OpenMDW-1.1. Base and NVFP4 siblings are separate artifacts. Super combines Mamba-2, attention and MoE; Gemma-derived Bolt is a different architecture, despite sharing the Nemotron 3.5 brand.

## Evidence map

[Manifest](../../data/sources/nemotron-3.5-super-vl-120b-a12b-bf16/manifest.json) contains exact URLs, fetched-byte SHA256, and dates. Repository source files use pinned revisions. Mutable API inventories establish the current presence of weight shards, not a historical release date.

| Source asset                                                                                                                                                                                               | Supports                                                                           |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------- |
| [checkpoint-config-json](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16/resolve/fb0ee0bc6b3f70342afd8d84cb80dbadbaa8a1fe/config.json)                                           | Architecture and explicit numeric settings                                         |
| [checkpoint-README-md](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16/resolve/fb0ee0bc6b3f70342afd8d84cb80dbadbaa8a1fe/README.md)                                               | Disclosed model identity, parameter accounting, modes and release scope            |
| [checkpoint-chat_template-jinja](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16/resolve/fb0ee0bc6b3f70342afd8d84cb80dbadbaa8a1fe/chat_template.jinja)                           | Exact inference formatting and accepted controls                                   |
| [checkpoint-configuration_nemotron_h_omni-py](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16/resolve/fb0ee0bc6b3f70342afd8d84cb80dbadbaa8a1fe/configuration_nemotron_h_omni.py) | Implementation, lifecycle or source-specific supporting evidence                   |
| [checkpoint-modeling_nemotron_h_omni-py](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16/resolve/fb0ee0bc6b3f70342afd8d84cb80dbadbaa8a1fe/modeling_nemotron_h_omni.py)           | Implementation, lifecycle or source-specific supporting evidence                   |
| [checkpoint-inventory](https://huggingface.co/api/models/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16)                                                                                               | Current public checkpoint and weight-file inventory; not a first-release timestamp |
| [report](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3.5-Super-and-Lightning-Technical-Report.pdf)                                                                                     | Training/architecture sections; component versus model scope retained              |

## Extraction limits

`21` scalar values use the explicit unknown marker. Empty optional structures do not assert absence. Training details are not inherited from a sibling merely because its geometry matches.

## Open questions

- Card reports 67B SWE mid-training tokens, report states 65.4B; both source statements are retained.
- The collected sources do not establish the aggregate pretraining token budget or a single optimizer/LR schedule covering all stages.
- The 88-block count is not comparable to a standard transformer layer count without its 40/40/8 decomposition.
- No FP4-QAT adoption is attributed to this BF16 record based only on its separate NVFP4 sibling.

## Verification

Schema, source hashes and deterministic views are checked in the [refresh record](../projects/late-2026-model-refresh.md). No weights were downloaded and no inference/quality/latency benchmark was run.
