# NVIDIA Nemotron 3.5 Bolt E2B (BF16)

Slug: `nemotron-3.5-bolt-e2b-bf16`
Family: `Nemotron`
Status: `extracted`
Source snapshot: `2026-12-10 UTC` (December 9 Pacific).

Canonical data: [nemotron-3.5-bolt-e2b-bf16.json](../../data/extracted/nemotron-3.5-bolt-e2b-bf16.json).
Views: [English](../../data/extracted/nemotron-3.5-bolt-e2b-bf16.md) / [中文](../../data/extracted/nemotron-3.5-bolt-e2b-bf16.zh.md).

## Scope

Dense Gemma-derived E2B: per-layer token lookups, KV sharing and wider FFNs on reuse layers. Declared text-only release; 5B total / 2B effective is not MoE.

BF16 Gemma-4-E2B-it derivative released December 4 under OpenMDW-1.1 (base Gemma 4 terms also described in the card). The 2GB GGUF sibling is separate. Vendor declares text input/output and explicitly disables image/video/audio in its serving recipe even though inherited multimodal configs remain in config.json.

## Evidence map

[Manifest](../../data/sources/nemotron-3.5-bolt-e2b-bf16/manifest.json) contains exact URLs, fetched-byte SHA256, and dates. Repository source files use pinned revisions. Mutable API inventories establish the current presence of weight shards, not a historical release date.

| Source asset                                                                                                                                                                   | Supports                                                                           |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------- |
| [checkpoint-config-json](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16/resolve/a72c56a64fbff24246ca8ffb44e7e445c1d08631/config.json)                         | Architecture and explicit numeric settings                                         |
| [checkpoint-README-md](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16/resolve/a72c56a64fbff24246ca8ffb44e7e445c1d08631/README.md)                             | Disclosed model identity, parameter accounting, modes and release scope            |
| [checkpoint-chat_template-jinja](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16/resolve/a72c56a64fbff24246ca8ffb44e7e445c1d08631/chat_template.jinja)         | Exact inference formatting and accepted controls                                   |
| [checkpoint-inventory](https://huggingface.co/api/models/nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16)                                                                             | Current public checkpoint and weight-file inventory; not a first-release timestamp |
| [gemma4-implementation](https://raw.githubusercontent.com/huggingface/transformers/4e572ec9c9b543a15b5cacdb775037f6d43ea845/src/transformers/models/gemma4/modeling_gemma4.py) | Implementation, lifecycle or source-specific supporting evidence                   |

## Extraction limits

`15` scalar values use the explicit unknown marker. Empty optional structures do not assert absence. Training details are not inherited from a sibling merely because its geometry matches.

## Open questions

- Card total/effective count is 5B/2B; this is a dense Gemma-derived decoder, not a MoE active-parameter pair.
- The release serving cap is 64K, while inherited config permits 128K positions. No independent long-context run was performed.
- Carried vision/audio configs do not establish supported multimodal inputs for the text-only release.
- Post-training token count, optimizer, learning-rate schedule, and exact parameter accounting are undisclosed.

## Verification

Schema, source hashes and deterministic views are checked in the [refresh record](../projects/late-2026-model-refresh.md). No weights were downloaded and no inference/quality/latency benchmark was run.
