# MiniMax-M3.1-Flash

Slug: `minimax-m3.1-flash`
Family: `MiniMax`
Status: `extracted`
Source snapshot: `2026-12-10 UTC` (December 9 Pacific).

Canonical data: [minimax-m3.1-flash.json](../../data/extracted/minimax-m3.1-flash.json).
Views: [English](../../data/extracted/minimax-m3.1-flash.md) / [中文](../../data/extracted/minimax-m3.1-flash.zh.md).

## Scope

The official repository now contains downloadable weights: all-layer MSA, mixed NVFP4/MXFP8 QAT and a five-layer DSpark draft.

Official October 19 model launch; weights were promised later in that announcement and are now present in the pinned official repository. Date records model launch, not a verified first-public-weight date. Custom MiniMax community license. The checkpoint packages mixed-precision main weights and a separate dspark/ draft; hosted aliases are not additional records.

## Evidence map

[Manifest](../../data/sources/minimax-m3.1-flash/manifest.json) contains exact URLs, fetched-byte SHA256, and dates. Repository source files use pinned revisions. Mutable API inventories establish the current presence of weight shards, not a historical release date.

| Source asset                                                                                                                                                                     | Supports                                                                           |
| -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------- |
| [blog](https://www.minimax.io/blog/minimax-m31f)                                                                                                                                 | Implementation, lifecycle or source-specific supporting evidence                   |
| [checkpoint-config-json](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/resolve/ce7f4df87d2e05262f5775f373dac4772f134041/config.json)                                       | Architecture and explicit numeric settings                                         |
| [checkpoint-README-md](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/resolve/ce7f4df87d2e05262f5775f373dac4772f134041/README.md)                                           | Disclosed model identity, parameter accounting, modes and release scope            |
| [checkpoint-LICENSE](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/resolve/ce7f4df87d2e05262f5775f373dac4772f134041/LICENSE)                                               | License terms and publication evidence                                             |
| [checkpoint-chat_template-jinja](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/resolve/ce7f4df87d2e05262f5775f373dac4772f134041/chat_template.jinja)                       | Exact inference formatting and accepted controls                                   |
| [checkpoint-configuration_minimax_m3_vl-py](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/resolve/ce7f4df87d2e05262f5775f373dac4772f134041/configuration_minimax_m3_vl.py) | Implementation, lifecycle or source-specific supporting evidence                   |
| [checkpoint-dspark-config-json](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/resolve/ce7f4df87d2e05262f5775f373dac4772f134041/dspark/config.json)                         | Implementation, lifecycle or source-specific supporting evidence                   |
| [checkpoint-inventory](https://huggingface.co/api/models/MiniMaxAI/MiniMax-M3.1-Flash)                                                                                           | Current public checkpoint and weight-file inventory; not a first-release timestamp |

## Extraction limits

`18` scalar values use the explicit unknown marker. Empty optional structures do not assert absence. Training details are not inherited from a sibling merely because its geometry matches.

## Open questions

- The first public weight-availability date is not established by the collected evidence; October refers to the launch announcement.
- Optimizer, training-token budget, data proportions, RL method and effort-training recipe remain undisclosed for this checkpoint.
- MSA specifies 16 blocks of 128 tokens and sparse_local_block=1. Whether the local block is included in the top-k budget requires a pinned implementation; no extra seventeenth block is asserted.

## Verification

Schema, source hashes and deterministic views are checked in the [refresh record](../projects/late-2026-model-refresh.md). No weights were downloaded and no inference/quality/latency benchmark was run.
