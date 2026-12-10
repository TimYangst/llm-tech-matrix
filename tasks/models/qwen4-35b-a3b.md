# Qwen4-35B-A3B

Slug: `qwen4-35b-a3b`
Family: `Qwen`
Status: `extracted`
Source snapshot: `2026-12-10 UTC` (December 9 Pacific).

Canonical data: [qwen4-35b-a3b.json](../../data/extracted/qwen4-35b-a3b.json).
Views: [English](../../data/extracted/qwen4-35b-a3b.md) / [中文](../../data/extracted/qwen4-35b-a3b.zh.md).

## Scope

Production Qwen4: 30 Gated DeltaNet + 10 QSA layers, native 1M context, 20B n-gram tables and a separately counted 2B MTP head.

Apache-2.0 post-trained BF16 checkpoint; FP8 is a precision sibling, not another architecture. The pinned December revision includes the December 7 MTP update; the card says the main model weights were unchanged. Qwen4-Max is a separate hosted model. Counts for n-gram tables and MTP are retained separately rather than treating the 35B name as the complete checkpoint size.

## Evidence map

[Manifest](../../data/sources/qwen4-35b-a3b/manifest.json) contains exact URLs, fetched-byte SHA256, and dates. Repository source files use pinned revisions. Mutable API inventories establish the current presence of weight shards, not a historical release date.

| Source asset                                                                                                                                                                       | Supports                                                                           |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------- |
| [checkpoint-config-json](https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json)                                                   | Architecture and explicit numeric settings                                         |
| [checkpoint-README-md](https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/c93e56b88723044caa5fb44d752795e41f7a0cc8/README.md)                                                       | Disclosed model identity, parameter accounting, modes and release scope            |
| [checkpoint-LICENSE](https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/c93e56b88723044caa5fb44d752795e41f7a0cc8/LICENSE)                                                           | License terms and publication evidence                                             |
| [checkpoint-tokenizer-compat-chat_template-jinja](https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/c93e56b88723044caa5fb44d752795e41f7a0cc8/tokenizer-compat/chat_template.jinja) | Exact inference formatting and accepted controls                                   |
| [checkpoint-encoding_qwen4-py](https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/c93e56b88723044caa5fb44d752795e41f7a0cc8/encoding_qwen4.py)                                       | Exact inference formatting and accepted controls                                   |
| [checkpoint-tokenizer_config-json](https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/c93e56b88723044caa5fb44d752795e41f7a0cc8/tokenizer_config.json)                               | Implementation, lifecycle or source-specific supporting evidence                   |
| [checkpoint-inventory](https://huggingface.co/api/models/Qwen/Qwen4-35B-A3B)                                                                                                       | Current public checkpoint and weight-file inventory; not a first-release timestamp |

## Extraction limits

`19` scalar values use the explicit unknown marker. Empty optional structures do not assert absence. Training details are not inherited from a sibling merely because its geometry matches.

## Open questions

- The checkpoint card does not disclose optimizer, learning-rate schedule, corpus token budget, data proportions, or detailed post-training stages. Do not inherit the Flash-Next preview recipe.
- MTP prediction depth/loss and n-gram optimizer/storage placement remain undisclosed.
- The card rounds main/active/n-gram/MTP counts; preserve its accounting rather than substituting a derived precise total.

## Verification

Schema, source hashes and deterministic views are checked in the [refresh record](../projects/late-2026-model-refresh.md). No weights were downloaded and no inference/quality/latency benchmark was run.
