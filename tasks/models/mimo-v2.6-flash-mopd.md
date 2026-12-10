# MiMo-V2.6-Flash-MOPD

Slug: `mimo-v2.6-flash-mopd`
Family: `MiMo`
Status: `extracted`
Source snapshot: `2026-12-10 UTC` (December 9 Pacific).

Canonical data: [mimo-v2.6-flash-mopd.json](../../data/extracted/mimo-v2.6-flash-mopd.json).
Views: [English](../../data/extracted/mimo-v2.6-flash-mopd.md) / [中文](../../data/extracted/mimo-v2.6-flash-mopd.zh.md).

## Scope

MIT omni-modal Flash MOPD checkpoint: 48T pretraining, SWA/global GQA, MXFP4 QAT, Muown, MOPD2 and a separate DFlash draft.

MIT-licensed MOPD successor to MiMo-V2.6-Flash-RL. Pro/Flash and RL/MOPD are separate checkpoints, not runtime effort modes. The selected record is the Flash MOPD release; Pro dimensions and token budget must not be substituted. Dated official September 27 repetition-analysis blog announces the MOPD checkpoints; HF repository creation is not used as a launch-date proxy.

## Evidence map

[Manifest](../../data/sources/mimo-v2.6-flash-mopd/manifest.json) contains exact URLs, fetched-byte SHA256, and dates. Repository source files use pinned revisions. Mutable API inventories establish the current presence of weight shards, not a historical release date.

| Source asset                                                                                                                                                            | Supports                                                                           |
| ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------- |
| [checkpoint-config-json](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD/resolve/a4e75e0c97f418be3bca40d6371c3a09638c0b94/config.json)                           | Architecture and explicit numeric settings                                         |
| [checkpoint-README-md](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD/resolve/a4e75e0c97f418be3bca40d6371c3a09638c0b94/README.md)                               | Disclosed model identity, parameter accounting, modes and release scope            |
| [checkpoint-chat_template-jinja](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD/resolve/a4e75e0c97f418be3bca40d6371c3a09638c0b94/chat_template.jinja)           | Exact inference formatting and accepted controls                                   |
| [checkpoint-configuration_mimo_v2-py](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD/resolve/a4e75e0c97f418be3bca40d6371c3a09638c0b94/configuration_mimo_v2.py) | Implementation, lifecycle or source-specific supporting evidence                   |
| [checkpoint-modeling_mimo_v2-py](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD/resolve/a4e75e0c97f418be3bca40d6371c3a09638c0b94/modeling_mimo_v2.py)           | Implementation, lifecycle or source-specific supporting evidence                   |
| [checkpoint-dflash-config-json](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-MOPD/resolve/a4e75e0c97f418be3bca40d6371c3a09638c0b94/dflash/config.json)             | Implementation, lifecycle or source-specific supporting evidence                   |
| [checkpoint-inventory](https://huggingface.co/api/models/XiaomiMiMo/MiMo-V2.6-Flash-MOPD)                                                                               | Current public checkpoint and weight-file inventory; not a first-release timestamp |
| [report](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL/resolve/9ab15d2b55a7c40b0886b26ca22ef3b52f1d9f92/MiMo_V2_6_technical_report.pdf)                          | Training/architecture sections; component versus model scope retained              |
| [repetition-blog](https://mimo.xiaomi.com/blog/mimo-v2-6-tool-call-repetition)                                                                                          | Implementation, lifecycle or source-specific supporting evidence                   |

## Extraction limits

`10` scalar values use the explicit unknown marker. Empty optional structures do not assert absence. Training details are not inherited from a sibling merely because its geometry matches.

## Open questions

- The full pretraining LR schedule and quantized-module exclusion scope remain undisclosed in this extraction.
- The historical MTP-3 rollout setting, pretraining MTP objective and shipped five-layer DFlash module describe different stages; objective prediction depth/loss are not inferred from a draft configuration.
- Card reports 309B total; exact combined tensor accounting is not reconciled here.

## Verification

Schema, source hashes and deterministic views are checked in the [refresh record](../projects/late-2026-model-refresh.md). No weights were downloaded and no inference/quality/latency benchmark was run.
