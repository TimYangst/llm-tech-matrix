# Mistral Large 4 (1T-A52B)

Slug: `mistral-large-4-1t-a52b`
Family: `Mistral`
Status: `extracted`
Source snapshot: `2026-12-10 UTC` (December 9 Pacific).

Canonical data: [mistral-large-4-1t-a52b.json](../../data/extracted/mistral-large-4-1t-a52b.json).
Views: [English](../../data/extracted/mistral-large-4-1t-a52b.md) / [中文](../../data/extracted/mistral-large-4-1t-a52b.zh.md).

## Scope

FP8 open release: 72 indexed-attention layers, DSA/indexer reuse, retained YOCO and embedded three-layer DSpark. 49B/52B active counts use different accounting.

Released October 29 under the Mistral Ecosystem Open-Weight License; the October 6 API preview is distinct. This record describes the FP8 reference checkpoint. NVFP4 is a separate calibrated deployment sibling, not QAT evidence. The 49B/52B distinction is explicitly explained in the card.

## Evidence map

[Manifest](../../data/sources/mistral-large-4-1t-a52b/manifest.json) contains exact URLs, fetched-byte SHA256, and dates. Repository source files use pinned revisions. Mutable API inventories establish the current presence of weight shards, not a historical release date.

| Source asset                                                                                                                                                                    | Supports                                                                           |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------- |
| [checkpoint-config-json](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/resolve/6c0166e17ab8a3d504ff1553804abec9fb0993dc/config.json)                                 | Architecture and explicit numeric settings                                         |
| [checkpoint-README-md](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/resolve/6c0166e17ab8a3d504ff1553804abec9fb0993dc/README.md)                                     | Disclosed model identity, parameter accounting, modes and release scope            |
| [checkpoint-LICENSE](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/resolve/6c0166e17ab8a3d504ff1553804abec9fb0993dc/LICENSE)                                         | License terms and publication evidence                                             |
| [checkpoint-chat_template-jinja](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/resolve/6c0166e17ab8a3d504ff1553804abec9fb0993dc/chat_template.jinja)                 | Exact inference formatting and accepted controls                                   |
| [checkpoint-params-json](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/resolve/6c0166e17ab8a3d504ff1553804abec9fb0993dc/params.json)                                 | Implementation, lifecycle or source-specific supporting evidence                   |
| [checkpoint-assets-technical_report-pdf](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/resolve/6c0166e17ab8a3d504ff1553804abec9fb0993dc/assets/technical_report.pdf) | Training/architecture sections; component versus model scope retained              |
| [checkpoint-inventory](https://huggingface.co/api/models/mistralai/Mistral-Large-4-1T-A52B)                                                                                     | Current public checkpoint and weight-file inventory; not a first-release timestamp |
| [lifecycle](https://legal.mistral.ai/ai-governance/models/mistral-large-4/)                                                                                                     | Implementation, lifecycle or source-specific supporting evidence                   |
| [product-card](https://docs.mistral.ai/models/mistral-large)                                                                                                                    | Implementation, lifecycle or source-specific supporting evidence                   |

## Extraction limits

`19` scalar values use the explicit unknown marker. Empty optional structures do not assert absence. Training details are not inherited from a sibling merely because its geometry matches.

## Open questions

- Total LM training tokens and exact full LR schedule are not disclosed; the vision encoder's 8T-token horizon must not be substituted for them.
- Product-level 1.05T and card-level approximately 1T accounting are preserved as source disagreement rather than resolved by arithmetic.
- Config uses an MLA-style compressed KV path with kv_lora_rank=512 but no q_lora_rank; the missing Q rank remains unknown.

## Verification

Schema, source hashes and deterministic views are checked in the [refresh record](../projects/late-2026-model-refresh.md). No weights were downloaded and no inference/quality/latency benchmark was run.
