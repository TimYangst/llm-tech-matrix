# Molmo3-8B

Slug: `molmo3-8b`
Family: `Molmo`
Status: `extracted`
Source snapshot: `2026-12-10 UTC` (December 9 Pacific).

Canonical data: [molmo3-8b.json](../../data/extracted/molmo3-8b.json).
Views: [English](../../data/extracted/molmo3-8b.md) / [中文](../../data/extracted/molmo3-8b.zh.md).

## Scope

Dense Qwen3-derived spatial/3D VL model with dedicated pointing/mask heads; FP32 checkpoint and 16K context; 8B is backbone-class naming.

Apache-2.0 8B checkpoint, separate from Molmo3-4B. Initialized from Qwen3-8B and SigLIP 2 so400m; these pretrained components do not make this a Qwen thinking/agentic checkpoint. Card notes academic/non-commercial third-party training datasets and asks users to review data terms.

## Evidence map

[Manifest](../../data/sources/molmo3-8b/manifest.json) contains exact URLs, fetched-byte SHA256, and dates. Repository source files use pinned revisions. Mutable API inventories establish the current presence of weight shards, not a historical release date.

| Source asset                                                                                                                                            | Supports                                                                           |
| ------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------- |
| [checkpoint-config-json](https://huggingface.co/allenai/Molmo3-8B/resolve/b00d957bc9516a4483c7ee83d63718c25a53c108/config.json)                         | Architecture and explicit numeric settings                                         |
| [checkpoint-README-md](https://huggingface.co/allenai/Molmo3-8B/resolve/b00d957bc9516a4483c7ee83d63718c25a53c108/README.md)                             | Disclosed model identity, parameter accounting, modes and release scope            |
| [checkpoint-chat_template-jinja](https://huggingface.co/allenai/Molmo3-8B/resolve/b00d957bc9516a4483c7ee83d63718c25a53c108/chat_template.jinja)         | Exact inference formatting and accepted controls                                   |
| [checkpoint-configuration_molmo3-py](https://huggingface.co/allenai/Molmo3-8B/resolve/b00d957bc9516a4483c7ee83d63718c25a53c108/configuration_molmo3.py) | Implementation, lifecycle or source-specific supporting evidence                   |
| [checkpoint-modeling_molmo3-py](https://huggingface.co/allenai/Molmo3-8B/resolve/b00d957bc9516a4483c7ee83d63718c25a53c108/modeling_molmo3.py)           | Implementation, lifecycle or source-specific supporting evidence                   |
| [checkpoint-inventory](https://huggingface.co/api/models/allenai/Molmo3-8B)                                                                             | Current public checkpoint and weight-file inventory; not a first-release timestamp |
| [launch](https://allenai.org/blog/molmo3)                                                                                                               | Implementation, lifecycle or source-specific supporting evidence                   |

## Extraction limits

`15` scalar values use the explicit unknown marker. Empty optional structures do not assert absence. Training details are not inherited from a sibling merely because its geometry matches.

## Open questions

- Exact combined parameter count is not disclosed; 8B denotes the language-backbone class and must not be treated as all module parameters.
- Weights are FP32 (card and config) while examples request BF16 compute; training precision is not inferred from either.
- Config adapter vision_feature_layer=[24,18] differs from the card prose describing third-/ninth-to-last ViT layers; preserve the discrepancy for implementation review.
- Optimizer, token budget and LR schedule remain unknown; the card says long-context training was skipped.

## Verification

Schema, source hashes and deterministic views are checked in the [refresh record](../projects/late-2026-model-refresh.md). No weights were downloaded and no inference/quality/latency benchmark was run.
