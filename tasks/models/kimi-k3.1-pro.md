# Kimi K3.1 Pro

Slug: `kimi-k3.1-pro`
Family: `Kimi`
Status: `extracted`
Source snapshot: `2026-12-10 UTC` (December 9 Pacific).

Canonical data: [kimi-k3.1-pro.json](../../data/extracted/kimi-k3.1-pro.json).
Views: [English](../../data/extracted/kimi-k3.1-pro.md) / [中文](../../data/extracted/kimi-k3.1-pro.zh.md).

## Scope

K3.1 replaces the 24 Gated MLA full-attention layers with Gated DSA, retaining 69 KDA layers and latent MoE; 2.8T/104B, MXFP4 QAT.

Open Kimi-K3.1-Pro checkpoint under its custom Kimi K3.1 Pro license. Highspeed is a hosted offering; no separate Highspeed weights are established by these sources. Post-trained from Kimi K3, with a documented attention change: 24 Gated MLA layers become Gated DSA. API launch promises weights by November 4; the current official repository includes weight shards.

## Evidence map

[Manifest](../../data/sources/kimi-k3.1-pro/manifest.json) contains exact URLs, fetched-byte SHA256, and dates. Repository source files use pinned revisions. Mutable API inventories establish the current presence of weight shards, not a historical release date.

| Source asset                                                                                                                                                     | Supports                                                                           |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------- |
| [checkpoint-config-json](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/resolve/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/config.json)                           | Architecture and explicit numeric settings                                         |
| [checkpoint-README-md](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/resolve/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/README.md)                               | Disclosed model identity, parameter accounting, modes and release scope            |
| [checkpoint-LICENSE](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/resolve/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/LICENSE)                                   | License terms and publication evidence                                             |
| [checkpoint-encoding_k3-py](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/resolve/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/encoding_k3.py)                     | Exact inference formatting and accepted controls                                   |
| [checkpoint-configuration_kimi_k3-py](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/resolve/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/configuration_kimi_k3.py) | Implementation, lifecycle or source-specific supporting evidence                   |
| [checkpoint-inventory](https://huggingface.co/api/models/moonshotai/Kimi-K3.1-Pro)                                                                               | Current public checkpoint and weight-file inventory; not a first-release timestamp |
| [launch](https://www.kimi.ai/blog/kimi-k3-1-pro)                                                                                                                 | Implementation, lifecycle or source-specific supporting evidence                   |

## Extraction limits

`23` scalar values use the explicit unknown marker. Empty optional structures do not assert absence. Training details are not inherited from a sibling merely because its geometry matches.

## Open questions

- The explanation injected by encoding_k3.py still mentions medium, while its validation and the card accept only low/high/max.
- The full K3.1 pretraining/DSA-adaptation optimizer, token budget, learning-rate schedule, and RL algorithm are undisclosed; K3 history is not assumed to apply unchanged.
- No draft layer ships in text_config.num_nextn_predict_layers=0; the sources do not disclose a replacement speculative-decoding module.

## Verification

Schema, source hashes and deterministic views are checked in the [refresh record](../projects/late-2026-model-refresh.md). No weights were downloaded and no inference/quality/latency benchmark was run.
