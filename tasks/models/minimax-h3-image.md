# MiniMax-H3-Image

Slug: `minimax-h3-image`
Family: `MiniMax`
Status: `extracted`
Source snapshot: `2026-12-10 UTC` (December 9 Pacific).

[Canonical media record](../../data/extracted/media/minimax-h3-image.json),
[English](../../data/extracted/media/minimax-h3-image.md) / [中文](../../data/extracted/media/minimax-h3-image.zh.md),
and [source manifest](../../data/sources/minimax-h3-image/manifest.json).

## Evidence and scope

- Pinned `README.md` and `transformer/config.json`: 33.1B, 50-layer image DiT, 56 heads; audio branch removed. The DiT count is not the pipeline total.
- Pinned VAE config: 24 latent channels and a 24-layer 2D ViT decoder. The card gives 16x spatial compression.
- `pdd_config.json`: six steps and seven sigma endpoints. Scheduler config: Euler velocity update. No guessed original flow-matching training objective.
- `LICENSE` explicitly dates release November 10; vendor launch blog is November 11. Canonical date uses month precision.
- `model_index.json` references the separate MiniMax-H3 text encoder with `revision=null`. A local encoder config does not make the released image repository self-contained.
- Prompt-expander PE weights are separate; hosted Context-IR and Highspeed latency are not properties measured for this base checkpoint.

## Open questions

The full pipeline parameter total, original objective, optimizer and data recipe are not disclosed. Reproduction needs an independently pinned external text encoder. Territory restrictions remain in the license; `open_weights` does not mean unrestricted licensing.

Field-level evidence is in the media JSON. Validation and independent review are recorded in the [refresh record](../projects/late-2026-model-refresh.md).
