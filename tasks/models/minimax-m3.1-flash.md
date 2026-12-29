# MiniMax-M3.1-Flash

Slug: `minimax-m3.1-flash`
Family: `MiniMax`
Status: `extracted`

## Sources

The authoritative source list is [the manifest](../../data/sources/minimax-m3.1-flash/manifest.json). Model files are pinned to the inspected HF commit; API metadata is a mutable snapshot from 2026-12-29. No weight payloads were downloaded.

- [Official architecture configuration](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/raw/ce7f4df87d2e05262f5775f373dac4772f134041/config.json)
- [Canonical JSON](../../data/extracted/minimax-m3.1-flash.json)
- [English summary](../../data/extracted/minimax-m3.1-flash.md) / [中文摘要](../../data/extracted/minimax-m3.1-flash.zh.md)

## Resolved

- Weights released; 60 layers all sparse; mixed NVFP4/MXFP8 QAT; DSpark draft.

## Open questions

See `open_questions` in the canonical JSON. Unknown parameter counts and missing training recipes remain UNKNOWN. Published benchmark claims are vendor evidence, not independently reproduced measurements.

The earlier hosted-only manifest assets remain intact. New `*_weights_release` assets record the later public weights/config release; the old source hashes were not replaced.
