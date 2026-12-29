# DeepSeek-V4.1-Flash-1214

Slug: `deepseek-v4.1-flash-1214`
Family: `DeepSeek`
Status: `extracted`

## Sources

The authoritative source list is [the manifest](../../data/sources/deepseek-v4.1-flash-1214/manifest.json). Model files are pinned to the inspected HF commit; API metadata is a mutable snapshot from 2026-12-29. No weight payloads were downloaded.

- [Official architecture configuration](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/raw/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json)
- [Canonical JSON](../../data/extracted/deepseek-v4.1-flash-1214.json)
- [English summary](../../data/extracted/deepseek-v4.1-flash-1214.md) / [中文摘要](../../data/extracted/deepseek-v4.1-flash-1214.zh.md)

## Resolved

- Config identical to pinned 1017; parallel tool calling; numeric effort aliases 50/75/100.

## Open questions

See `open_questions` in the canonical JSON. Unknown parameter counts and missing training recipes remain UNKNOWN. Published benchmark claims are vendor evidence, not independently reproduced measurements.

## Inference execution coverage

The family report (§2.2, §3.2.2) describes full-prompt encoder work in layers 0–19, full-context decoder global-KV projection and approximate 128-token decoder SWA replay. Full/Reindex indexer query rows are limited to the replay tail; global keys retain full-context scope. The minimal reference does not implement this optimized row-selection schedule. Schema v10 records these rules in `inference.optimizations`, with separate query and KV/state scope, approximation and evidence. The speculative-decoding section separately records DSpark guidance.
