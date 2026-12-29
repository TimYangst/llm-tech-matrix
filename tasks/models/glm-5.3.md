# GLM-5.3

Slug: `glm-5.3`
Family: `GLM`
Status: `extracted`

## Sources

The authoritative source list is [the manifest](../../data/sources/glm-5.3/manifest.json). Model files are pinned to the inspected HF commit; API metadata is a mutable snapshot from 2026-12-29. No weight payloads were downloaded.

- [Official architecture configuration](https://huggingface.co/zai-org/GLM-5.3/raw/ba32f8c19c8738e2c57c71798c601d477a7bf844/config.json)
- [Canonical JSON](../../data/extracted/glm-5.3.json)
- [English summary](../../data/extracted/glm-5.3.md) / [中文摘要](../../data/extracted/glm-5.3.zh.md)

## Resolved

- Same GLM-5.2 base; post-training-only upgrade; IndexShare retained.

## Open questions

See `open_questions` in the canonical JSON. Unknown parameter counts and missing training recipes remain UNKNOWN. Published benchmark claims are vendor evidence, not independently reproduced measurements.

## Inference and speculative guidance

Schema v10 records inspected instructions in `inference.optimizations` and
`inference.speculative_decoding`; see the generated model sections and comparison
reports. Native MTP, external DSpark/DFlash, framework names and workload-specific
defaults are separate. Model-card-linked engine recipes are engine-scoped snapshots,
not independent device measurements or universal model defaults.
