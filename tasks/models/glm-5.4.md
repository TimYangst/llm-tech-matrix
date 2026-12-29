# GLM-5.4

Slug: `glm-5.4`
Family: `GLM`
Status: `extracted`

## Sources

The authoritative source list is [the manifest](../../data/sources/glm-5.4/manifest.json). Model files are pinned to the inspected HF commit; API metadata is a mutable snapshot from 2026-12-29. No weight payloads were downloaded.

- [Official architecture configuration](https://huggingface.co/zai-org/GLM-5.4/raw/e123c583d8cea643b7fec941d9b4b925a4ca4c2b/config.json)
- [Canonical JSON](../../data/extracted/glm-5.4.json)
- [English summary](../../data/extracted/glm-5.4.md) / [中文摘要](../../data/extracted/glm-5.4.zh.md)

## Resolved

- Loop Transformer: 78 unique layers, 28-layer block executed twice (106 layer evaluations).

## Open questions

See `open_questions` in the canonical JSON. Unknown parameter counts and missing training recipes remain UNKNOWN. Published benchmark claims are vendor evidence, not independently reproduced measurements.

## Inference and speculative guidance

Schema v10 records inspected instructions in `inference.optimizations` and
`inference.speculative_decoding`; see the generated model sections and comparison
reports. Native MTP, external DSpark/DFlash, framework names and workload-specific
defaults are separate. Model-card-linked engine recipes are engine-scoped snapshots,
not independent device measurements or universal model defaults.

The inspected main-branch Transformers, SGLang and vLLM loop-code paths returned
404\. The dual-bank/index-reuse policy is therefore engine-documentation evidence;
query pruning and code-level equivalence remain unresolved.
