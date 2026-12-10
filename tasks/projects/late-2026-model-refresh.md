# Late-2026 model and knowledge-base refresh

## Current state

Evidence snapshot: December 9, 2026 Pacific / December 10 UTC. Branch:
`refresh/open-models-2026-12`; base:
`b2fb59064bc70412fcb7aff00208106c75d0aeeb`.

- [x] Check official inventories and distinguish released weights, hosted services and promises.
- [x] Add eight LLM/VL records and one media record with pinned source files.
- [x] Update bilingual views, glossary adoption, entry points and the interpretive comparison.
- [x] Run extraction and registry gates: 43 LLM/VL, 4 media, 6 engines, 10 hardware; 198 typed edges.
- [x] Independent source review; source-verified repairs prepared.
- [x] Formatting and local-link checks pass.
- [x] Complete independent repair checks and one native read-only Codex final review; all findings resolved (fixed heads below).

**Publication unavailable:** draft publication needs repository write access. Available GitHub login `coderspeare` has `READ` on `TimYangst/llm-tech-matrix`; the documented repository-scoped `git gh` alias and owner login are absent on this checkout. The local branch is the delivery artifact; no fork or remote write was made.

## Scope and authorization

User request: “最近又有不少新的开源模型release 出来，我们更新一下模型、知识库吧”.
This authorizes the model/source/glossary refresh. It does not authorize merging,
downloading model weights, running inference, or updating live services.

The schemas, engine snapshots and hardware records are unchanged. One scoped
renderer correction displays actual newlines as HTML line breaks inside effort
table cells; canonical prompt strings retain the exact source text. New records
remain `extracted`, not `reviewed`: the roadmap's latter state means human review. Older phase records retain their historical meaning.

## Delivered records

| Record                                                                 | Release evidence                                          | Comparison point                                                              |
| ---------------------------------------------------------------------- | --------------------------------------------------------- | ----------------------------------------------------------------------------- |
| [Qwen4-35B-A3B](../models/qwen4-35b-a3b.md)                            | December checkpoint/card                                  | Native 1M; QSA/DeltaNet, n-gram tables and MTP accounting.                    |
| [Kimi K3.1 Pro](../models/kimi-k3.1-pro.md)                            | November launch and current official weight inventory     | Gated DSA replaces K3's Gated MLA; latent MoE and MXFP4 QAT.                  |
| [MiniMax M3.1 Flash](../models/minimax-m3.1-flash.md)                  | October model launch; current weights verified separately | All-layer MSA, mixed precision and DSpark; old source-only blocker resolved.  |
| [Mistral Large 4](../models/mistral-large-4-1t-a52b.md)                | October 29 lifecycle entry                                | DSA, shared indexers, retained YOCO, FP8 reference and embedded DSpark.       |
| [Nemotron Super VL](../models/nemotron-3.5-super-vl-120b-a12b-bf16.md) | October 15 card                                           | Mamba-2/latent-MoE/GQA blocks, three reasoning modes and MTP.                 |
| [Nemotron Bolt E2B](../models/nemotron-3.5-bolt-e2b-bf16.md)           | December 4 card; repository created earlier               | Dense Gemma-derived PLE/KV sharing; effective parameters are not a MoE count. |
| [MiMo Flash MOPD](../models/mimo-v2.6-flash-mopd.md)                   | Dated September 27 official repetition-analysis blog      | Missing earlier design point: omni inputs, MXFP4 QAT, Muown/MOPD2 and DFlash. |
| [Molmo3-8B](../models/molmo3-8b.md)                                    | December model card                                       | Dense spatial/3D understanding with pointing and segmentation heads.          |
| [H3-Image](../models/minimax-h3-image.md)                              | November 10 license / November 11 blog                    | Image-generation media record; separate external text-encoder dependency.     |

Eight LLM/VL records take the catalog from 35 to 43; Mistral, NVIDIA, Xiaomi and
Ai2 increase vendor coverage from five to nine. Media grows from three to four.
Three bilingual glossary entries cover Mamba-2, cross-layer KV sharing and
per-layer token embeddings. Existing adoption tables distinguish these from
n-gram embedding and sparse-index reuse.

The maintained [comparison](../../data/reports/model-trends.md)
([中文](../../data/reports/model-trends.zh.md)) answers how parameter accounting,
attention state, effort controls and checkpoint scope affect comparisons.

## Release follow-ups

These candidates are not counted as completed extractions. Availability statements
are bounded by this evidence snapshot, not perpetual claims about a vendor.

| Candidate                               | Verified state                                                                                         | Next action / primary evidence                                                                                                                                                                                               |
| --------------------------------------- | ------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GLM-5.4                                 | Announced hosted model; weights planned after safety hardening                                         | [Official blog](https://z.ai/blog/glm-5.4?lang=en). The HTML is a shell; the linked content bundle is registered in the audit manifest and explicitly states the weight-release plan. Recheck the exact official checkpoint. |
| MiniMax M4                              | Hosted launch; weight release planned after internal/third-party evaluations                           | [Official announcement](https://www.minimax.io/blog/m4). Do not infer its architecture from M3.1 or count a promised release.                                                                                                |
| Nemotron 4 Super                        | Announced; expected early 2027                                                                         | [NVIDIA announcement](https://blogs.nvidia.com/blog/local-ai-openshell-rtx-spark-gtc-dc/). Current extraction uses released Nemotron 3.5 design points.                                                                      |
| Amazon Ergo 1.0                         | AWS declares downloadable open weights; exact official HF checkpoint/config not verified in this audit | [AWS model card](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-ergo-1-0.html). Resolve official artifact identity and license before extraction; this is not classified as “weights promised”.      |
| Qwen4-Max / other named Qwen4 sizes     | Hosted Max is separate from the extracted 35B open checkpoint                                          | Follow official Qwen releases; do not turn documentation examples into proof of published weights.                                                                                                                           |
| GLM-5.3 flagship, Kimi K2.7 Code        | Earlier official checkpoints missing from this representative batch                                    | Source version-specific configs/reports; do not inherit dimensions from GLM-5.3-Flash or Kimi K2.6.                                                                                                                          |
| Other generators and specialized models | Existing media/research inventory remains scoped separately                                            | Choose a comparison question; this refresh is not an exhaustive transcription, robotics or embedding catalog.                                                                                                                |

DeepSeek's newest checkpoint identified in the inspected official inventory remains
V4.1-Flash-1017, already extracted. Repository modification dates are not new releases.

## Source provenance and limits

[Audit manifest](../../data/sources/late-2026-release-audit/manifest.json) records
the official organization inventories and announcement bytes. Each new model's
manifest records the exact HF revision for configs, cards, templates, licenses
and code. Inventory API responses and vendor webpages are dated mutable snapshots;
their counters/markup can change and a future hash mismatch requires review.

83 current assets are registered across the ten touched source manifests. The
pre-existing MiniMax M3.1 launch asset has an additional historical hash whose
original cached bytes are absent. A fresh fetch differs from that hash; it was
preserved as a mismatch, not overwritten or declared verified. The audit manifest
separately registers the current launch page, rechecked for October 19 timing.
New architecture facts come from the pinned released checkpoint. The original
historical HTML cannot be reproduced from this cache.

No raw source files, model payloads, credentials or local environment paths are
committed. The manifests and source-specific task notes are the reproducibility
entry points.

## Review and validation

Independent read-only canonical-data review found eight issues: missing Mistral
DSpark, Bolt's double-width FFN, Super's medium-effort mode, MiMo's MTP objective,
MSA units/local-block arithmetic, MiMo release timing, Qwen sampling settings and
Mistral activation precision. Repairs were checked against the registered sources;
the MiMo date is supported by the added dated official blog rather than HF creation.
MTP objective depth remains unknown where module depth does not establish it.

Validation before final publication:

- Extraction gate: PASS, 0.308 seconds; 43 LLM/VL, 6 engines, 4 media, 10 hardware.
- Registry/freshness gate: PASS, 0.629 seconds; 28 typed techniques, 198 edges, no vocabulary drift.
- Independent targeted schema/source/hash check: 0.022 seconds, no GPU or broad tests.
- Formatting: all applicable changed-file pre-commit hooks pass; 1750 local links checked with no missing targets (0.039 seconds).
- CPU regression suite: all 16 tests PASS, 0.090 seconds. The native reviewer could not create temporary files in its read-only sandbox; the normal workspace run resolves those sandbox-only errors.
- Independent repair checks and native Codex review: completed; outcomes below. Publication remains unavailable with the login permissions above.

The repaired-data review resolved the original eight findings and caught one
remaining canonical-string issue: the medium-effort suffix stored literal
backslash-n characters instead of two actual LF characters. The fix preserves
source bytes in JSON and handles display in the renderer, including existing
DeepSeek/Kimi multiline effort rows. A focused bilingual rendering regression
test passes (one test, 0.001 seconds). The normal workspace CPU suite also passes.
No device runs are needed. No quality, latency or throughput result is claimed as independently
reproduced.

### Fixed-head review record

- Independent canonical-source review at `3f25de4`, followed by the scoped newline
  repair check at `064e940`: all initial findings resolved.
- One native final review: `gpt-6.1-sol`, high reasoning, confirmed `read-only`
  sandbox; base `origin/main` / `b2fb59064bc70412fcb7aff00208106c75d0aeeb`,
  reviewed head `064e940244a1d248107d48cb5d2410073ce044e8`.
- The native review found two additional omissions: Super's disclosed SFT Adam
  optimizer/warm-up schedule and MiniMax's structured vision compression sizes.
  Both were fixed at `b3ccdd1305d494b6e7726b65ee0f564b2d17dc82` and independently
  checked against the cached report/config. No blocking findings remain; targeted
  schema/config/count checks passed in 0.0007 seconds.
- No second full native review was run. Changes after `b3ccdd1` record completion
  evidence only. Local review logs and repair reports are preserved under the
  ignored `.claude/drafts/review/2026-12-10-model-refresh/` directory. The native
  CLI log does not emit token/cost totals.

Native review command:

```bash
codex --sandbox read-only review --base origin/main \
  -c review_model='gpt-6.1-sol' -c model='gpt-6.1-sol' \
  -c model_reasoning_effort='high'
```
