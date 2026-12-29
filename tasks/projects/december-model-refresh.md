# December model refresh

Updated 2026-12-29. This state records a bounded public-source refresh focused on GLM,
with representative recent releases from other vendors. Canonical JSON owns each
model's technical facts; generated summaries and matrices are views of that data.

## Current state

- [x] Inspect official public inventories and pin release configurations, cards, licenses and prompt encoders.
- [x] Add 11 LLM/VL records; correct the GLM-5.3-Flash sibling claim and MiniMax-M3.1-Flash status.
- [x] Add schema v10 execution/recurrence and speculative guidance; migrate existing LLM records; update bilingual glossary adoption.
- [x] Regenerate views and complete schema, registry, formatting and regression checks.

## Release selection and findings

Inventory snapshots are [registered with hashes](../../data/sources/december-2026-release-inventory/manifest.json).
Nine official accounts were inspected: Z.AI, Qwen, Moonshot, DeepSeek, MiniMax,
Mistral, NVIDIA, Xiaomi and Google. These sorted inventory pages are a candidate
discovery sample, not a complete historical model catalog. Individual pinned
model files and registered API snapshots establish the selected releases and
presence of weights; no weight tensors were downloaded.

| Record                                                                                            | Finding                                                                                    | Fields containing UNKNOWN |
| ------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------ | ------------------------- |
| [GLM-5.3](../../data/extracted/glm-5.3.zh.md)                                                     | Same GLM-5.2 base; post-training-only upgrade; IndexShare retained.                        | 47                        |
| [GLM-5.4](../../data/extracted/glm-5.4.zh.md)                                                     | Loop Transformer: 78 unique layers, 28-layer block executed twice (106 layer evaluations). | 60                        |
| [Qwen4-35B-A3B](../../data/extracted/qwen4-35b-a3b.zh.md)                                         | 35B/3B LM + 20B n-gram tables + 2B MTP; 3:1 DeltaNet/QSA; four effort levels.              | 30                        |
| [Kimi-K3.1-Pro](../../data/extracted/kimi-k3.1-pro.zh.md)                                         | K3-derived joint RL; 24 Gated DSA layers replace Gated MLA; native image/text.             | 40                        |
| [DeepSeek-V4.1-Flash-1214](../../data/extracted/deepseek-v4.1-flash-1214.zh.md)                   | Config identical to pinned 1017; parallel tool calling; numeric effort aliases 50/75/100.  | 74                        |
| [MiniMax-M3.1-Flash](../../data/extracted/minimax-m3.1-flash.zh.md)                               | Weights released; 60 layers all sparse; mixed NVFP4/MXFP8 QAT; DSpark draft.               | 30                        |
| [Mistral-Large-4-1T-A52B](../../data/extracted/mistral-large-4-1t-a52b.zh.md)                     | New vendor anchor: MLA/DSA, ~1T/52B, Pixtral, CISPO RL and three-teacher OPD.              | 26                        |
| [NemoChonk-Flash-422B-A24B-Preview](../../data/extracted/nemochonk-flash-422b-a24b-preview.zh.md) | Mistral 5 Flash Preview: GDP + sparse MQA, latent MoE and 3-wide residual.                 | 33                        |
| [NemoChonk-Nano-95B-A7B-Preview](../../data/extracted/nemochonk-nano-95b-a7b-preview.zh.md)       | Mistral 5 Nano Preview: 95.2B/6.7B; same hybrid family at smaller scale.                   | 33                        |
| [Nemotron-Labs-Cascade-3-30B-A3B](../../data/extracted/nemotron-labs-cascade-3-30b-a3b.zh.md)     | NVIDIA Labs: Mamba2/GQA/MoE, Cascade RL and MOPD on nearly 1M environments/tasks.          | 13                        |
| [MiMo-V2.6-Flash-MOPD](../../data/extracted/mimo-v2.6-flash-mopd.zh.md)                           | Xiaomi: SWA/global MoE, image/video/audio input, MOPD2 and tool-repetition mitigation.     | 18                        |

Each summary links the English/Chinese views, canonical JSON and source URLs.
UNKNOWN counts include string fields containing the exact marker; null optional
subobjects and empty collections are not counted. Missing GLM parameter counts
are not filled from similar configs or intelligence-equivalence marketing claims.

GLM-5.4 has 78 unique backbone layers and 106 layer evaluations under the configured
two-cycle schedule. This is a derived arithmetic count from the disclosed partition,
not a 106-layer parameter set. Its custom license differs from plain MIT and from
the GLM-5.3 threshold. No loop execution speed or quality benchmark was run.

DeepSeek's December config equals the pinned October config after JSON parsing.
The dated records retain the family-report prefill and bounded-replay policy,
including the distinction between decoder query-tail rows and full-context global
keys, approximation semantics and missing optimization in the minimal reference.
Its authoritative encoder maps low/high/max to 50/75/100 and defaults to high;
the integer API range remains 1–100. Architecture context from the older family
report is explicitly attributed; December training details are not inherited.

The earlier MiniMax-M3.1-Flash source hashes remain intact. Pinned public-weight
sources are added under new asset names. The Mistral report's raw URL returns a
Git LFS pointer; the pointer and resolved PDF are separately registered, and only
the resolved PDF is used as report evidence.

## Structured inference and speculative guidance

Schema v10 adds `inference.optimizations` and independent
`inference.speculative_decoding`. Query work and KV/state retention have separate
selectors; phase, physical layers/cycle, approximation, training adaptation,
source/implementation scope, engine conditions and evidence remain explicit.
The [execution matrix](../../data/reports/inference-optimizations.zh.md) and
[speculative-decoding guide](../../data/reports/speculative-decoding.zh.md) are
canonical-data views, not inferred serving plans.

The records contain 51 execution/deployment rules across 16 models and 21 draft
options. Native MTP is distinct from an EAGLE framework interface; shipped DSpark
weights do not establish default-on speculation. GLM-5.3 has an external DSpark
opt-in, GLM-5.3-Flash and Kimi K3.1 have external DFlash options, and MiniMax/Mistral
have shipped DSpark drafts. Recipe conditions and unknown defaults are retained.
NVIDIA Cascade-3's inspected card/config has no draft guidance; this is a scoped
absence, not unsupported-inference evidence.

GLM-5.4's engine recipe states Cycle 1 Top-K reuse and dual KV banks (full-context
Cycle 0 plus 128-token Cycle 1 window). Its query-row selector stays UNKNOWN.
Main-branch loop code paths in Transformers/SGLang/vLLM returned 404, so these
rules are engine-documentation evidence, not inspected implementation proof.
The historical GLM-5.2 model-card hash changed upstream; the hash remains intact
and a separate pinned December card backs current inspection.

## Remaining candidates and disclosure gaps

| Candidate                                        | Reason / next step                                                                                                                                                                                                                      |
| ------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GLM-5.4 implementation / version-specific report | Resolve vendor parameter accounting, exact recurrent-pass cache updates, query pruning and training recipe. The engine recipe already describes dual banks and index reuse. The cited February GLM-5 report predates this architecture. |
| Kimi K3.2 Flash                                  | Linked in Moonshot's live site navigation; direct public HF model endpoint returned 401 on inspection. No public weights or extraction claimed; inspect the official release article before treating it as a released checkpoint.       |
| Kimi K2.7 Code                                   | Official HF endpoint exists, repository created June 2026; older lineage coverage, not selected as a late-year release.                                                                                                                 |
| MiMo V2.6 Pro MOPD / RL and Distill-Qwen-9B      | Official inventory identifies separate variants; Flash MOPD is the representative release selected here. Source additional records for size/training comparisons.                                                                       |
| NVIDIA Dory2.0-4B and other Labs/domain releases | December inventory includes small/quantized Labs variants and specialized checkpoints. Cascade-3 is the representative agentic model; avoid counting each repackaging as a new architecture.                                            |
| Google MedGemma 2 / Magenta Realtime 3           | Medical and media-specialized releases; outside this general LLM/VL refresh. Select the appropriate comparison question and track before extraction.                                                                                    |
| MiniMax H3-Image / Image-PE and Qwen Image 2.1   | Image generation uses the independent media track; not added as causal LLM/VL records.                                                                                                                                                  |
| Current engine support                           | The six existing versioned snapshots predate these additions. Blank/unassessed joins do not imply absence of support in current upstream engines.                                                                                       |

## Validation

Completed on the local `refresh-december-models` branch:

- Extraction validator: 46 LLM/VL, 6 engine, 3 media and 10 hardware records pass.
- Registry validator: 220 structured edges over 46 models; no vocabulary drift;
  generated indexes/reports are current.
- Regression suite: all 23 tests pass, including recurrence accounting and adoption.
- Pinned pre-commit hooks run on tracked and new files: all pass after formatting.
- Local Markdown links resolve; all 92 LLM bilingual views equal renderer output.
- Cached inspected source bytes are checked against manifest SHA256/size; current
  rules use pinned public files or explicitly mutable engine-recipe snapshots.
  Historical hashes are retained on source drift. The old MiniMax hosted-only
  blog and GLM-5.2 card caches are absent; current claims use separately registered sources.
- `git diff --check` passes.

Verification commands: `.venv/bin/python scripts/validate_extractions.py`,
`.venv/bin/python scripts/validate_registry.py`,
`.venv/bin/python -m unittest discover -s tests -v`, and the pinned pre-commit
hooks with `--files` covering tracked and untracked repository files.
No benchmark reproduction is claimed. This branch targets `main` for PR review.
Independent LLM review is not claimed; the diff contains large extracted and
generated datasets. The commit email for this repository is `yt0701@gmail.com`;
GitHub operations use the `TimYangst` account.
