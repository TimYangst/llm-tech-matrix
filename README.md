# LLM Tech Evolution Matrix

> 中文版：[README.zh.md](./README.zh.md)

A structured, continuously updatable knowledge base that tracks and decomposes the technical stacks of mainstream AI models — for **horizontal comparison** across vendors and **vertical analysis** of single techniques over time.

## Status

**M1 in progress; 46 LLM/VL records across 8 vendors** validate against LLM schema v10.
The [December refresh](tasks/projects/december-model-refresh.md) adds GLM-5.3/5.4,
Qwen4, Kimi K3.1 Pro, DeepSeek-V4.1-Flash-1214, released MiniMax-M3.1-Flash weights,
Mistral Large 4/NemoChonk, NVIDIA Cascade-3 and Xiaomi MiMo. GLM-5.4's loop weight
sharing is distinct from GLM-5.3's unchanged base and the separate Flash backbone.

Browse the [LLM index](data/extracted/README.md), [technique matrix](data/reports/technique-index.md)
and [refresh findings](tasks/projects/december-model-refresh.md). Unknown disclosure remains explicit;
vendor benchmark claims are not independently reproduced measurements.

Source-backed [inference execution rules](data/reports/inference-optimizations.md)
and [speculative-decoding guidance](data/reports/speculative-decoding.md) distinguish
query/KV scope, native/external drafts and engine-specific defaults. Query canonical
rules with `uv run python -m llm_tech_matrix.synthesis.inference --phase prefill --query-rows tail`.

The independent tracks contain [3 media records](data/extracted/media/README.md),
6 engine snapshots and [10 public accelerator records](data/extracted/hardware/README.md).
Their schemas and evidence contracts remain independent of LLM schema v10.

## Where to find things

| If you want to …                                      | Read                                                                   |
| ----------------------------------------------------- | ---------------------------------------------------------------------- |
| Understand why this project exists                    | [`docs/vision.md`](./docs/vision.md)                                   |
| Know the LLM/VL extraction fields                     | [`docs/schema.md`](./docs/schema.md)                                   |
| Understand the sourcing → extraction → synthesis flow | [`docs/pipeline.md`](./docs/pipeline.md)                               |
| Follow naming, file layout, schema-versioning rules   | [`docs/conventions.md`](./docs/conventions.md)                         |
| See the strategic roadmap (milestones, scope)         | [`docs/roadmap.md`](./docs/roadmap.md)                                 |
| See which models are queued / extracted / reviewed    | [`tasks/ROADMAP.md`](./tasks/ROADMAP.md)                               |
| Browse LLM/VL records                                 | [`data/extracted/README.md`](./data/extracted/README.md)               |
| See which models use which technique                  | [`data/reports/technique-index.md`](./data/reports/technique-index.md) |

For media use the [schema](docs/media/schema.md) and [index](data/extracted/media/README.md).
For engines use the [schema](docs/engines/schema.md), [snapshot inventory](tasks/ENGINES.md)
and [support matrix](data/reports/engine-support-matrix.md).

## Repository layout

```
docs/                  Authoritative reference docs (vision, schema, pipeline, conventions, roadmap)
  glossary/            Per-technique wiki, bilingual — short entries with "Used by" tables
src/llm_tech_matrix/   Python package
  engine_schema.py     Engine snapshots (schema v3)
  media_schema.py      Media generation (schema v1)
  hardware_schema.py   Public accelerator specifications (schema v1)
  schema.py            Pydantic models — executable version of docs/schema.md
  sourcing/            Layer 1 — fetch HF configs, papers, blogs; manifest + sha256
  extraction/          Layer 2 — agent extraction; render*.py generate bilingual views.
  synthesis/           Layer 3 — registry.py + index.py generate the browse surfaces
scripts/               validate_extractions.py + validate_registry.py (CI gates) + migrations
data/
  sources/<model>/     manifest.json (committed) + cached raw files (gitignored)
  extracted/<model>.json  Schema-validated extraction output (committed)
  extracted/<model>.md    Rendered English summary (committed, generated from the .json)
  extracted/<model>.zh.md Rendered Chinese summary (committed, generated from the .json)
  extracted/engines/     Engine JSON + bilingual summaries (schema v3)
  extracted/media/       Media JSON + bilingual summaries/index (schema v1)
  sources/hardware/      Per-variant public source manifests + ignored cached files
  extracted/hardware/    Hardware JSON + bilingual summaries/index (schema v1)
  extracted/README.md     Generated model index (do not hand-edit)
  reports/             Generated: technique-index.md (technique↔model matrix), coverage.md
tasks/
  projects/            Project/phase coordination state and handoffs
  ENGINES.md           Engine snapshot inventory and calendar
  ROADMAP.md           Per-model status table + Current focus
  models/<model>.md    Per-model notes, sources, open questions
  hardware/<slug>.md   Per-variant source/evidence notes and open questions
.claude/skills/        LLM/engine extraction and PR drafting procedures
```

Run `uv run python -m unittest discover -s tests -v` for media and hardware regression checks. CI also runs schema, source-evidence and generated-view validation via `scripts/validate_extractions.py`.

## Quickstart

This project is built with [`uv`](https://docs.astral.sh/uv/) on Python 3.13.

```bash
# Install the locked dependencies
uv sync --locked

# Validate committed LLM, engine, media and hardware records and generated indexes
uv run python scripts/validate_extractions.py
uv run python scripts/validate_registry.py
```

Adding a dependency:

```bash
uv add <package>
```

## Development setup

Once after cloning:

```bash
uv sync                       # install deps (runtime + dev)
uv run pre-commit install     # activate the git hook
```

Full guide — style, lint/format commands, CI, AI code review, PR
conventions — in [`docs/development.md`](./docs/development.md).

Validating committed records needs no HF_TOKEN. Consult `.env.example` before
fetching sources; model-weight downloads and inference are outside this workflow.

## Contributing a new model extraction

1. Add an entry to [`tasks/ROADMAP.md`](./tasks/ROADMAP.md) with status `backlog`, and
   create `tasks/models/<model-slug>.md` listing candidate source URLs.

2. Register the sources — this downloads them, records sha256, and writes the manifest:
   `uv run python -m llm_tech_matrix.sourcing add <slug> --name config --kind hf_config --url ... --filename config.json`
   (then `python -m llm_tech_matrix.sourcing.pdf_to_text <slug>` if any asset is a PDF).

3. Run the `extract-model` skill (or extract by hand following [`docs/schema.md`](./docs/schema.md))
   to produce `data/extracted/<model-slug>.json`.

4. Validate it against `src/llm_tech_matrix/schema.py` — this is what CI enforces.

5. Render the committed bilingual summaries:
   `uv run python -m llm_tech_matrix.extraction.render <slug>`. Never hand-edit the
   generated `.md` / `.zh.md` — change the JSON or the renderer instead.

6. Add "Used by" rows to the relevant [`docs/glossary/`](./docs/glossary/) entries (both
   `<entry>.md` and `<entry>.zh.md`), and update the roadmap status to `extracted`.

7. After vocabulary/glossary updates, run `uv run python -m llm_tech_matrix.synthesis.index`, then both validation commands above so model indexes and technique reports stay current.

These steps are for LLM/VL records. Audio/video generation uses the
[media procedure](docs/media/overview.md) and `data/extracted/media/`; engine
snapshots use the [engine procedure](docs/engines/overview.md). Accelerator specifications use the [hardware procedure](docs/hardware/overview.md), `--track hardware` sourcing and `data/extracted/hardware/`.

The full LLM/VL procedure lives in [`.claude/skills/extract-model/SKILL.md`](./.claude/skills/extract-model/SKILL.md).

## Cardinal rule

When information is not present in source material, the field value is the literal string `"[Unknown/Not Disclosed]"`. **Never hallucinate.** Half this project's value is data you can trust. See [`docs/schema.md`](./docs/schema.md#cardinal-rule-no-hallucination) for the full rule and the inferred-fields mechanism for closed models.
