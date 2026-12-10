# LLM Tech Evolution Matrix

> 中文版：[README.zh.md](./README.zh.md)

A structured, continuously updatable knowledge base that tracks and decomposes the technical stacks of mainstream AI models — for **horizontal comparison** across vendors and **vertical analysis** of single techniques over time.

## Status

**M1 in progress.** **43 LLM/VL records across 9 vendors** validate against LLM schema v8. **4 media records** use independent media schema v1; 6 engine snapshots and 10 hardware records remain separate. Browse the [LLM index](data/extracted/README.md), [media index](data/extracted/media/README.md), [technique matrix](data/reports/technique-index.md), and [interpretive comparison](data/reports/model-trends.md).

The release refresh adds Qwen4-35B-A3B, Kimi-K3.1-Pro, MiniMax-M3.1-Flash, Mistral Large 4, two NVIDIA Nemotron 3.5 design points, MiMo-V2.6-Flash-MOPD, Molmo3-8B, and H3-Image. MiniMax M3.1 Flash has released weights. Announced GLM-5.4, MiniMax M4 and Nemotron 4 remain outside the extracted open-weight count until their weight releases are verified. Amazon Ergo has a separate checkpoint-verification follow-up.

Sources, review scope and the remaining release inventory are in the [refresh record](tasks/projects/late-2026-model-refresh.md); the per-model inventory is in [tasks/ROADMAP.md](tasks/ROADMAP.md).

The [hardware catalog](data/extracted/hardware/README.md) adds **10 representative accelerators** across NVIDIA, AMD, Google, AWS and Intel, using independent hardware schema v1. Public specifications carry source links, exact variants, units and peak-performance qualifications. Internal measurements are excluded. Start with the [hardware procedure](docs/hardware/overview.md) or [active coordination state](tasks/projects/public-hardware-catalog.md).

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
  reports/             Generated matrices/coverage; maintained bilingual model-trends analysis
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
