"""Guard Markdown display of exact prompt strings in canonical model records."""

from __future__ import annotations

import unittest
from pathlib import Path

from llm_tech_matrix.extraction.render import render
from llm_tech_matrix.schema import ExtractedModel


class RenderTests(unittest.TestCase):
    def test_multiline_effort_suffix_stays_in_one_table_row(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "data/extracted/nemotron-3.5-super-vl-120b-a12b-bf16.json"
        )
        model = ExtractedModel.model_validate_json(path.read_text(encoding="utf-8"))
        level = model.training.alignment.reasoning_effort.levels[1]
        self.assertEqual(level.rendering, "\n\n{reasoning effort: efficient}")
        expected_row = "| `medium-effort` | — |  | <br><br>{reasoning effort: efficient} | — |"
        for lang in ("en", "zh"):
            with self.subTest(lang=lang):
                output = render(model, lang=lang)
                self.assertIn(expected_row, output.splitlines())
                self.assertNotIn(level.rendering, output)
        self.assertEqual(level.rendering, "\n\n{reasoning effort: efficient}")
