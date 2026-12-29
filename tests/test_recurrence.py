"""Check recurrence accounting across extraction, rendering and synthesis."""

import json
import unittest
from pathlib import Path

from llm_tech_matrix.extraction.render import render
from llm_tech_matrix.schema import ExtractedModel
from llm_tech_matrix.synthesis.registry import build_edges, load_extractions, load_registry

ROOT = Path(__file__).resolve().parents[1]


class RecurrenceTests(unittest.TestCase):
    def test_loop_depth_does_not_replace_unique_layer_count(self):
        record = json.loads((ROOT / "data/extracted/glm-5.4.json").read_text())
        model = ExtractedModel.model_validate(record)
        backbone = model.architecture.backbone
        recurrence = backbone.recurrence
        self.assertIsNotNone(recurrence)
        self.assertEqual(
            backbone.layers,
            recurrence.prelude_layers + recurrence.recurrent_layers + recurrence.coda_layers,
        )
        execution_depth = (
            recurrence.prelude_layers
            + recurrence.recurrent_layers * recurrence.cycles
            + recurrence.coda_layers
        )
        self.assertGreater(execution_depth, backbone.layers)
        for language, label in [("en", "Layer recurrence"), ("zh", "骨干层循环")]:
            output = render(model, lang=language, slug="glm-5.4")
            self.assertIn(label, output)
            self.assertIn(str(execution_depth), output)

    def test_ordinary_model_does_not_acquire_loop_adoption(self):
        records = load_extractions(ROOT / "data/extracted")
        edges, unregistered = build_edges(records, load_registry())
        self.assertFalse(unregistered)
        self.assertEqual(edges["loop-transformer"], {"glm-5.4"})
        model = ExtractedModel.model_validate(records["glm-5.3"])
        self.assertIsNone(model.architecture.backbone.recurrence)
        self.assertNotIn("Layer recurrence", render(model))


if __name__ == "__main__":
    unittest.main()
