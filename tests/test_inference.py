"""Inference evidence and query tests for independent Q/KV and draft-method axes."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

from llm_tech_matrix.extraction.render import render
from llm_tech_matrix.schema import UNKNOWN, ExecutionRows, ExtractedModel
from llm_tech_matrix.synthesis.inference import select_draft_options, select_optimizations
from llm_tech_matrix.synthesis.registry import load_extractions
from scripts.validate_extractions import validate_inference_manifest

ROOT = Path(__file__).resolve().parents[1]


class InferenceTests(unittest.TestCase):
    def setUp(self):
        self.records = load_extractions(ROOT / "data/extracted")

    def test_tail_query_does_not_match_a_local_kv_window(self):
        found = select_optimizations(self.records, phase="prefill", query_rows="tail")
        self.assertEqual(
            {item["model"] for item in found},
            {
                "deepseek-v4.1-flash",
                "deepseek-v4.1-flash-1017",
                "deepseek-v4.1-flash-1214",
            },
        )
        for item in found:
            self.assertEqual(item["query_rows"]["max_tokens"], 128)
            global_kv = next(
                state for state in item["states"] if state["name"] == "decoder_global_kv"
            )
            self.assertEqual(global_kv["rows"]["selector"], "all")
            self.assertIsNone(global_kv["rows"]["max_tokens"])
        loop = next(
            item
            for item in select_optimizations(self.records, model="glm-5.4")
            if item["id"] == "loop-dual-bank"
        )
        self.assertEqual(loop["query_rows"]["selector"], UNKNOWN)
        self.assertEqual(loop["states"][1]["rows"]["max_tokens"], 128)

    def test_row_caps_require_a_matching_selector(self):
        for value in [
            {"selector": "all", "max_tokens": 128},
            {"selector": "tail", "max_tokens": 0},
            {"selector": "window"},
            {"selector": "compressed"},
        ]:
            with self.subTest(value=value), self.assertRaises(ValidationError):
                ExecutionRows.model_validate(value)

    def test_inference_evidence_must_be_reviewed_and_registered(self):
        record = copy.deepcopy(self.records["deepseek-v4.1-flash-1214"])
        record["inference"]["optimizations"][0]["evidence"][0]["source"] = (
            "https://example.org/unreviewed"
        )
        with self.assertRaises(ValidationError):
            ExtractedModel.model_validate(record)
        model = ExtractedModel.model_validate(self.records["deepseek-v4.1-flash-1214"])
        manifest = json.loads(
            (ROOT / "data/sources/deepseek-v4.1-flash-1214/manifest.json").read_text()
        )
        removed = model.inference.reviewed_sources[0]
        manifest["assets"] = [asset for asset in manifest["assets"] if asset["url"] != removed]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            path.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                validate_inference_manifest(model, path)

    def test_native_mtp_and_external_dspark_do_not_share_defaults(self):
        options = select_draft_options(self.records, method="dspark", engine="vllm")
        glm = next(option for option in options if option["model"] == "glm-5.3")
        self.assertEqual(glm["weight_delivery"], "separate_checkpoint")
        self.assertEqual(glm["model_default_enabled"], UNKNOWN)
        self.assertFalse(glm["recipes"][0]["recipe_default_enabled"])
        native = self.records["glm-5.3"]["inference"]["speculative_decoding"]["options"][0]
        self.assertEqual((native["method"], native["weight_delivery"]), ("mtp", "in_checkpoint"))

    def test_rule_dependencies_and_layer_scope_are_checked(self):
        for field, value in [("requires", ["missing-rule"]), ("layers", [40])]:
            record = copy.deepcopy(self.records["deepseek-v4.1-flash-1214"])
            record["inference"]["optimizations"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValidationError):
                ExtractedModel.model_validate(record)

    def test_bilingual_views_keep_speculation_and_execution_sections(self):
        model = ExtractedModel.model_validate(self.records["glm-5.3"])
        for language, title in [
            ("en", "Speculative decoding: official guidance"),
            ("zh", "推测解码\uff1a官方指导"),
        ]:
            output = render(model, lang=language, slug="glm-5.3")
            self.assertIn(title, output)
            self.assertIn("dspark-vllm-opt-in", output)
            self.assertIn("RedHatAI/GLM-5.3-speculator.dspark", output)


if __name__ == "__main__":
    unittest.main()
