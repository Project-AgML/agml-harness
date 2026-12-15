"""search_models() against a small local models.json (no network).

    uv run python -m unittest discover -s tests
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agml_agent import agml_catalog, search_models as sm

CATALOG = {
    "schema_version": 1,
    "policy": "External models; not benchmarked by AgML.",
    "models": [
        {
            "id": "weed-net",
            "name": "Weed Net",
            "publisher_type": "peer_reviewed",
            "machine_learning_task": "image_classification",
            "agricultural_tasks": ["weed_classification"],
            "crop_types": ["winter wheat", "weeds"],
            "links": {"weights": "https://example.org/w"},
            "agml_benchmarked": False,
            "verification": "source_reported",
            "reported_results": [
                {"eval_dataset": "deepweeds", "setting": "fine-tuned", "metrics": {"accuracy": 0.95},
                 "primary_metric": "accuracy", "source_url": "https://example.org/paper"}
            ],
            "datasets": [
                {"id": "deepweeds", "name": "DeepWeeds", "roles": ["train", "eval"], "description": "Rangeland weeds.",
                 "agml": {"status": "in_agml", "names": ["DeepWeeds_classification"]}},
                {"id": "extra", "name": "Extra Set", "roles": ["eval"], "link": "https://example.org/x",
                 "agml": {"status": "not_in_agml", "names": []}},
            ],
        },
        {
            # Claims verification without agml_benchmarked — must still come back unverified.
            "id": "sneaky",
            "name": "Sneaky Detector",
            "publisher_type": "community",
            "machine_learning_task": "object_detection",
            "agricultural_tasks": ["fruit_detection"],
            "crop_types": ["apple"],
            "links": {"weights": "https://example.org/s"},
            "agml_benchmarked": False,
            "verification": "agml_verified",
            "reported_results": [],
            "datasets": [],
        },
    ],
}


class SearchModelsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        Path(self.tmp.name, "models.json").write_text(json.dumps(CATALOG))
        self._old_dir = agml_catalog.WEBSITE_DATA_DIR
        agml_catalog.WEBSITE_DATA_DIR = self.tmp.name
        sm.model_catalog.cache_clear()
        sm._model_tokens.cache_clear()

    def tearDown(self):
        agml_catalog.WEBSITE_DATA_DIR = self._old_dir
        sm.model_catalog.cache_clear()
        sm._model_tokens.cache_clear()
        self.tmp.cleanup()

    def test_every_result_is_flagged_unverified(self):
        result = sm.search_models()
        self.assertEqual(result["total_matched"], 2)
        for model in result["results"]:
            self.assertFalse(model["agml_benchmarked"])
            self.assertIn("Not benchmarked by AgML", model["verification_note"])
        sneaky = sm.search_models(exact_id="sneaky")["results"][0]
        self.assertEqual(sneaky["verification"], "source_reported")

    def test_filters(self):
        self.assertEqual([m["id"] for m in sm.search_models(crop="wheat")["results"]], ["weed-net"])
        self.assertEqual([m["id"] for m in sm.search_models(ml_task="object_detection")["results"]], ["sneaky"])
        self.assertEqual([m["id"] for m in sm.search_models(dataset="DeepWeeds_classification")["results"]], ["weed-net"])
        self.assertEqual([m["id"] for m in sm.search_models("rangeland weeds")["results"]], ["weed-net"])
        self.assertEqual([m["id"] for m in sm.search_models(agml_data_only=True)["results"]], ["weed-net"])
        self.assertEqual([m["id"] for m in sm.search_models(publisher_type="community")["results"]], ["sneaky"])

    def test_exact_inlines_eval_dataset_and_agml_links(self):
        full = sm.search_models(exact_id="weed-net")["results"][0]
        self.assertEqual(full["reported_results"][0]["eval_dataset_description"], "Rangeland weeds.")
        self.assertTrue(full["datasets"][0]["agml_urls"][0].endswith("/datasets?dataset=DeepWeeds_classification"))
        self.assertEqual(full["datasets"][1]["agml_names"], [])

    def test_dataset_links(self):
        linked = sm.models_for_dataset("DeepWeeds_classification")
        self.assertEqual([m["id"] for m in linked], ["weed-net"])
        self.assertFalse(linked[0]["agml_benchmarked"])

    def test_missing_catalog_degrades(self):
        Path(self.tmp.name, "models.json").unlink()
        sm.model_catalog.cache_clear()
        self.assertEqual(sm.search_models()["results"], [])


if __name__ == "__main__":
    unittest.main()
