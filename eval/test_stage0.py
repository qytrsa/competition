import json
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hub"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_bottleneck import summarize
from test_swap_labeling import fixture
from recall_swapaware import build
import recall


class StageZero(unittest.TestCase):
    def test_invalid_labels(self):
        for value in (None, "A", "unknown", "", False):
            with self.subTest(value=value), self.assertRaises(ValueError):
                rows = fixture(True)
                rows[0]["swap_class_id"] = value
                build(rows)

    def test_mixed_index(self):
        with self.assertRaises(ValueError):
            build([fixture(True)[0], fixture(False)[1]])

    def test_conflicting_paths(self):
        rows = fixture(True)
        rows[1]["hard_neg_empty_scene"] = rows[0]["positive"]
        with self.assertRaises(ValueError):
            build(rows)

    def test_oracle_uses_swap_identity(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(recall, "DATA", Path(tmp)):
            index = Path(tmp) / "splits" / "scenes_val_index.json"
            index.parent.mkdir()
            index.write_text(json.dumps({"records": fixture(True)}))
            data = recall.load_scenes()
            q, g = recall.make_embeddings("scenes", "oracle", *data)
            self.assertAlmostEqual(recall.map_at_all(q, g, data[1]), 1.0)
            self.assertAlmostEqual(recall.recall_at_k(q, g, data[1])[1], 0.5)
            np.testing.assert_allclose(g[data[1][0][0]], g[data[1][0][1]])

    def test_invalid_scores(self):
        for score in (recall.recall_at_k, recall.map_at_all):
            for bad in (0., np.nan, np.inf):
                with self.assertRaises(ValueError):
                    score(np.array([[bad]]), np.ones((1, 1)), [[0]])
            for labels in ([], [[]], [[0, 0]], [[1]]):
                with self.assertRaises(ValueError):
                    score(np.ones((1, 1)), np.ones((1, 1)), labels)

    def test_percentiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.json"
            for times, median, p90 in [([4, 2, 3, 1], 2.5, 3.7), ([2], 2, 2),
                                       (list(range(1, 101)), 50.5, 90.1)]:
                path.write_text(json.dumps({"execution_summary": {
                    "estimated_inference_time": 1, "all_inference_times": times}}))
                m = summarize(path, 5)["measured_inference_us"]
                self.assertEqual(m["median"], median)
                self.assertAlmostEqual(m["p90"], p90)


if __name__ == "__main__":
    unittest.main()
