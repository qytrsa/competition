"""Offline tests with artificial profiles, no models or account required."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main, mock
import json

import e4_report as e4


class E4ReportTests(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.base = Path(folder.name)
        patch = mock.patch.object(e4, "ROOT", self.base)
        patch.start()
        self.addCleanup(patch.stop)
        self.key = "mobileclip2_s0"
        self.run = self.base / "runs" / "e04_mobileclip2_s0_pre224_s0"
        self.exp = self.run / "exports"
        self.exp.mkdir(parents=True)
        index = self.base/"data/splits/scenes_val_index.json"
        index.parent.mkdir(parents=True)
        e4.write(index, {})
        hashes = {}
        for side, samples in (("query", [1000, 2000, 3000]), ("gallery", [700, 900])):
            path = self.exp/(side + ".onnx")
            path.write_bytes(side.encode())
            hashes[side] = e4.sha(path)
            meta = dict(side=side, run_id=self.run.name, onnx_sha256=hashes[side])
            cfg = dict(meta, model_key=self.key, weights_sha256="dummy", embed_dim=512,
                       alpha=.9, external=512, internal=224, resize="bilinear", mean=[0]*3,
                       std=[1]*3, max_abs_error=1e-6)
            jobs = dict(meta, sdk="test", device="Arduino VENTUNO Q")
            for kind in ("compile", "profile"):
                jobs[kind] = "private-id"
                jobs[kind+"_checked"] = "2000-01-01T00:00:00Z"
                jobs[kind+"_version"] = "test"
                jobs[kind+"_success"] = True
            layers = [dict(type="ADD", execution_time=8000, compute_unit="NPU", name="layer")]
            if side == "query":
                layers += [dict(type="CAST", execution_time=0, compute_unit="CPU", name="cast")]
            raw = dict(execution_summary=dict(all_inference_times=samples, estimated_inference_time=1),
                       execution_detail=layers)
            for suffix, data in (("config",cfg), ("jobs",jobs), ("profile",raw)):
                e4.write(self.exp/f"{side}_{suffix}.json", data)
        e4.write(self.run/"eval_onnx.json", dict(label_mode="swap_aware", alpha=.9,
                 onnx_sha256=hashes, scope="test", n_query=1, n_gallery=3,
                 index_sha256=e4.sha(index), map=1., recall_at_1=1., recall_at_5=1., recall_at_10=1.))

    def test_means_not_layer_totals(self):
        e4.build(self.key, "pre224", True)
        metrics = e4.read(self.run/"metrics.json")
        self.assertAlmostEqual(metrics["latency_sum_ms"], 2.8)
        self.assertEqual(metrics["fallback_ops"],
                         [dict(side="query", unit="CPU", op="CAST", count=1)])
        for p in (self.base/"reports").rglob("*.json"):
            self.assertNotIn("private-id", p.read_text())

    def test_incomplete_job(self):
        job = self.exp/"query_jobs.json"
        e4.write(job, dict(e4.read(job), profile_success=False))
        with self.assertRaises(ValueError):
            e4.collect(self.run)

    def test_changed_weights(self):
        (self.exp/"gallery.onnx").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            e4.collect(self.run)

    def test_empty_samples(self):
        raw = self.exp/"query_profile.json"
        bad = e4.read(raw)
        bad["execution_summary"]["all_inference_times"] = []
        e4.write(raw, bad)
        with self.assertRaises(ValueError):
            e4.collect(self.run)

    def test_reject_training_run(self):
        with self.assertRaises(ValueError):
            e4.build(self.key, "lastblock", False)


if __name__ == "__main__":
    main()
