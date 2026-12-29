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

    def test_retry_preserves_failure_locally_and_redacts_ids(self):
        from e4_profile import compile_options, prepare_compile
        path = self.exp/"query_jobs.json"
        successful = e4.read(path)
        job = {k:v for k,v in successful.items() if not k.startswith("profile")}
        job.update(source="private-source", compile_success=False, compile="previous-private-id")
        options = compile_options(self.key, "query")
        self.assertEqual(options, "--truncate_64bit_tensors")
        self.assertEqual(compile_options("siglip_b16","query"), "")
        self.assertEqual(compile_options(self.key,"gallery"), "")
        with self.assertRaises(ValueError):
            prepare_compile(job, options, False)
        with self.assertRaises(ValueError):
            prepare_compile(successful, options, True)
        prepare_compile(job, options, True)
        self.assertNotIn("compile", job)
        self.assertEqual(job["source"], "private-source")
        job.update(successful)
        prepare_compile(job, options, True)
        e4.write(path, job)
        e4.build(self.key, "pre224", True)
        public = self.base/"reports"/"e4_ventuno"/self.run.name/"profile.json"
        self.assertEqual(e4.read(public)["query"]["compile_options"], options)
        self.assertEqual(len(e4.read(public)["query"]["prior_failed_compiles"]), 1)
        self.assertNotIn("private", public.read_text())
        events = [json.loads(x) for x in (self.run/"events.jsonl").read_text().splitlines()]
        self.assertEqual([e["job_id"] for e in events if not e["success"]], ["previous-private-id"])

    def test_changed_weights(self):
        (self.exp/"gallery.onnx").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            e4.collect(self.run)

    def test_cloud_check_is_read_only_and_detects_mismatch(self):
        import e4_profile as runner
        job = e4.read(self.exp/"gallery_jobs.json")
        job.update(source="source", compile="compile", profile="profile")
        cfg = {"inputs": {"gallery_image": ["tensor(float)", [1, 3, 512, 512]]}}
        stored = e4.read(self.exp/"gallery_profile.json")
        with mock.patch.object(runner, "hub") as api:
            c, p = mock.Mock(), mock.Mock()
            api.get_job.side_effect = {"compile":c, "profile":p}.__getitem__
            c.name = self.run.name + "_gallery"
            p.name = c.name + "_profile"
            c.model.model_id = "source"
            c.options = ""
            c.get_target_model.return_value.model_id = p.model.model_id = "compiled"
            c.device.name = p.device.name = job["device"]
            c.shapes = p.shapes = {"gallery_image": ((1,3,512,512), "float32")}
            c.get_status.return_value.success = p.get_status.return_value.success = True
            p.download_profile.return_value = stored
            self.assertTrue(runner.verify_remote(self.exp, job, cfg))
            p.model.model_id = "wrong"
            with self.assertRaises(ValueError):
                runner.verify_remote(self.exp, job, cfg)
            p.model.model_id = "compiled"
            stored["execution_summary"]["all_inference_times"][0] += 1
            with self.assertRaises(ValueError):
                runner.verify_remote(self.exp, job, cfg)
            api.upload_model.assert_not_called()
            api.submit_compile_job.assert_not_called()
            api.submit_inference_job.assert_not_called()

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
