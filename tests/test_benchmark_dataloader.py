"""Offline checks for the end-to-end DataLoader benchmark manifest and reporting."""

import json
import sys
import tempfile
from pathlib import Path
import unittest

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from nano_pi0.benchmarking import dataloader
from scripts import benchmark_dataloader


class DataloaderManifestTest(unittest.TestCase):
    def test_manifest_expands_all_valid_triples_without_zero_worker_persistence(self):
        config = dataloader.load_dataloader_config()
        cases = config["cases"]
        self.assertEqual(len(cases), 14)
        triples = {
            (case["num_workers"], case["pin_memory"], case["persistent_workers"])
            for case in cases
        }
        for workers in (0, 2, 4, 8):
            for pin in (False, True):
                for persist in (False, True):
                    expected = not (workers == 0 and persist)
                    self.assertEqual(
                        (workers, pin, persist) in triples,
                        expected,
                        (workers, pin, persist),
                    )
        self.assertNotIn((0, False, True), triples)
        self.assertNotIn((0, True, True), triples)
        self.assertEqual(len({case["id"] for case in cases}), len(cases))
        self.assertTrue(all(case["seed"] == 42 for case in cases))

    def test_workload_uses_local_logging_only(self):
        """Keep external tracking out of the timed cases."""
        workload = dataloader.load_dataloader_config()["workload_config"]
        self.assertTrue(workload["tensorboard"]["enabled"])
        self.assertFalse(workload["wandb"]["enabled"])

    def test_schedule_order_is_deterministic_and_seeded(self):
        first = dataloader.load_dataloader_config()["cases"]
        second = dataloader.load_dataloader_config()["cases"]
        self.assertEqual(first, second)
        other = dataloader.scheduled_cases(
            worker_counts=[0, 2, 4, 8],
            pin_memory_options=[False, True],
            persistent_worker_options=[False, True],
            schedule_seed=7,
            seed=42,
        )
        self.assertEqual(
            {case["id"] for case in first},
            {case["id"] for case in other},
        )
        self.assertNotEqual([case["id"] for case in first], [case["id"] for case in other])

    def test_completed_records_require_exact_scheduled_ids_and_status(self):
        config = dataloader.load_dataloader_config()
        records = [{"id": case["id"], "status": "complete"} for case in config["cases"]]
        validated = dataloader.validate_completed_records(records=records, config=config)
        self.assertEqual(set(validated), set(dataloader.expected_case_ids(config=config)))
        with self.assertRaises(ValueError):
            dataloader.validate_completed_records(records=records[:-1], config=config)
        for record in records:
            if record["id"] == records[0]["id"]:
                record["status"] = "failed"
        with self.assertRaises(ValueError):
            dataloader.validate_completed_records(records=records, config=config)

    def test_manifest_rejects_workload_digest_drift(self):
        raw = dataloader.CONFIG_PATH.read_text()
        digest = dataloader.load_dataloader_config()["workload_sha256"]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "benchmark-dataloader.yaml"
            path.write_text(raw.replace(digest, "0" * 64))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                dataloader.load_dataloader_config(path=path)

    def test_offline_analysis_and_report_do_not_require_gpu(self):
        config = dataloader.load_dataloader_config()
        records = []
        for index, case in enumerate(config["cases"]):
            records.append({
                "id": case["id"],
                "status": "complete",
                "triple": {
                    "num_workers": case["num_workers"],
                    "pin_memory": case["pin_memory"],
                    "persistent_workers": case["persistent_workers"],
                },
                "total_wall_s": 100.0 + index,
                "training_only_s": 80.0 + index,
                "samples_per_s": 1000.0 + index,
                "validation_s": 5.0,
                "checkpoint_s": 2.0,
                "rollout_s": 10.0,
                "rollout_simulator_steps": 1200,
                "peak_host_memory_mib": 4096.0,
                "epochs_crossed": 2,
            })
        analysis = benchmark_dataloader._analysis(
            records=records,
            config=config,
            protocol={"run_name": "offline-test"},
        )
        self.assertEqual(analysis["complete_cases"], 14)
        self.assertEqual(len(analysis["ranking"]), 14)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "report.html"
            benchmark_dataloader._write_report(
                path=path,
                analysis=analysis,
                config=config,
                protocol={"run_name": "offline-test", "commit": "a" * 40},
            )
            text = path.read_text()
            self.assertIn("offline-test", text)
            self.assertIn("w04-pin1-persist1", text)
            self.assertNotIn("Traceback", text)


if __name__ == "__main__":
    unittest.main()
