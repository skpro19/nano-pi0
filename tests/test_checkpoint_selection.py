"""Rollout-only checkpoint selection, reporting and verified publishing coverage."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from nano_pi0.checkpoint_selection import (
    publish_selected_checkpoint,
    select_checkpoint,
)
from scripts.select_checkpoint import main, parse_args


def _record(*, path: str, step: int, success_rate: float, task_a=1.0, sha256=None):
    return {
        "checkpoint": path,
        "filename": Path(path).name,
        "checkpoint_run_id": "train-run",
        "step": step,
        "sha256": sha256 or ("a" * 60 + f"{step:04d}"),
        "protocol": {"trials_per_task": 2, "seed": 42},
        "trials_file": f"checkpoints/step-{step}.json",
        "summary": {
            "overall": {"successes": int(success_rate * 4), "trials": 4, "success_rate": success_rate},
            "per_task": {
                "task_a": {"successes": int(task_a * 2), "trials": 2, "success_rate": task_a},
                "task_b": {
                    "successes": int((success_rate * 4) - (task_a * 2)),
                    "trials": 2,
                    "success_rate": (success_rate * 4 - task_a * 2) / 2,
                },
            },
        },
    }


def _results(*records):
    return {
        "run_id": "eval-1",
        "protocol": {"trials_per_task": 2, "seed": 42},
        "checkpoints": list(records),
    }


class CheckpointSelectionTests(unittest.TestCase):
    def test_rollout_success_only_selects_highest_and_breaks_ties_by_earliest_step(self):
        results = _results(
            _record(path="/tmp/step_10.pt", step=10, success_rate=0.50, task_a=1.0),
            _record(path="/tmp/step_30.pt", step=30, success_rate=0.75, task_a=1.0),
            _record(path="/tmp/step_20.pt", step=20, success_rate=0.75, task_a=0.5),
        )
        selection = select_checkpoint(results=results)
        self.assertEqual(selection["selected"]["step"], 20)
        self.assertEqual(selection["selected"]["overall"]["success_rate"], 0.75)
        self.assertEqual(selection["selected"]["per_task"]["task_a"]["success_rate"], 0.5)
        self.assertEqual(selection["criteria"]["metric"], "overall_rollout_success_rate")
        self.assertEqual(
            [(row["rank"], row["step"], row["selected"]) for row in selection["ranking"]],
            [(1, 20, True), (2, 30, False), (3, 10, False)],
        )
        for row in selection["ranking"]:
            self.assertIn("overall", row)
            self.assertEqual(set(row["per_task"]), {"task_a", "task_b"})

    def test_mismatched_protocol_or_tasks_rejected(self):
        other_protocol = _record(path="/tmp/b.pt", step=20, success_rate=0.75)
        other_protocol["protocol"] = {"trials_per_task": 2, "seed": 99}
        with self.assertRaisesRegex(ValueError, "protocol"):
            select_checkpoint(results=_results(
                _record(path="/tmp/a.pt", step=10, success_rate=0.5),
                other_protocol,
            ))

        other_tasks = _record(path="/tmp/c.pt", step=20, success_rate=0.75)
        other_tasks["summary"]["per_task"] = {
            "task_c": {"successes": 2, "trials": 2, "success_rate": 1.0},
        }
        with self.assertRaisesRegex(ValueError, "same task set"):
            select_checkpoint(results=_results(
                _record(path="/tmp/a.pt", step=10, success_rate=0.5),
                other_tasks,
            ))

    def test_publish_copies_and_verifies_selected_checkpoint(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "step_20.pt"
            source.write_bytes(b"selected-checkpoint-bytes")
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            results = _results(
                _record(path=str(source), step=20, success_rate=0.75, sha256=digest)
            )
            selection = select_checkpoint(results=results)
            published = publish_selected_checkpoint(
                selection=selection,
                destination=root / "published/selected.pt",
            )
            self.assertEqual(published.read_bytes(), source.read_bytes())

            source.write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "checksum"):
                publish_selected_checkpoint(
                    selection=selection,
                    destination=root / "published/other.pt",
                )
            self.assertFalse((root / "published/other.pt").exists())

    def test_cli_writes_selection_report_and_publishes_checkpoint(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            evaluation_dir = root / "evaluation"
            evaluation_dir.mkdir()
            source = root / "step_10.pt"
            source.write_bytes(b"checkpoint")
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            results = _results(
                _record(path=str(source), step=10, success_rate=0.5, sha256=digest)
            )
            (evaluation_dir / "results.json").write_text(json.dumps(results), encoding="utf-8")
            report = root / "selection.json"
            published = root / "selected.pt"
            main(argv=[
                "--evaluation-dir", str(evaluation_dir),
                "--output", str(report),
                "--publish", str(published),
            ])
            selection = json.loads(report.read_text(encoding="utf-8"))
            self.assertEqual(selection["selected"]["step"], 10)
            self.assertEqual(published.read_bytes(), source.read_bytes())

    def test_cli_parse_args(self):
        args = parse_args(argv=[
            "--evaluation-dir", "outputs/evaluations/eval-1",
            "--output", "selection.json",
            "--publish", "selected.pt",
        ])
        self.assertEqual(args.evaluation_dir, Path("outputs/evaluations/eval-1"))
        self.assertEqual(args.output, Path("selection.json"))
        self.assertEqual(args.publish, Path("selected.pt"))


if __name__ == "__main__":
    unittest.main()
