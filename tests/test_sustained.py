"""Test sustained scheduling without model weights, CUDA or LIBERO."""

from contextlib import nullcontext
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from nano_pi0.benchmarking import sustained


def _jobs():
    return [{"task": "task", "episode": str(i), "repeat": 0, "env_seed": i, "policy_seed": 100 + i}
            for i in range(40)]


class _Evaluator:
    """Defer all async reads until training returns, exercising the worst backlog."""

    def __init__(self):
        self.pending = []
        self.replies = []

    def send(self, request):
        self.pending.append(request)

    def poll(self, timeout=0):
        return timeout > 0 and bool(self.pending)

    def recv(self):
        step, path = self.pending.pop(0)
        self.replies.append((step, path, path.read_text()))
        return {"step": step, "started": perf_counter(), "finished": perf_counter(), "trials": _jobs()}


class SustainedTest(unittest.TestCase):
    def run_fake(self, connection, *, steps=range(200, 1201, 200)):
        """Exercise the real save wrapper against atomic replacement of a tiny file."""
        config = {"num_steps": 800, "rollout": {"enabled": True}, "checkpoint": {"save_dir": "baseline"},
                  "validation": {}, "log_every_n_steps": 10,
                  "tensorboard": {"enabled": False, "log_dir": "baseline"},
                  "wandb": {"enabled": True, "project": "nano-pi0", "group": "v0-baseline"}}
        original = copy.deepcopy(config)
        calls = []
        events = []

        def save(run, *, step):
            path = Path(run.settings["save_dir"]) / run.run_id
            path.mkdir(parents=True, exist_ok=True)
            temporary = path / "pending"
            temporary.write_text(f"{len(calls)}:{step}")
            temporary.replace(path / "latest.pt")

        def training(*, config, device):
            calls.append(config)
            self.assertEqual(config["num_steps"], 1200)
            self.assertFalse(config["rollout"]["enabled"])
            self.assertTrue(config["tensorboard"]["enabled"])
            self.assertFalse(config["wandb"]["enabled"])
            self.assertEqual(config["log_every_n_steps"], original["log_every_n_steps"])
            self.assertEqual(config["validation"], {"enabled": True, "every_n_steps": 200})
            self.assertEqual(config["checkpoint"]["save_every_n_steps"], 200)
            for path in (config["checkpoint"]["save_dir"], config["tensorboard"]["log_dir"]):
                self.assertTrue(Path(path).is_relative_to(directory))
            run = SimpleNamespace(run_id="fake", settings=config["checkpoint"])
            for index, step in enumerate(steps, 1):
                sustained.train.CheckpointRun.save_step(run, step=step)
                self.assertEqual(len(connection.pending), index if len(calls) == 1 else 0)

        with (
            TemporaryDirectory() as directory,
            patch.object(sustained, "_evaluator", return_value=nullcontext(connection)) as spawn,
            patch.object(sustained, "sample_resources", side_effect=lambda: nullcontext([{"ram_used_mib": 5}])),
            patch.object(sustained.train, "run_training", training),
            patch.object(sustained.train.CheckpointRun, "save_step", save),
        ):
            result = sustained.run_sustained(config=config, width=8, directory=directory,
                                             record=lambda label, payload: events.append((label, payload)))
            self.assertEqual(spawn.call_count, 2)
            spawn.assert_called_with(8)
            self.assertIs(sustained.train.CheckpointRun.save_step, save)
            self.assertFalse(list(Path(directory).iterdir()))
        self.assertEqual(config, original)
        self.assertNotEqual(calls[0]["checkpoint"], calls[1]["checkpoint"])
        self.assertEqual(len(events), 26)
        json.dumps([result, events], allow_nan=False)
        return result

    def test_queued_then_blocking_with_same_immutable_files(self):
        connection = _Evaluator()
        result = self.run_fake(connection)
        self.assertEqual(connection.replies[:6], connection.replies[6:])
        for step, _, contents in connection.replies:
            self.assertEqual(contents, f"1:{step}")
        self.assertEqual(result["async"]["max_outstanding"], 6)
        self.assertEqual(result["sync"]["max_outstanding"], 1)
        self.assertEqual(result["async"]["max_queue_depth"], 5)
        self.assertEqual(result["sync"]["drain_s"], 0)
        for mode in ("async", "sync"):
            arm = result[mode]
            self.assertEqual(arm["samples"], [{"ram_used_mib": 5}])
            self.assertAlmostEqual(arm["training_s"] + arm["drain_s"], arm["elapsed_s"])
            self.assertEqual([row["step"] for row in arm["checkpoints"]], list(range(200, 1201, 200)))

    def test_invalid_schedule_and_replies(self):
        with self.assertRaisesRegex(RuntimeError, "Incomplete"):
            self.run_fake(_Evaluator(), steps=[200])
        connection = _Evaluator()
        connection.recv = lambda: {"step": 400}
        with self.assertRaisesRegex(RuntimeError, "expected 200"):
            self.run_fake(connection)
        with self.assertRaises(TimeoutError):
            sustained._receive(_Evaluator())
        connection.recv = lambda: {"error": "child failed"}
        connection.pending.append(None)
        with self.assertRaisesRegex(RuntimeError, "child failed"):
            sustained._receive(connection)

    def test_spawned_evaluator_propagates_failure(self):
        with TemporaryDirectory() as directory, self.assertRaisesRegex(RuntimeError, "FileNotFoundError"):
            with sustained._evaluator(2) as connection:
                connection.send((200, Path(directory) / "missing.pt"))
                sustained._receive(connection)

    def test_trial_occupancy_and_seeded_coverage(self):
        """Run the actual parallel scheduler on CPU with immediately finishing slots."""
        jobs = _jobs()
        slots = [Mock() for _ in range(4)]
        for slot in slots:
            slot.recv.side_effect = [("inputs", None), ("done", (True, 1, "success"))] * 10
        settings = {"execute_action_steps": 20, "max_env_steps": 300, "num_action_steps": 10}
        with (
            patch.object(sustained, "read_checkpoint", return_value={"global_step": 200}),
            patch.object(sustained, "load_workload", return_value=({"rollout": settings}, {"device": "cpu"}, jobs)),
            patch.object(sustained.torch.cuda, "synchronize"),
            patch.object(sustained.rollout_parallel, "_predict", return_value=[None] * 4),
            patch.object(sustained.rollout_parallel, "_workers", return_value=nullcontext(slots)) as workers,
        ):
            row = sustained._evaluate(step=200, path="fake", width=4)
            workers.assert_called_once_with(
                4, settings, use_shared_memory=True, use_soft_reset=True
            )
            self.assertEqual(row["successes"], 40)
            self.assertTrue(all(trial["trial_s"] >= 0 for trial in row["trials"]))
            self.assertAlmostEqual(row["load_s"] + row["rollout_s"], row["evaluation_s"])
            jobs[-1] = jobs[0]
            with self.assertRaisesRegex(RuntimeError, "40 distinct"):
                sustained._evaluate(step=200, path="fake", width=4)
            with self.assertRaisesRegex(RuntimeError, "Wrong snapshot"):
                sustained._evaluate(step=400, path="fake", width=4)
