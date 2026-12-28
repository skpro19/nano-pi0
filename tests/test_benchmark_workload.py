"""Offline tests for the shared benchmark workload helpers."""

from contextlib import contextmanager, nullcontext
import json
import unittest
from unittest.mock import Mock, patch

from nano_pi0.benchmarking import workload
from nano_pi0.training.rollout import _trial_seed


def _config():
    return {
        "num_steps": 800,
        "seed": 42,
        "dataset": {
            "root": "datasets/libero_spatial",
            "tasks": ["task_b", "task_a"],
        },
        "validation": {"enabled": True, "fraction": 0.1, "every_n_steps": 200},
        "rollout": {
            "enabled": True,
            "every_n_steps": 200,
            "trials_per_task": 3,
            "seed": 7,
        },
        "checkpoint": {
            "enabled": True,
            "save_dir": "outputs/checkpoints",
            "save_every_n_steps": 200,
            "save_best": True,
        },
        "log_every_n_steps": 10,
        "tensorboard": {"enabled": False, "log_dir": "outputs/tensorboard"},
        "wandb": {"enabled": True, "project": "nano-pi0"},
    }


class WorkloadTests(unittest.TestCase):
    def test_load_workload_derives_jobs_in_training_order(self):
        config = _config()
        split = {
            "train": [["task_a", "demo_1"], ["task_b", "demo_1"]],
            # Duplicate frame keys collapse to one distinct held-out episode.
            "validation": [
                ["task_a", "demo_2"], ["task_b", "demo_0"],
                ["task_a", "demo_2"], ["task_a", "demo_0"],
            ],
            "fingerprint": "abc",
        }
        state = {"config": config, "episode_split": split}
        policy = {"model": object()}

        with (
            patch.object(workload, "read_checkpoint", return_value=state) as read,
            patch.object(workload.inference, "load_policy", return_value=policy) as load,
        ):
            result_config, result_policy, jobs = workload.load_workload(
                checkpoint="outputs/checkpoints/run/latest.pt"
            )

        self.assertIs(result_config, config)
        self.assertIs(result_policy, policy)
        read.assert_called_once_with(workload.Path("outputs/checkpoints/run/latest.pt"))
        load.assert_called_once_with(ckpt_path=workload.Path("outputs/checkpoints/run/latest.pt"))
        self.assertEqual(len(jobs), 6)
        self.assertEqual([job["task"] for job in jobs],
                         ["task_b", "task_b", "task_b", "task_a", "task_a", "task_a"])
        expected_pairs = {
            "task_b": [("demo_0", 0), ("demo_0", 1), ("demo_0", 2)],
            "task_a": [("demo_2", 0), ("demo_0", 0), ("demo_2", 1)],
        }
        for job in jobs:
            episode, repeat = expected_pairs[job["task"]].pop(0)
            self.assertEqual(job["episode"], episode)
            self.assertEqual(job["repeat"], repeat)
            self.assertEqual(
                job["demo_file"],
                str(workload.dataset_paths(config["dataset"])[job["task"]]),
            )
            self.assertIsInstance(job["demo_file"], str)
            self.assertEqual(
                job["env_seed"],
                _trial_seed(base_seed=7, task=job["task"], episode=episode,
                            repeat=0, stream="env"),
            )
            self.assertEqual(
                job["policy_seed"],
                _trial_seed(base_seed=7, task=job["task"], episode=episode,
                            repeat=repeat, stream="policy"),
            )
            self.assertEqual(set(job),
                             {"task", "demo_file", "episode", "env_seed", "policy_seed", "repeat"})

    def test_load_workload_rejects_missing_held_out_task(self):
        config = _config()
        state = {
            "config": config,
            "episode_split": {"train": [], "validation": [["task_a", "demo_0"]],
                              "fingerprint": "abc"},
        }
        with (
            patch.object(workload, "read_checkpoint", return_value=state),
            patch.object(workload.inference, "load_policy", return_value={}),
            self.assertRaisesRegex(ValueError, "task_b"),
        ):
            workload.load_workload(checkpoint="latest.pt")

    def test_train_interval_handshakes_isolates_and_reports(self):
        original = _config()
        events = []

        ready = Mock()
        ready.set.side_effect = lambda: events.append("ready")
        start = Mock()
        start.wait.side_effect = lambda *, timeout: events.append(("wait", timeout)) or True

        @contextmanager
        def writer(**kwargs):
            self.assertEqual(kwargs["run_id"], "test-run")
            yield nullcontext()

        def validate(**kwargs):
            events.append("validate")
            return 0.25

        def run_training(*, config, device):
            self.assertEqual(device, workload.torch.device("cuda"))
            self.assertEqual(config["num_steps"], 200)
            self.assertFalse(config["rollout"]["enabled"])
            self.assertTrue(config["validation"]["enabled"])
            self.assertEqual(config["validation"]["every_n_steps"], 200)
            self.assertTrue(config["checkpoint"]["enabled"])
            self.assertTrue(config["tensorboard"]["enabled"])
            self.assertFalse(config["wandb"]["enabled"])
            self.assertEqual(config["log_every_n_steps"], original["log_every_n_steps"])
            self.assertTrue(config["checkpoint"]["save_dir"].startswith("outputs/experiments/"))
            self.assertTrue(config["tensorboard"]["log_dir"].startswith("outputs/experiments/"))
            self.assertNotEqual(config["checkpoint"]["save_dir"], original["checkpoint"]["save_dir"])
            self.assertNotEqual(config["tensorboard"]["log_dir"], original["tensorboard"]["log_dir"])
            with workload.train.tensorboard_writer(settings=config["tensorboard"],
                                                   has_validation=True, run_id="test-run"):
                workload.train.validate(model=None, normalizer=None, dataloader=None,
                                        device=None, seed=42)
                workload.train.train_step()

        with (
            patch.object(workload.train, "run_training", run_training),
            patch.object(workload.train, "tensorboard_writer", writer),
            patch.object(workload.train, "validate", validate),
            patch.object(workload.train, "train_step", lambda: ("loss", 1, 1)),
            patch.object(workload, "perf_counter", side_effect=[100.0, 112.5]),
        ):
            metrics = workload.train_interval(config=original, ready=ready, start=start)

        self.assertEqual(events, ["ready", ("wait", 1800), "validate"])
        ready.set.assert_called_once_with()
        start.wait.assert_called_once_with(timeout=1800)
        self.assertEqual(metrics["train_start"], 100.0)
        self.assertEqual(metrics["train_end"], 112.5)
        self.assertEqual(metrics["train_s"], 12.5)
        self.assertEqual(metrics["steps"], 1)
        self.assertEqual(metrics["train_steps"], 1)
        self.assertEqual(metrics["validation"], 0.25)
        self.assertEqual(metrics["validations"], [0.25])
        json.dumps(metrics, allow_nan=False)
        # Caller configuration is never mutated.
        self.assertEqual(original, _config())

    def test_train_interval_times_out_before_training(self):
        ready = Mock()
        start = Mock()
        start.wait.return_value = False

        @contextmanager
        def writer(**kwargs):
            yield nullcontext()

        def run_training(*, config, device):
            with workload.train.tensorboard_writer(settings=config["tensorboard"],
                                                   has_validation=True, run_id="test-run"):
                pass

        with (
            patch.object(workload.train, "run_training", run_training),
            patch.object(workload.train, "tensorboard_writer", writer),
            self.assertRaisesRegex(TimeoutError, "start"),
        ):
            workload.train_interval(config=_config(), ready=ready, start=start)
        ready.set.assert_called_once_with()
        start.wait.assert_called_once_with(timeout=1800)
