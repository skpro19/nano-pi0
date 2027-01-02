"""Regression tests for training configuration and TensorBoard reporting."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from nano_pi0.training.config import PROJECT_ROOT, dataset_paths, load_config
from nano_pi0.training.logging import log_epoch, log_step, tensorboard_writer


def make_settings(**overrides):
    """Return a complete YAML-ready config for tests."""
    settings = {
        "batch_size": 2,
        "num_steps": 1,
        "learning_rate": 0.001,
        "seed": 42,
        "dataset": {"root": "datasets/example", "tasks": ["pick_up_bowl"]},
        "model": {
            "action_chunk_size": 8,
            "action_expert": {"d_model": 96, "nhead": 6, "num_layers": 3},
        },
        "vlm": {"revision": "snapshot"},
        "vlm_feature_cache": {
            "enabled": False,
            "directory": "outputs/features",
            "shard_rows": 4096,
            "gpu_resident": True,
        },
        "num_workers": 0,
        "persistent_workers": False,
        "shuffle": True,
        "pin_memory": False,
        "drop_last": False,
        "validation": {
            "enabled": True,
            "fraction": 0.1,
            "every_n_steps": 1,
        },
        "rollout": {
            "enabled": False,
            "num_evaluations": 2,
            "reuse_vlm": False,
            "trials_per_task": 2,
            "num_envs": 4,
            "batch_size": 4,
            "execute_action_steps": 1,
            "num_action_steps": 2,
            "max_env_steps": 10,
            "seed": 42,
        },
        "checkpoint": {
            "enabled": True,
            "save_dir": "outputs/checkpoints",
            "save_every_n_steps": 1,
        },
        "log_every_n_steps": 1,
        "tensorboard": {"enabled": False, "log_dir": "outputs/tensorboard"},
        "wandb": {"enabled": True, "project": "nano-pi0", "group": "v0-baseline"},
    }
    settings.update(overrides)
    return settings


class ConfigTests(unittest.TestCase):
    def load_mapping(self, settings):
        """Load YAML that is independent of the user's current config."""
        with TemporaryDirectory() as directory:
            path = Path(directory) / "train.yaml"
            path.write_text(yaml.safe_dump(settings))
            return load_config(path=path)

    def load_settings(self, **overrides):
        """Load a complete config with optional top-level overrides."""
        return self.load_mapping(make_settings(**overrides))

    def test_complete_config_is_loaded_without_defaults(self):
        """Every value in the YAML should be returned unchanged."""
        config = self.load_settings()

        self.assertEqual(config["batch_size"], 2)
        self.assertEqual(config["seed"], 42)
        self.assertEqual(config["model"], make_settings()["model"])
        self.assertTrue(config["validation"]["enabled"])
        self.assertNotIn("seed", config["validation"])
        self.assertEqual(config["log_every_n_steps"], 1)
        self.assertFalse(config["tensorboard"]["enabled"])
        self.assertEqual(config["tensorboard"]["log_dir"], "outputs/tensorboard")
        self.assertEqual(config["wandb"], {"enabled": True, "project": "nano-pi0", "group": "v0-baseline"})

    def test_training_and_benchmark_logging_defaults(self):
        """Keep benchmark logging local and preserve each workload's reporting interval."""
        for filename, interval in (
            ("train.yaml", 10),
            ("vast-train.yaml", 10),
            ("vast-train-single-task.yaml", 1),
            ("benchmark-followup.yaml", 1),
            ("benchmark-rollouts.yaml", 10),
        ):
            with self.subTest(filename=filename):
                config = load_config(path=PROJECT_ROOT / "configs" / filename)
                benchmark = filename.startswith("benchmark-")
                self.assertEqual(config["log_every_n_steps"], interval)
                self.assertEqual(config["tensorboard"]["enabled"], benchmark)
                self.assertEqual(
                    config["wandb"],
                    {
                        "enabled": not benchmark,
                        "project": "nano-pi0",
                        "group": "benchmark" if benchmark else "v0-baseline",
                    },
                )

    def test_missing_required_keys_fail(self):
        """Both top-level and nested required settings must be present."""
        for key in ("batch_size", "dataset", "model", "log_every_n_steps", "tensorboard", "wandb"):
            settings = make_settings()
            del settings[key]
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                self.load_mapping(settings)

        for section, key in (
            ("dataset", "root"),
            ("dataset", "tasks"),
            ("model", "action_chunk_size"),
            ("model", "action_expert"),
            ("vlm", "revision"),
            ("vlm_feature_cache", "enabled"),
            ("vlm_feature_cache", "directory"),
            ("vlm_feature_cache", "shard_rows"),
            ("vlm_feature_cache", "gpu_resident"),
            ("validation", "fraction"),
            ("rollout", "seed"),
            ("rollout", "num_evaluations"),
            ("rollout", "reuse_vlm"),
            ("rollout", "trials_per_task"),
            ("rollout", "num_action_steps"),
            ("rollout", "num_envs"),
            ("rollout", "batch_size"),
            ("checkpoint", "save_dir"),
            ("tensorboard", "enabled"),
            ("tensorboard", "log_dir"),
            ("wandb", "enabled"),
            ("wandb", "project"),
            ("wandb", "group"),
        ):
            settings = make_settings()
            del settings[section][key]
            with self.subTest(section=section, key=key):
                with self.assertRaisesRegex(ValueError, key):
                    self.load_mapping(settings)

        for key in ("d_model", "nhead", "num_layers"):
            settings = make_settings()
            del settings["model"]["action_expert"][key]
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                self.load_mapping(settings)

    def test_dataset_paths_use_project_or_absolute_root(self):
        """Resolve every task's demo path without requiring the files to exist."""
        settings = self.load_settings()["dataset"]
        self.assertEqual(
            dataset_paths(settings),
            {"pick_up_bowl": PROJECT_ROOT / "datasets/example/pick_up_bowl_demo.hdf5"},
        )
        settings = self.load_settings(
            dataset={"root": "datasets/example", "tasks": ["pick_up_bowl", "place_plate"]}
        )["dataset"]
        self.assertEqual(
            dataset_paths(settings),
            {
                "pick_up_bowl": PROJECT_ROOT / "datasets/example/pick_up_bowl_demo.hdf5",
                "place_plate": PROJECT_ROOT / "datasets/example/place_plate_demo.hdf5",
            },
        )
        with TemporaryDirectory() as directory:
            settings = self.load_settings(dataset={"root": directory, "tasks": ["place_plate"]})
            self.assertEqual(
                dataset_paths(settings["dataset"]),
                {"place_plate": Path(directory) / "place_plate_demo.hdf5"},
            )

    def test_invalid_dataset_settings_fail(self):
        """Require bare unique task names and a nonempty dataset root."""
        for root in (None, 42, "", "  "):
            with self.subTest(root=root), self.assertRaisesRegex(ValueError, "dataset.root"):
                self.load_settings(dataset={"root": root, "tasks": ["task"]})
        for tasks in (
            None, "task", [], [None], [""], ["  "],
            ["task", "task"], ["one", "two", "one"],
            ["../task"], ["suite/task"], [r"suite\task"], ["task_demo.hdf5"], ["task.txt"],
        ):
            with self.subTest(tasks=tasks), self.assertRaisesRegex(ValueError, "dataset.tasks"):
                self.load_settings(dataset={"root": "datasets", "tasks": tasks})

    def test_retired_and_unknown_keys_fail(self):
        """Removed settings like checkpoint.resume_from must fail loudly."""
        settings = make_settings()
        settings["checkpoint"]["resume_from"] = "outputs/checkpoints/old/latest.pt"
        with self.assertRaisesRegex(ValueError, "resume_from"):
            self.load_mapping(settings)

        settings = make_settings()
        settings["checkpoint"]["save_best"] = True
        with self.assertRaisesRegex(ValueError, "save_best"):
            self.load_mapping(settings)

        for key, value in (("num_episodes", 10), ("width", 4), ("every_n_steps", 2)):
            settings = make_settings()
            settings["rollout"][key] = value
            with self.subTest(section="rollout", key=key), self.assertRaisesRegex(ValueError, key):
                self.load_mapping(settings)

        for section in ("tensorboard", "wandb"):
            settings = make_settings()
            settings[section]["log_every_n_steps"] = 1
            with self.subTest(section=section), self.assertRaisesRegex(ValueError, "log_every_n_steps"):
                self.load_mapping(settings)

        settings = make_settings()
        settings["dataset"]["extra"] = "value"
        with self.assertRaisesRegex(ValueError, "extra"):
            self.load_mapping(settings)

    def test_invalid_model_settings_fail(self):
        """Model dimensions must be positive integers compatible with embeddings and attention."""
        with self.assertRaisesRegex(ValueError, "model.action_expert"):
            self.load_settings(model={"action_chunk_size": 8, "action_expert": []})
        for key in ("action_chunk_size", "d_model", "nhead", "num_layers"):
            for value in (True, 0, -1, 2.5):
                model = make_settings()["model"]
                section = model if key == "action_chunk_size" else model["action_expert"]
                section[key] = value
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                    self.load_settings(model=model)

        for width, heads, message in ((99, 3, "even"), (96, 5, "divisible")):
            model = make_settings()["model"]
            model["action_expert"].update(d_model=width, nhead=heads)
            with self.subTest(width=width), self.assertRaisesRegex(ValueError, message):
                self.load_settings(model=model)

    def test_invalid_feature_cache_settings_fail(self):
        """Feature cache flags, paths and shard sizes must be explicit and valid."""
        for key, value in (
            ("enabled", 1),
            ("enabled", "false"),
            ("directory", None),
            ("directory", ""),
            ("directory", "  "),
            ("shard_rows", 0),
            ("shard_rows", -1),
            ("shard_rows", True),
            ("shard_rows", 1.5),
            ("gpu_resident", 1),
            ("gpu_resident", "true"),
        ):
            features = {**make_settings()["vlm_feature_cache"], key: value}
            with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                self.load_settings(vlm_feature_cache=features)

    def test_rollouts_require_checkpoint_production(self):
        """Reject a schedule that could not provide a final snapshot to score."""
        settings = make_settings()
        settings["rollout"]["enabled"] = True
        settings["checkpoint"]["enabled"] = False
        with self.assertRaisesRegex(ValueError, "checkpoint.enabled"):
            self.load_mapping(settings)

    def test_rollout_steps_are_bounded_by_configured_chunk_size(self):
        """The chunk limit is inclusive and applies even when rollout is disabled."""
        settings = make_settings()
        settings["rollout"]["execute_action_steps"] = settings["model"]["action_chunk_size"]
        self.assertEqual(self.load_mapping(settings), settings)
        settings["rollout"]["execute_action_steps"] += 1
        with self.assertRaisesRegex(ValueError, "rollout.execute_action_steps"):
            self.load_mapping(settings)

    def test_invalid_settings_fail_before_training(self):
        """Reject invalid numeric ranges, worker combinations and ambiguous flags."""
        for key, value in [
            ("batch_size", True), ("batch_size", 0), ("num_steps", -1),
            ("log_every_n_steps", 0), ("log_every_n_steps", True), ("log_every_n_steps", 1.5),
            ("wandb", None),
            ("learning_rate", 0), ("learning_rate", float("nan")),
            ("learning_rate", float("inf")), ("learning_rate", False),
            ("seed", True), ("seed", "42"),
            ("num_workers", -1), ("num_workers", 1.5), ("persistent_workers", True),
            ("shuffle", "false"), ("pin_memory", 1), ("drop_last", None),
            ("model", None), ("validation", []), ("tensorboard", "disabled"), ("vlm", "snapshot"),
        ]:
            with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                self.load_settings(**{key: value})

        for key, value in [
            ("enabled", 1), ("save_every_n_steps", 0),
            ("save_every_n_steps", True), ("save_dir", ""),
        ]:
            checkpoint = {**make_settings()["checkpoint"], key: value}
            with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                self.load_settings(checkpoint=checkpoint)

        for value in ("", None, 3):
            vlm = {"revision": value}
            with self.subTest(section="vlm", revision=value), self.assertRaisesRegex(ValueError, "vlm.revision"):
                self.load_settings(vlm=vlm)

        base_validation = make_settings()["validation"]
        base_tensorboard = make_settings()["tensorboard"]
        for key, value in [
            ("enabled", "false"), ("fraction", 0), ("fraction", 1),
            ("fraction", True), ("fraction", float("nan")),
            ("every_n_steps", 0), ("seed", 42),
        ]:
            validation = {**base_validation, key: value}
            with self.subTest(section="validation", key=key, value=value):
                with self.assertRaisesRegex(ValueError, key):
                    self.load_settings(validation=validation)

        for key, value in [
            ("enabled", 1), ("log_dir", None), ("log_dir", ""), ("log_dir", "  "),
        ]:
            tensorboard = {**base_tensorboard, key: value}
            with self.subTest(section="tensorboard", key=key, value=value):
                with self.assertRaisesRegex(ValueError, key):
                    self.load_settings(tensorboard=tensorboard)

        for key, value in [
            ("enabled", 1), ("enabled", "false"), ("project", None), ("project", ""), ("project", "  "),
            ("group", None), ("group", ""), ("group", "  "), ("name", 123),
        ]:
            wandb = {"enabled": False, "project": "nano-pi0", "group": "v0-baseline", key: value}
            with self.subTest(section="wandb", key=key, value=value):
                with self.assertRaisesRegex(ValueError, f"wandb.{key}"):
                    self.load_settings(wandb=wandb)

        for value in (None, "", "  ", "v0-baseline__d128"):
            wandb = {"enabled": False, "project": "nano-pi0", "group": "v0-baseline", "name": value}
            with self.subTest(section="wandb", name=value):
                self.assertEqual(self.load_settings(wandb=wandb)["wandb"]["name"], value)

        base_rollout = make_settings()["rollout"]
        for key, value in [
            ("enabled", 1), ("trials_per_task", 0),
            ("num_evaluations", 0), ("num_evaluations", True), ("num_evaluations", 1.5),
            ("reuse_vlm", 1), ("reuse_vlm", "false"),
            ("trials_per_task", True), ("max_env_steps", -1), ("seed", "42"),
            ("num_action_steps", 0), ("num_action_steps", True),
            ("num_action_steps", 1.5),
            ("num_envs", 0), ("num_envs", -1), ("num_envs", 2.5), ("num_envs", True),
            ("batch_size", 0), ("batch_size", True),
        ]:
            rollout = {**base_rollout, key: value}
            with self.subTest(section="rollout", key=key, value=value):
                with self.assertRaisesRegex(ValueError, key):
                    self.load_settings(rollout=rollout)

        rollout = {**base_rollout, "num_envs": 4, "batch_size": 5}
        with self.assertRaisesRegex(ValueError, "rollout.batch_size"):
            self.load_settings(rollout=rollout)


class LoggingTests(unittest.TestCase):
    def test_tensorboard_event_steps(self):
        """Read back real events and ensure skipped validation produces no stale point."""
        with TemporaryDirectory() as directory:
            settings = {"enabled": True, "log_dir": directory}
            with tensorboard_writer(settings=settings, has_validation=True, run_id="test") as writer:
                log_step(writer=writer, step=3, loss=1.0, grad_norm=2.0)
                log_epoch(writer=writer, epoch=1, train_loss=1.0, val_loss=0.0)
                log_epoch(writer=writer, epoch=2, train_loss=0.9, val_loss=None)

            run, = Path(directory).iterdir()
            events = EventAccumulator(str(run / "train")).Reload()
            val = EventAccumulator(str(run / "val")).Reload()
            self.assertCountEqual(events.Tags()["scalars"], ["train/loss", "train/grad_norm", "epoch/loss"])
            for tag in ("train/loss", "train/grad_norm"):
                self.assertEqual([event.step for event in events.Scalars(tag)], [3])
            self.assertEqual([event.step for event in events.Scalars("epoch/loss")], [1, 2])
            self.assertEqual(val.Tags()["scalars"], ["epoch/loss"])
            self.assertEqual([event.step for event in val.Scalars("epoch/loss")], [1])

    def test_train_only_logging(self):
        """Training without validation creates only the train run."""
        with TemporaryDirectory() as directory:
            settings = {"enabled": True, "log_dir": directory}
            with tensorboard_writer(settings=settings, has_validation=False, run_id="test") as writer:
                log_epoch(writer=writer, epoch=1, train_loss=1.0, val_loss=None)
                writer.flush()
            run = Path(directory) / "test"
            self.assertEqual(list(run.iterdir()), [run / "train"])

    def test_disabled_logging_creates_no_run(self):
        """A disabled writer must not create an event directory."""
        with TemporaryDirectory() as directory:
            settings = {"enabled": False, "log_dir": directory}
            with tensorboard_writer(settings=settings, has_validation=False, run_id="test") as writer:
                self.assertIsNone(writer)
                log_epoch(writer=writer, epoch=1, train_loss=1.0, val_loss=None)
            self.assertEqual(list(Path(directory).iterdir()), [])
