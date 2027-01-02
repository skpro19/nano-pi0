"""Offline checks for the evaluation-only config, entrypoint and backup flow."""

import contextlib
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import torch
import yaml

from nano_pi0.benchmarking import evaluation, inputs, paired, paired_analysis
from scripts import benchmark_evaluation

SCRIPTS = Path(__file__).resolve().parents[1] / ".agents/commands/vast-train/scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import backup
import workflow


def _config():
    return evaluation.load_evaluation_config(path=evaluation.CONFIG_PATH)


def _state(*, config, step=9200, shift=0.0):
    validation = [
        [task, f"demo_{start}"]
        for task in config["dataset"]["tasks"]
        for start in range(5)
    ]
    return {
        "format_version": 18,
        "run_id": config["run_id"],
        "global_step": step,
        "val_loss": 0.47,
        "success_rate": 0.475,
        "best_val_loss": 0.47,
        "best_success_rate": 0.475,
        "best_success_step": step,
        "rollout_pending": False,
        "config": {
            "dataset": config["dataset"],
            "model": config["model"],
            "vlm": config["vlm"],
            "log_every_n_steps": 10,
            "tensorboard": {"enabled": False, "log_dir": "outputs/tensorboard"},
            "wandb": {"enabled": True, "project": "nano-pi0", "group": "benchmark"},
            "rollout": {
                **config["rollout"],
                "enabled": True,
                "num_evaluations": 20,
                "reuse_vlm": False,
                "seed": 42,
            },
            "validation": {"enabled": True, "fraction": 0.1, "every_n_steps": 200},
        },
        "episode_split": {
            "train": [],
            "validation": validation,
            "fingerprint": "split-fingerprint",
        },
        "model_identity": {
            "vlm_id": "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
            "vlm_revision": config["vlm"]["revision"],
            "expert": "ActionExpert",
            "heads": config["model"]["action_expert"]["nhead"],
        },
        "feature_identity": None,
        "action_expert": {
            "decoder.weight": torch.arange(4, dtype=torch.float32).reshape(2, 2) + shift,
            "decoder.bias": torch.ones(2) + shift,
        },
        "optimizer": {"state": {}, "param_groups": [{"lr": 0.001}]},
        "normalizer": {
            "actions_mean": torch.zeros(7),
            "actions_std": torch.ones(7),
            "robot_states_mean": torch.zeros(8),
            "robot_states_std": torch.ones(8),
            "eps": 1e-8,
        },
        "train_metric": {"total": torch.zeros((), dtype=torch.float64), "count": 0},
        "rng_state": {
            "python": (3, (0,) * 625, None),
            "numpy": ("MT19937", torch.zeros(624, dtype=torch.uint32), 0, 0, 0.0),
            "cpu": torch.zeros(16, dtype=torch.uint8),
            "cuda": [],
        },
    }


def _write_checkpoints(*, root, config):
    """Create three hash-pinned checkpoints and update the config pins."""
    entries = {}
    checkpoints = []
    for index, (name, step) in enumerate(
        (("best", 9200), ("best_validation", 9800), ("latest", 10000))
    ):
        filename = f"{name}.pt"
        path = Path(root) / filename
        torch.save(_state(config=config, step=step, shift=float(index)), path)
        entries[name] = path
        checkpoints.append({
            "name": name,
            "filename": filename,
            "step": step,
            "sha256": inputs.file_sha256(path=path),
        })
    updated = dict(config)
    updated["checkpoints"] = checkpoints
    return updated, entries


def _case(*, block, width, jobs, batch_log):
    method = "sequential" if width == 1 else "batched"
    successes = 5 if width == 1 else 4
    trials = []
    for index, job in enumerate(jobs):
        if batch_log is not None:
            batch_log.append({"call": len(batch_log), "batch_size": 1, "job_indices": [index]})
        success = index < successes
        trials.append({
            **job,
            "success": success,
            "steps": 10 if success else 300,
            "exit_reason": "success" if success else "step_limit",
            "first_actions": [[0.0] * 7 for _ in range(20)],
        })
    return {
        "block": block,
        "case": "sequential" if method == "sequential" else "parallel_16",
        "width": width,
        "mode": method,
        "batch_size": 1 if width == 1 else 16,
        "status": "complete",
        "complete": True,
        "error": None,
        "elapsed_s": 1.0,
        "env_steps": sum(trial["steps"] for trial in trials),
        "throughput_steps_per_s": 1.0,
        "successes": successes,
        "success_rate": successes / len(trials),
        "zero_successes": False,
        "trials": trials,
        "resources": {},
        "samples": [],
        "comparison": None,
    }


class EvaluationConfigTests(unittest.TestCase):
    def test_repo_config_pins_the_handoff_checkpoints(self):
        config = _config()
        self.assertEqual(config["run_id"], "2026-12-27_20-54-16-960797")
        self.assertEqual(
            [(item["name"], item["step"], item["sha256"][:12]) for item in config["checkpoints"]],
            [
                ("best", 9200, "e27c6c38466f"),
                ("best_validation", 9800, "09b35b04a8a1"),
                ("latest", 10000, "b1ebea4b50d4"),
            ],
        )
        self.assertEqual(config["base_seeds"], [43, 44, 45])
        self.assertEqual(config["tolerances"], paired.DEFAULT_TOLERANCES)
        self.assertTrue(evaluation.is_evaluation_config(path=evaluation.CONFIG_PATH))

    def test_config_rejects_unsafe_or_mismatched_values(self):
        raw = yaml.safe_load(evaluation.CONFIG_PATH.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as root:
            def write(value):
                path = Path(root) / "config.yaml"
                path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")
                return path

            bad = yaml.safe_load(yaml.safe_dump(raw))
            bad["checkpoints"][0]["sha256"] = "not-a-sha"
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                evaluation.load_evaluation_config(path=write(bad))
            bad = yaml.safe_load(yaml.safe_dump(raw))
            bad["output_dir"] = "../outside"
            with self.assertRaisesRegex(ValueError, "project-relative"):
                evaluation.load_evaluation_config(path=write(bad))
            bad = yaml.safe_load(yaml.safe_dump(raw))
            bad["rollout"]["max_env_steps"] = 10
            with self.assertRaisesRegex(ValueError, "rollout settings"):
                evaluation.load_evaluation_config(path=write(bad))
            bad = yaml.safe_load(yaml.safe_dump(raw))
            bad["rollout"]["num_action_steps"] = 5
            with self.assertRaisesRegex(ValueError, "rollout settings"):
                evaluation.load_evaluation_config(path=write(bad))
            bad = yaml.safe_load(yaml.safe_dump(raw))
            bad["rollout"]["num_action_steps"] = 10.0
            with self.assertRaisesRegex(ValueError, "rollout.num_action_steps"):
                evaluation.load_evaluation_config(path=write(bad))
            bad = yaml.safe_load(yaml.safe_dump(raw))
            bad["unexpected"] = 1
            with self.assertRaisesRegex(ValueError, "keys must match"):
                evaluation.load_evaluation_config(path=write(bad))
            bad = yaml.safe_load(yaml.safe_dump(raw))
            bad["checkpoints"] = []
            with self.assertRaisesRegex(ValueError, "non-empty list"):
                evaluation.load_evaluation_config(path=write(bad))

    def test_workflow_accepts_only_validated_evaluation_config(self):
        config = workflow.validate_training_config(config_path=evaluation.CONFIG_PATH)
        self.assertEqual(config["run_id"], "2026-12-27_20-54-16-960797")
        raw = yaml.safe_load(evaluation.CONFIG_PATH.read_text(encoding="utf-8"))
        raw["dataset"]["root"] = "datasets/other"
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "eval.yaml"
            path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
            with self.assertRaisesRegex(Exception, "datasets/libero_spatial"):
                workflow.validate_training_config(config_path=path)
        raw = yaml.safe_load(evaluation.CONFIG_PATH.read_text(encoding="utf-8"))
        raw["tolerances"]["mean_bias_pp"] = 9.0
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "eval.yaml"
            path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
            with self.assertRaisesRegex(Exception, "byte-identical"):
                workflow.validate_training_config(config_path=path)

    def test_verify_dataset_accepts_evaluation_config(self):
        import verify_dataset

        with tempfile.TemporaryDirectory() as root:
            project = Path(root)
            dataset_root = project / "datasets/libero_spatial"
            dataset_root.mkdir(parents=True)
            config = _config()
            manifest = {"root": "datasets/libero_spatial", "files": {}}
            for task in config["dataset"]["tasks"]:
                path = dataset_root / f"{task}_demo.hdf5"
                path.write_bytes(b"")
                manifest["files"][path.name] = {
                    "bytes": 0,
                    "sha256": hashlib.sha256(b"").hexdigest(),
                }
            manifest_path = project / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            class FakeDataset:
                cameras = {"agentview": 1, "eye": 1}

                def __init__(self):
                    self.task = list(config["dataset"]["tasks"])

                def __len__(self):
                    return len(self.task)

            with (
                mock.patch.object(verify_dataset.config_module, "PROJECT_ROOT", project),
                mock.patch.object(verify_dataset, "build_dataset", return_value=FakeDataset()),
            ):
                summary = verify_dataset.verify_transfer(
                    config_path=evaluation.CONFIG_PATH,
                    manifest_path=manifest_path,
                    dataset_root=Path("datasets/libero_spatial"),
                )
        self.assertEqual(summary["tasks"], 4)
        self.assertEqual(summary["samples"], 4)


class EvaluationEntrypointTests(unittest.TestCase):
    def test_pin_and_verify_checks_pins_compatibility_and_config(self):
        with tempfile.TemporaryDirectory() as root:
            config, entries = _write_checkpoints(root=root, config=_config())
            manifest, manifest_path, compatibility, protocol_entries = (
                benchmark_evaluation._pin_and_verify(
                    config=config, entries=entries, directory=root,
                )
            )
            self.assertTrue(manifest["unique_experts"])
            self.assertTrue(compatibility["compatible"])
            self.assertEqual(len(protocol_entries), 3)
            self.assertTrue(manifest_path.is_file())
            self.assertEqual(
                [item["global_step"] for item in manifest["objects"]],
                [9200, 9800, 10000],
            )

            mismatch = dict(config)
            mismatch["checkpoints"] = [dict(item) for item in config["checkpoints"]]
            mismatch["checkpoints"][0]["step"] = 1
            with self.assertRaisesRegex(ValueError, "step mismatch"):
                benchmark_evaluation._pin_and_verify(
                    config=mismatch, entries=entries, directory=root,
                )

            wrong_dataset = dict(config)
            wrong_dataset["dataset"] = {
                **config["dataset"], "root": "datasets/other",
            }
            with self.assertRaisesRegex(ValueError, "dataset does not match"):
                benchmark_evaluation._pin_and_verify(
                    config=wrong_dataset, entries=entries, directory=root,
                )

            (entries["latest"]).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                benchmark_evaluation._pin_and_verify(
                    config=config, entries=entries, directory=root,
                )

    def test_execute_runs_offline_and_publishes_report(self):
        with (
            tempfile.TemporaryDirectory() as root,
            tempfile.TemporaryDirectory() as output,
        ):
            config, entries = _write_checkpoints(root=root, config=_config())
            state = _state(config=config)
            provenance = {
                "commit": "c" * 40,
                "gpu": "GPU-0",
                "torch": "2.14.0",
                "cuda": "12.6",
                "manifest_sha256": "m" * 64,
                "source_sha256": "s" * 64,
            }

            def fake_case(*, block, width, config, policy, jobs, batch_log=None):
                return _case(block=block, width=width, jobs=jobs, batch_log=batch_log)

            with (
                mock.patch.object(
                    benchmark_evaluation,
                    "_download_checkpoints",
                    return_value=entries,
                ),
                mock.patch.object(
                    evaluation,
                    "execution_provenance",
                    return_value=provenance,
                ),
                mock.patch.object(paired, "read_checkpoint", return_value=state),
                mock.patch.object(paired, "_load_policy", return_value={"device": "cpu"}),
                mock.patch.object(
                    paired,
                    "_warmup",
                    return_value={"job": {}, "sequential_s": 1.0, "batched_s": 1.0},
                ),
                mock.patch.object(paired, "_run_case", side_effect=fake_case),
            ):
                report = benchmark_evaluation.execute(
                    config=config,
                    directory=root,
                    output_root=Path(output),
                )
            run_dir = Path(output) / report["run_name"]
            for name in (
                "protocol.json",
                "results.json",
                "checksums.json",
                "analysis.json",
                "evaluation.json",
            ):
                self.assertTrue((run_dir / name).is_file(), name)
            self.assertEqual(report["mode"], "evaluation")
            self.assertEqual(report["status"], "complete")
            self.assertTrue(report["coverage"]["ok"])
            self.assertIn(report["decision"], paired_analysis.DECISIONS)
            self.assertEqual(
                report["results_sha256"],
                inputs.file_sha256(path=run_dir / "results.json"),
            )
            self.assertEqual(
                report["checksums_sha256"],
                inputs.file_sha256(path=run_dir / "checksums.json"),
            )
            stored = json.loads((run_dir / "analysis.json").read_text(encoding="utf-8"))
            self.assertEqual(stored["decision"], report["decision"])
            self.assertTrue((Path(root) / "manifest.json").is_file())


class EvaluationBackupTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.config = self.root / ".vast-train/eval-config.yaml"
        self.config.parent.mkdir(parents=True)
        raw = yaml.safe_load(evaluation.CONFIG_PATH.read_text(encoding="utf-8"))
        raw["run_id"] = "source-run"
        raw["tolerances"]["bootstrap_replicates"] = 20
        self.eval_config = raw
        self.config.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
        self.source = self.root / "outputs/paired-study/run"
        (self.source / "blocks").mkdir(parents=True)

        block_specs = backup._expected_protocol_blocks(config=raw)
        tasks = raw["dataset"]["tasks"]
        for spec in block_specs:
            jobs = []
            for task in tasks:
                for trial_index in range(10):
                    episode = f"demo_{trial_index % 5}"
                    repeat = trial_index // 5
                    jobs.append({
                        "task": task,
                        "episode": episode,
                        "repeat": repeat,
                        "env_seed": backup._trial_seed(
                            base_seed=spec["base_seed"], task=task,
                            episode=episode, repeat=0, stream="env",
                        ),
                        "policy_seed": backup._trial_seed(
                            base_seed=spec["base_seed"], task=task,
                            episode=episode, repeat=repeat, stream="policy",
                        ),
                    })
            spec["jobs"] = jobs
        protocol = {
            "protocol_format": paired.PROTOCOL_FORMAT,
            "study": "paired sequential versus batched rollout evaluation",
            "control": {"method": "sequential", "width": 1, "batch_size": 1},
            "treatment": {"method": "batched", "width": 16, "batch_size": 16},
            "base_seeds": raw["base_seeds"],
            "block_order_seed": raw["block_order_seed"],
            "trials_per_task": 10,
            "num_action_steps": 10,
            "expected_trials": 40,
            "warmup_note": (
                "one identical full-settings single-job warmup per method per checkpoint, "
                "outside timed trials"
            ),
            "tie_rule": paired.TIE_RULE,
            "tolerances_status": "proposed_from_planning_not_approved",
            "tolerances": raw["tolerances"],
            "checkpoints": [
                {
                    "name": item["name"],
                    "filename": item["filename"],
                    "sha256": item["sha256"],
                    "step": item["step"],
                    "run_id": raw["run_id"],
                }
                for item in raw["checkpoints"]
            ],
            "blocks": block_specs,
        }
        protocol["fingerprint"] = backup._protocol_fingerprint(protocol)
        self.fingerprint = protocol["fingerprint"]

        raw_blocks = []
        for spec in block_specs:
            cases = {}
            for method, width in (("sequential", 1), ("batched", 16)):
                successes = 5
                trials = []
                for index, job in enumerate(spec["jobs"]):
                    success = index < successes
                    trials.append({
                        **job,
                        "success": success,
                        "steps": 10 if success else 300,
                        "exit_reason": "success" if success else "step_limit",
                        "first_actions": [[0.0] * 7 for _ in range(20)],
                        "method": method,
                        "block": spec["block"],
                        "checkpoint": spec["checkpoint"],
                        "checkpoint_sha256": spec["checkpoint_sha256"],
                        "base_seed": spec["base_seed"],
                    })
                cases[method] = {
                    "complete": True,
                    "status": "complete",
                    "method": method,
                    "width": width,
                    "batch_size": width,
                    "block": spec["block"],
                    "checkpoint": spec["checkpoint"],
                    "checkpoint_sha256": spec["checkpoint_sha256"],
                    "base_seed": spec["base_seed"],
                    "order": spec["order"],
                    "trials": trials,
                }
            raw_blocks.append({
                "protocol_fingerprint": self.fingerprint,
                "block": spec["block"],
                "checkpoint": spec["checkpoint"],
                "checkpoint_sha256": spec["checkpoint_sha256"],
                "checkpoint_step": spec["checkpoint_step"],
                "base_seed": spec["base_seed"],
                "order": spec["order"],
                "complete": True,
                "coverage_issues": [],
                "cases": cases,
            })
        for block in raw_blocks:
            path = self.source / f"blocks/block-{block['block']:02d}.json"
            path.write_text(json.dumps(block), encoding="utf-8")
        warmup = [
            {
                "checkpoint": item["name"],
                "job": {},
                "sequential_s": 1.0,
                "batched_s": 1.0,
            }
            for item in raw["checkpoints"]
        ]
        results = {
            "protocol_fingerprint": self.fingerprint,
            "protocol": protocol,
            "status": "complete",
            "coverage": {
                "ok": True,
                "issues": [],
                "blocks_expected": 9,
                "blocks_complete": 9,
                "pairs": 9 * 40,
            },
            "blocks": raw_blocks,
        }
        (self.source / "protocol.json").write_text(
            json.dumps(protocol), encoding="utf-8",
        )
        (self.source / "results.json").write_text(
            json.dumps(results), encoding="utf-8",
        )
        (self.source / "warmup.json").write_text(
            json.dumps(warmup), encoding="utf-8",
        )
        files = {
            "results.json": backup.digest(self.source / "results.json"),
            "warmup.json": backup.digest(self.source / "warmup.json"),
        }
        for block in raw_blocks:
            relative = f"blocks/block-{block['block']:02d}.json"
            files[relative] = backup.digest(self.source / relative)
        checksums = {"algorithm": "sha256", "files": files}
        (self.source / "checksums.json").write_text(
            json.dumps(checksums), encoding="utf-8",
        )
        analysis = {
            "decision": "within_tolerances",
            "protocol_fingerprint": self.fingerprint,
            "coverage": {"ok": True},
            "tolerances": raw["tolerances"],
            "mean_bias_pp": 0.0,
            "selection": {"regret_pp": 0.0},
            "ranking": {"agreement": False, "applicable": False},
            "gates": {
                "coverage": {"status": "pass"},
                "mean_bias": {"status": "pass"},
                "checkpoint_bias": {"status": "pass"},
                "selection_regret": {"status": "pass"},
                "ranking": {"status": "not_applicable"},
            },
        }
        (self.source / "analysis.json").write_text(
            json.dumps(analysis), encoding="utf-8",
        )
        report = {
            "mode": "evaluation",
            "run_name": "run",
            "source_run_id": raw["run_id"],
            "protocol_fingerprint": self.fingerprint,
            "status": "complete",
            "decision": "within_tolerances",
            "coverage": {"ok": True},
            "gates": {
                "coverage": "pass",
                "mean_bias": "pass",
                "checkpoint_bias": "pass",
                "selection_regret": "pass",
                "ranking": "not_applicable",
            },
            "checkpoints": [
                {
                    "name": item["name"],
                    "filename": item["filename"],
                    "step": item["step"],
                    "sha256": item["sha256"],
                }
                for item in raw["checkpoints"]
            ],
            "results_sha256": backup.digest(self.source / "results.json"),
            "analysis_sha256": backup.digest(self.source / "analysis.json"),
            "checksums_sha256": backup.digest(self.source / "checksums.json"),
            "protocol_sha256": backup.digest(self.source / "protocol.json"),
        }
        (self.source / "evaluation.json").write_text(
            json.dumps(report), encoding="utf-8",
        )
        self.proof = self.root / ".vast-train/proof.json"
        self.enterContext(mock.patch.object(backup, "REPO", self.root))
        self.enterContext(mock.patch.dict(
            os.environ,
            S3_BUCKET="nano-pi0",
            RESOLVED_CONFIG=str(self.config),
        ))

    def _mapping(self):
        bucket = backup._bucket()
        prefix = f"s3://{bucket}/runs/run"
        mapping = {
            f"{prefix}/evaluation-config.yaml": self.config,
            f"{prefix}/evaluation/evaluation.json": self.source / "evaluation.json",
            f"{prefix}/evaluation/results.json": self.source / "results.json",
            f"{prefix}/evaluation/analysis.json": self.source / "analysis.json",
            f"{prefix}/evaluation/checksums.json": self.source / "checksums.json",
            f"{prefix}/evaluation/protocol.json": self.source / "protocol.json",
            f"{prefix}/evaluation/warmup.json": self.source / "warmup.json",
        }
        for index in range(9):
            relative = f"blocks/block-{index:02d}.json"
            mapping[f"{prefix}/evaluation/{relative}"] = self.source / relative
        return mapping

    def _patches(self):
        mapping = self._mapping()
        return mock.patch.object(
            backup,
            "_s3_bytes",
            side_effect=lambda uri: mapping[uri].read_bytes(),
        )

    def test_discover_sync_and_verify_evaluation_artifacts(self):
        self.assertEqual(backup.discover(config_path=self.config), "run")
        calls = []
        with mock.patch.object(
            backup, "_aws", side_effect=lambda *args, **kwargs: calls.append(args),
        ):
            backup.sync(config_path=self.config, run_name="run")
            backup.sync(
                config_path=self.config,
                run_name="run",
                final_proof=self.proof,
            )
        self.assertTrue(self.proof.is_file())
        proof = json.loads(self.proof.read_text(encoding="utf-8"))
        self.assertEqual(proof["mode"], "evaluation")
        self.assertEqual(proof["run_name"], "run")
        self.assertEqual(proof["source_run_id"], "source-run")
        self.assertEqual(proof["config_sha256"], backup.digest(self.config))
        self.assertEqual(
            proof["evaluation_sha256"],
            backup.digest(self.source / "evaluation.json"),
        )
        self.assertEqual(
            proof["protocol_sha256"],
            backup.digest(self.source / "protocol.json"),
        )
        self.assertTrue(any(
            "evaluation-config.yaml" in str(arg) for call in calls for arg in call
        ))

        patch = self._patches()
        with patch:
            result = backup.verify(run_name="run", expected_step=0, proof=proof)
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = backup.main(argv=[
                    "verify", "--run-name", "run", "--expected-step", "0",
                    "--proof", json.dumps(proof),
                ])
        self.assertEqual(result["checkpoints"], "verified evaluation config and report artifacts")
        self.assertTrue(result["evaluation"].startswith("verified"))
        self.assertTrue(result["tensorboard"].startswith("not_applicable"))
        self.assertEqual(code, 0)

        mapping = self._mapping()
        with mock.patch.object(
            backup,
            "_s3_bytes",
            side_effect=lambda uri: (
                mapping[uri].read_bytes() + b" "
                if uri.endswith("blocks/block-00.json")
                else mapping[uri].read_bytes()
            ),
        ):
            failed = backup.verify(run_name="run", expected_step=0, proof=proof)
        self.assertIn("mismatch for evaluation/blocks/block-00.json", failed["checkpoints"])

        with self._patches():
            wrong_mode = backup.verify(
                run_name="run",
                expected_step=0,
                proof={"run_name": "run", "global_step": 42},
            )
            wrong_step = backup.verify(run_name="run", expected_step=42, proof=proof)
        self.assertIn("proof mode required", wrong_mode["checkpoints"])
        self.assertIn("step target 0", wrong_step["checkpoints"])

        protocol_path = self.source / "protocol.json"
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        protocol["num_action_steps"] = 10.0
        protocol["fingerprint"] = backup._protocol_fingerprint(protocol)
        protocol_path.write_text(json.dumps(protocol), encoding="utf-8")
        float_proof = {**proof, "protocol_sha256": backup.digest(protocol_path)}
        with self._patches():
            failed_float = backup.verify(
                run_name="run", expected_step=0, proof=float_proof,
            )
        self.assertIn("protocol frozen settings mismatch", failed_float["checkpoints"])

    def test_final_proof_requires_evaluation_artifacts(self):
        (self.source / "evaluation.json").unlink()
        with mock.patch.object(backup, "_aws") as aws:
            with self.assertRaises(FileNotFoundError):
                backup.sync(
                    config_path=self.config,
                    run_name="run",
                    final_proof=self.proof,
                )
            aws.assert_not_called()
        self.assertFalse(self.proof.exists())


class EvaluationStartServicesTests(unittest.TestCase):
    def test_start_services_skips_tensorboard_for_evaluation_config(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            project = root / "project"
            (project / ".vast-train/state").mkdir(parents=True)
            (project / ".vast-train/logs").mkdir(parents=True)
            (project / "configs").mkdir()
            config_bytes = evaluation.CONFIG_PATH.read_bytes()
            (project / "configs/benchmark-evaluation.yaml").write_bytes(config_bytes)
            (project / ".vast-train/train-config.yaml").write_bytes(config_bytes)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            tmux_state = root / "tmux"
            tmux_state.mkdir()
            uv = bin_dir / "uv"
            uv.write_text("#!/usr/bin/env bash\necho should-not-run\nexit 1\n")
            uv.chmod(0o755)
            curl = bin_dir / "curl"
            curl.write_text("#!/usr/bin/env bash\nexit 1\n")
            curl.chmod(0o755)
            tmux = bin_dir / "tmux"
            tmux.write_text(
                "#!/usr/bin/env bash\n"
                "if [ \"$1\" = has-session ]; then\n"
                "  name=\"${3#=}\"; test -f \"$TMUX_STATE/$name\"\n"
                "elif [ \"$1\" = new-session ]; then\n"
                "  name=\"${4:-}\"; touch \"$TMUX_STATE/$name\"\n"
                "fi\n"
            )
            tmux.chmod(0o755)
            script = (SCRIPTS / "start-services.sh").read_text()
            script = script.replace("/workspace/nano-pi0", str(project))
            script = script.replace("/root/.local/bin/uv", "uv")
            script = script.replace("sleep 5", "sleep 0").replace("sleep 1", "sleep 0")
            script_path = root / "start-services.sh"
            script_path.write_text(script)
            env = dict(
                os.environ,
                PATH=f"{bin_dir}:{os.environ['PATH']}",
                TMUX_STATE=str(tmux_state),
                TB_ENABLED="no",
                WANDB_ENABLED="no",
                RESUME_ENABLED="no",
            )
            result = __import__("subprocess").run(
                ["bash", str(script_path)],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse((tmux_state / "tensorboard").exists())
            self.assertTrue((tmux_state / "train").exists())
            self.assertTrue((tmux_state / "ckpt-bkp").exists())


class EvaluationHandoffTests(unittest.TestCase):
    def test_check_handoff_skips_tensorboard_for_evaluation_only(self):
        handoff = importlib.import_module("check-handoff")
        run_dir = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(run_dir, ignore_errors=True))
        remote_lines = [
            "run_status=running",
            "run_name=run",
            "completed=no",
            "failed=no",
            "train_session=yes",
            "backup_session=yes",
            "backup_running=yes",
            "backup_artifact_ready=yes",
            "backup_last_succeeded=yes",
            "backup_failed=no",
            "backup_heartbeat_fresh=yes",
            "backup_success_fresh=yes",
        ]

        class FakeDeadline:
            def run(self, *, args, maximum):
                class Result:
                    returncode = 0
                    stdout = "\n".join(remote_lines) + "\n"
                return Result()

        config = {
            "INSTANCE_ID": "123",
            "SSH_HOST": "example",
            "SSH_PORT": "22",
            "SSH_KNOWN_HOSTS": "/tmp/known_hosts",
            "TB_URL": "http://localhost:6006/",
            "TB_SESSION": "nano-pi0-tb-0",
            "WATCHER_PID": "",
            "REMOTE_PROJECT": "/workspace/nano-pi0",
            "REMOTE_STATE": "/workspace/nano-pi0/.vast-train/state",
            "TRAIN_SESSION": "train",
            "REPO": str(Path(__file__).resolve().parents[1]),
            "EVALUATION_ONLY": "yes",
        }
        with mock.patch.object(
            handoff,
            "watcher_condition",
            return_value=handoff.condition(status="passed", detail="ok"),
        ):
            report = handoff.check_once(
                run_dir=run_dir,
                config=config,
                deadline=FakeDeadline(),
            )
        self.assertEqual(report["status"], "ready")
        self.assertEqual(report["checks"]["tensorboard"]["status"], "passed")
        self.assertIn("Evaluation-only", report["checks"]["tensorboard"]["detail"])


if __name__ == "__main__":
    unittest.main()
