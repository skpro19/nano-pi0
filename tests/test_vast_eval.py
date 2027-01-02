"""Unit tests for /vast-eval driver support, backup proofs, and scripts/vast_eval.py."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import yaml

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / ".agents/commands/vast-train/scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import backup
import workflow
from scripts import vast_eval


def _write_minimal_config(*, path: Path) -> Path:
    base = yaml.safe_load((REPO / "configs/vast-train.yaml").read_text(encoding="utf-8"))
    path.write_text(yaml.safe_dump(base, sort_keys=False), encoding="utf-8")
    return path


class VastEvalWorkflowTests(unittest.TestCase):
    def test_parse_args_accepts_eval_run_and_rejects_invalid_combinations(self):
        args = workflow.parse_args(argv=[
            "--config", "configs/vast-train.yaml",
            "--eval-run", "2026-12-30_01-45-36-477828-v17",
            "--checkpoint-step", "70000",
            "--plan",
        ])
        self.assertEqual(args.eval_run, "2026-12-30_01-45-36-477828-v17")
        self.assertEqual(args.checkpoint_step, 70000)
        self.assertFalse(args.profile_rollouts)
        self.assertTrue(args.plan)
        profile_args = workflow.parse_args(argv=[
            "--config", "configs/vast-train.yaml",
            "--eval-run", "2026-12-30_01-45-36-477828-v17",
            "--profile-rollouts",
        ])
        self.assertTrue(profile_args.profile_rollouts)
        self.assertIsNone(profile_args.checkpoint_step)

        with self.assertRaises(SystemExit):
            workflow.parse_args(argv=[
                "--config", "configs/vast-train.yaml",
                "--resume", "run-a",
                "--eval-run", "run-b",
            ])
        with self.assertRaises(SystemExit):
            workflow.parse_args(argv=[
                "--config", "configs/vast-train.yaml",
                "--profile-rollouts",
            ])
        with self.assertRaises(SystemExit):
            workflow.parse_args(argv=[
                "--config", "configs/vast-train.yaml",
                "--eval-run", "../escape",
            ])
        with self.assertRaises(SystemExit):
            workflow.parse_args(argv=[
                "--config", "configs/vast-train.yaml",
                "--checkpoint-step", "70000",
            ])
        with self.assertRaises(SystemExit):
            workflow.parse_args(argv=[
                "--config", "configs/vast-train.yaml",
                "--eval-run", "run-a",
                "--checkpoint-step", "70000",
                "--profile-rollouts",
            ])
        with self.assertRaises(SystemExit):
            workflow.parse_args(argv=[
                "--config", "configs/vast-train.yaml",
                "--eval-run", "run-a",
                "--checkpoint-step", "0",
            ])

    def test_create_iteration_records_rollout_eval_mode_and_plan_summary(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = _write_minimal_config(path=root / "train.yaml")
            run_dir = root / "20270101T000000Z-abcdef123456"
            run_dir.mkdir()
            journal = workflow.Journal(directory=run_dir)
            with patch.object(workflow, "git_preflight", return_value="a" * 40):
                manifest, state, _ = workflow.create_iteration(
                    directory=run_dir,
                    source=config,
                    journal=journal,
                    expected_commit=None,
                    branch="main",
                    eval_run="2026-12-30_01-45-36-477828-v17",
                    checkpoint_step=70000,
                )
            self.assertEqual(manifest["mode"], "rollout_eval")
            self.assertEqual(manifest["eval_run_id"], "2026-12-30_01-45-36-477828-v17")
            self.assertEqual(manifest["checkpoint_step"], 70000)
            self.assertFalse(manifest["profile_rollouts"])
            self.assertEqual(state["eval_run_id"], "2026-12-30_01-45-36-477828-v17")
            self.assertEqual(state["checkpoint_step"], 70000)
            self.assertFalse(state["profile_rollouts"])
            state["remote_run_name"] = "eval-demo"
            state["tensorboard_enabled"] = False
            workflow.write_summary(directory=run_dir, manifest=manifest, state=state)
            summary = (run_dir / "summary.txt").read_text(encoding="utf-8")
            self.assertIn(
                "Eval source run: 2026-12-30_01-45-36-477828-v17 (step=70000, profile=no)",
                summary,
            )
            self.assertIn("S3 vast-eval: s3://nano-pi0/runs/eval-demo/vast-eval/", summary)


    def test_verify_eval_source_run_requires_exact_checkpoint_step(self):
        journal = type("Journal", (), {"run": lambda self, **kwargs: type(
            "Result", (), {"stdout": "2027-01-02 05:25:01 33536663 step_00070000.pt\n"})()})()
        workflow.verify_eval_source_run(
            journal=journal, run_id="src-run", checkpoint_step=70000)
        with self.assertRaisesRegex(workflow.Blocked, "step_00012300.pt not found"):
            workflow.verify_eval_source_run(
                journal=journal, run_id="src-run", checkpoint_step=12300)


class VastEvalBackupTests(unittest.TestCase):
    def test_discover_sync_and_verify_rollout_eval_mode(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config_path = _write_minimal_config(path=root / "train-config.yaml")
            run_name = "eval-src-20270101"
            eval_dir = root / "outputs/vast-eval" / run_name
            eval_dir.mkdir(parents=True)
            (eval_dir / "downloaded_checkpoints").mkdir()
            (eval_dir / "downloaded_checkpoints/step_00005000.pt").write_bytes(b"big")
            protocol = {
                "mode": "rollout_eval",
                "run_name": run_name,
                "source_run_id": "src-run",
                "config_sha256": backup.digest(config_path),
            }
            (eval_dir / "protocol.json").write_text(json.dumps(protocol), encoding="utf-8")
            (eval_dir / "results.json").write_text(json.dumps({"mode": "profile_rollouts", "arms": []}), encoding="utf-8")
            sums = (
                f"{backup.digest(eval_dir / 'protocol.json')}  protocol.json\n"
                f"{backup.digest(eval_dir / 'results.json')}  results.json\n"
            )
            (eval_dir / "SHA256SUMS").write_text(sums, encoding="utf-8")
            proof_path = root / "proof.json"

            aws_calls = []
            uploaded = {}

            def fake_aws(*args, check=True):
                aws_calls.append(args)
                if args[:2] == ("s3", "cp"):
                    uploaded[args[3]] = Path(args[2]).read_bytes()
                return type("Proc", (), {"returncode": 0, "stdout": "", "stderr": ""})()

            env = {
                "BENCHMARK_MODE": "rollout_eval",
                "EVAL_RUN_ID": "src-run",
                "RESOLVED_CONFIG": str(config_path),
            }
            with (
                patch.dict(os.environ, env),
                patch.object(backup, "REPO", root),
                patch.object(backup, "_aws", side_effect=fake_aws),
            ):
                self.assertEqual(backup.discover(config_path=config_path), run_name)
                backup.sync(config_path=config_path, run_name=run_name, final_proof=proof_path)

                sync_calls = [call for call in aws_calls if call[:2] == ("s3", "sync")]
                self.assertEqual(len(sync_calls), 1)
                self.assertIn("downloaded_checkpoints/*", sync_calls[0])

                proof = json.loads(proof_path.read_text(encoding="utf-8"))
                self.assertEqual(proof["mode"], "rollout_eval")
                self.assertEqual(proof["source_run_id"], "src-run")

                with patch.object(backup, "_s3_bytes", side_effect=lambda uri: uploaded[uri]):
                    verified = backup.verify(run_name=run_name, expected_step=0, proof=proof)
                self.assertTrue(verified["checkpoints"].startswith("verified rollout-eval"))
                self.assertTrue(verified["evaluation"].startswith("verified"))

                # Tampering with uploaded results fails verification.
                bad = dict(uploaded)
                results_uri = f"s3://nano-pi0/runs/{run_name}/vast-eval/results.json"
                bad[results_uri] = b'{"tampered": true}'
                with patch.object(backup, "_s3_bytes", side_effect=lambda uri: bad[uri]):
                    failed = backup.verify(run_name=run_name, expected_step=0, proof=proof)
                self.assertIn("SHA-256 mismatch", failed["checkpoints"])


class VastEvalScriptTests(unittest.TestCase):
    def test_compare_trials_and_arm_flags(self):
        self.assertFalse(vast_eval._arm_flags(arm_name="baseline")["persistent_workers"])
        self.assertTrue(vast_eval._arm_flags(arm_name="p1_p2")["use_soft_reset"])
        self.assertTrue(vast_eval._arm_flags(arm_name="p1_p2")["sticky_task_routing"])
        with self.assertRaises(ValueError):
            vast_eval._arm_flags(arm_name="unknown")

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref = root / "ref"
            cand = root / "cand"
            ref.mkdir()
            cand.mkdir()
            rows = [
                {"checkpoint_step": 5000, "task": "t1", "state_index": 0, "success": True, "steps": 50, "exit_reason": "success"},
                {"checkpoint_step": 5000, "task": "t1", "state_index": 1, "success": False, "steps": 220, "exit_reason": "step_limit"},
            ]
            (ref / "trials.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            (cand / "trials.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            exact = vast_eval._compare_trials(reference_dir=ref, candidate_dir=cand)
            self.assertEqual(exact, {"matched_keys": True, "trials": 2, "outcome_diffs": 0, "success_flips": 0})

            rows[1] = {**rows[1], "success": True, "steps": 90, "exit_reason": "success"}
            (cand / "trials.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            diff = vast_eval._compare_trials(reference_dir=ref, candidate_dir=cand)
            self.assertEqual(diff, {"matched_keys": True, "trials": 2, "outcome_diffs": 1, "success_flips": 1})

    def test_standard_eval_enables_wandb_logging_when_configured(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config_path = _write_minimal_config(path=root / "train.yaml")
            config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
            config["num_steps"] = 5000
            config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
            fake_ckpt = root / "step_00005000.pt"
            fake_ckpt.write_bytes(b"ckpt")
            seen = {}

            def fake_eval(
                *, checkpoint_paths, config, output_dir, device, run_id, log_metrics, reuse_vlm=None):
                seen["run_id"] = run_id
                seen["log_metrics"] = log_metrics
                seen["reuse_vlm"] = reuse_vlm
                seen["execute_action_steps"] = config["rollout"]["execute_action_steps"]
                return {
                    "run_id": run_id,
                    "run_dir": str(output_dir / run_id),
                    "results": {
                        "run_id": run_id,
                        "protocol": {},
                        "checkpoints": [{
                            "checkpoint": str(fake_ckpt),
                            "filename": fake_ckpt.name,
                            "step": 5000,
                            "sha256": "a" * 64,
                            "protocol": {},
                            "duration_sec": 10.0,
                            "summary": {
                                "overall": {"success_rate": 0.5, "successes": 1, "trials": 2},
                                "per_task": {"t1": {"success_rate": 0.5, "successes": 1, "trials": 2}},
                            },
                        }],
                    },
                }

            with (
                patch.object(vast_eval, "_list_s3_snapshots", return_value=[(5000, fake_ckpt.name)]),
                patch.object(vast_eval, "_download_checkpoints", return_value=[fake_ckpt]),
                patch.object(vast_eval.torch.cuda, "is_available", return_value=True),
                patch.object(vast_eval, "evaluate_checkpoints", side_effect=fake_eval),
            ):
                rc = vast_eval.main(argv=[
                    "--config", str(config_path),
                    "--source-run-id", "src-run",
                    "--output-root", str(root / "out"),
                ])
            self.assertEqual(rc, 0)
            self.assertTrue(seen["log_metrics"])
            self.assertTrue(seen["run_id"].startswith("eval-src-run-"))
            self.assertEqual(seen["execute_action_steps"], 10)
            protocol = json.loads((root / "out" / seen["run_id"] / "protocol.json").read_text())
            self.assertEqual(protocol["rollout_protocol"]["execute_action_steps"], 10)
            self.assertIsNone(protocol["checkpoint_step"])


    def test_checkpoint_step_selects_single_snapshot_and_records_protocol(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config_path = root / "train.yaml"
            config_path.write_text(
                (REPO / "configs/baseline-execute-action-steps/baseline-exec5.yaml").read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            fake_ckpt = root / "step_00070000.pt"
            fake_ckpt.write_bytes(b"ckpt")
            seen = {}
            list_calls = {}

            def fake_list(*, source_run_id, checkpoint_step=None):
                list_calls["source_run_id"] = source_run_id
                list_calls["checkpoint_step"] = checkpoint_step
                return [(70000, fake_ckpt.name)]

            def fake_eval(
                    *, checkpoint_paths, config, output_dir, device, run_id, log_metrics, reuse_vlm=None):
                seen["checkpoint_paths"] = checkpoint_paths
                seen["execute_action_steps"] = config["rollout"]["execute_action_steps"]
                return {
                    "run_id": run_id,
                    "run_dir": str(output_dir / run_id),
                    "results": {
                        "run_id": run_id,
                        "protocol": {"execute_action_steps": 5},
                        "checkpoints": [{
                            "checkpoint": str(fake_ckpt),
                            "filename": fake_ckpt.name,
                            "checkpoint_run_id": "src-run",
                            "step": 70000,
                            "sha256": "a" * 64,
                            "protocol": {"execute_action_steps": 5},
                            "duration_sec": 10.0,
                            "summary": {
                                "overall": {"success_rate": 0.5, "successes": 1, "trials": 2},
                                "per_task": {"t1": {"success_rate": 0.5, "successes": 1, "trials": 2}},
                            },
                        }],
                    },
                }

            with (
                patch.object(vast_eval, "_list_s3_snapshots", side_effect=fake_list),
                patch.object(vast_eval, "_download_checkpoints", return_value=[fake_ckpt]),
                patch.object(vast_eval.torch.cuda, "is_available", return_value=True),
                patch.object(vast_eval, "evaluate_checkpoints", side_effect=fake_eval),
            ):
                rc = vast_eval.main(argv=[
                    "--config", str(config_path),
                    "--source-run-id", "src-run",
                    "--checkpoint-step", "70000",
                    "--output-root", str(root / "out"),
                ])
            self.assertEqual(rc, 0)
            self.assertEqual(list_calls["checkpoint_step"], 70000)
            self.assertEqual(seen["checkpoint_paths"], [fake_ckpt])
            self.assertEqual(seen["execute_action_steps"], 5)
            run_name = next((root / "out").iterdir()).name
            protocol = json.loads((root / "out" / run_name / "protocol.json").read_text())
            self.assertEqual(protocol["checkpoint_step"], 70000)
            self.assertEqual(protocol["rollout_protocol"]["execute_action_steps"], 5)

    def test_list_snapshots_filters_exact_checkpoint_step(self):
        listing = (
            "2027-01-02 05:25:00 33536663 step_00000200.pt\n"
            "2027-01-02 05:25:01 33536663 step_00070000.pt\n"
            "2027-01-02 05:25:02 33536663 latest.pt\n"
        )
        completed = type("Proc", (), {"stdout": listing})()
        with patch.object(vast_eval.subprocess, "run", return_value=completed):
            self.assertEqual(
                vast_eval._list_s3_snapshots(source_run_id="src-run", checkpoint_step=70000),
                [(70000, "step_00070000.pt")],
            )
            with self.assertRaisesRegex(RuntimeError, "Checkpoint step 123 not found"):
                vast_eval._list_s3_snapshots(source_run_id="src-run", checkpoint_step=123)


class VastEvalRunnerTests(unittest.TestCase):
    def test_runner_forwards_checkpoint_step_to_vast_eval(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            control = root / ".vast-train"
            (control / "logs").mkdir(parents=True)
            (control / "state").mkdir()
            (control / "train-config.yaml").write_text("training\n", encoding="utf-8")
            (control / "s3-env.env").write_text("", encoding="utf-8")
            uv = root / "uv"
            uv.write_text(
                "#!/bin/bash\n"
                "while ! test -f .vast-train/state/run-status; do sleep 0.01; done\n"
                "printf '%s ' \"$@\" > arguments\n",
                encoding="utf-8",
            )
            uv.chmod(0o700)
            runner = (SCRIPTS / "runner.sh").read_text(encoding="utf-8")
            runner = runner.replace("/workspace/nano-pi0", str(root))
            runner = runner.replace("/root/.local/bin/uv", str(uv))
            runner = runner.replace("sleep 2", "sleep 0.1")
            result = subprocess.run(
                ["bash", "-c", runner],
                capture_output=True,
                text=True,
                timeout=5,
                env={
                    **os.environ,
                    "TRAIN_CONFIG": str(control / "train-config.yaml"),
                    "EVAL_RUN_ID": "src-run",
                    "EVAL_CHECKPOINT_STEP": "70000",
                    "PROFILE_ROLLOUTS": "no",
                    "WANDB_ENABLED": "no",
                    "RESUME_ENABLED": "no",
                },
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            arguments = (root / "arguments").read_text(encoding="utf-8")
            self.assertIn("scripts/vast_eval.py", arguments)
            self.assertIn("--source-run-id src-run", arguments)
            self.assertIn("--checkpoint-step 70000", arguments)
            self.assertNotIn("--profile-rollouts", arguments)


    def test_standard_eval_uses_training_snapshot_budget(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            config_path = _write_minimal_config(path=root / "train.yaml")
            fake_ckpt = root / "step_00100000.pt"
            fake_ckpt.write_bytes(b"ckpt")
            all_snapshots = [(1, "step_00000001.pt")] + [
                (step, f"step_{step:08d}.pt") for step in range(200, 100001, 200)
            ]
            downloaded = {}

            def fake_download(*, source_run_id, filenames, destination):
                downloaded["filenames"] = list(filenames)
                return [fake_ckpt]

            def fake_eval(
                    *, checkpoint_paths, config, output_dir, device, run_id, log_metrics, reuse_vlm=None):
                return {
                    "run_id": run_id,
                    "run_dir": str(output_dir / run_id),
                    "results": {
                        "run_id": run_id,
                        "protocol": {},
                        "checkpoints": [{
                            "checkpoint": str(fake_ckpt),
                            "filename": fake_ckpt.name,
                            "step": 100000,
                            "sha256": "a" * 64,
                            "protocol": {},
                            "duration_sec": 10.0,
                            "summary": {
                                "overall": {"success_rate": 0.5, "successes": 1, "trials": 2},
                                "per_task": {"t1": {"success_rate": 0.5, "successes": 1, "trials": 2}},
                            },
                        }],
                    },
                }

            with (
                patch.object(vast_eval, "_list_s3_snapshots", return_value=all_snapshots),
                patch.object(vast_eval, "_download_checkpoints", side_effect=fake_download),
                patch.object(vast_eval.torch.cuda, "is_available", return_value=True),
                patch.object(vast_eval, "evaluate_checkpoints", side_effect=fake_eval),
            ):
                rc = vast_eval.main(argv=[
                    "--config", str(config_path),
                    "--source-run-id", "src-run",
                    "--output-root", str(root / "out"),
                ])
            self.assertEqual(rc, 0)
            expected = [f"step_{step:08d}.pt" for step in range(5000, 100001, 5000)]
            self.assertEqual(downloaded["filenames"], expected)
            self.assertNotIn("step_00000001.pt", downloaded["filenames"])


if __name__ == "__main__":
    unittest.main()
