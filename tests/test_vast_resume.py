"""Offline checks for Vast --resume validation, staging, and upload."""

import io
import json
from pathlib import Path
import shlex
import sys
import tempfile
import unittest
from unittest import mock

PROJECT = Path(__file__).resolve().parents[1]
SCRIPTS = PROJECT / ".agents/commands/vast-train/scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import provision
import setup_run
import workflow
import workflow_common


class FakeJournal:
    """Record commands locally and simulate only the mocked S3 download metadata."""

    def __init__(self, *, directory: Path, download: bytes = b"checkpoint-bytes",
                 missing_best: set[str] | None = None):
        self.directory = directory
        self.download = download
        self.missing_best = missing_best or set()
        self.calls = []

    def run(self, *, args, **kwargs):
        self.calls.append((args, kwargs))
        if args[:3] == ["aws", "s3", "cp"]:
            path = Path(args[4])
            path.write_bytes(self.download)
            return mock.Mock(returncode=0, stdout="", stderr="")
        if args[:3] == ["aws", "s3api", "head-object"]:
            key = args[args.index("--key") + 1]
            name = key.rsplit("/", 1)[-1]
            if name in self.missing_best:
                return mock.Mock(returncode=1, stdout="", stderr="(404) Not Found")
            return mock.Mock(returncode=0, stdout="", stderr="")
        raise AssertionError(f"unexpected command: {args}")

    def event(self, **kwargs):
        return None


class ResumeCliTest(unittest.TestCase):
    def test_resume_flag_parses_valid_id(self):
        args = workflow.parse_args(
            argv=["--config", "configs/train.yaml", "--resume", "2026-12-27_20-54-16-960797"])
        self.assertEqual(args.resume, "2026-12-27_20-54-16-960797")

    def test_unsafe_resume_ids_are_rejected(self):
        for value in ("../other", "a/b", "a\\b", ".hidden", "-dash", "bad id", "a..b", ""):
            with self.subTest(value=value), self.assertRaises(SystemExit):
                workflow.parse_args(
                    argv=["--config", "configs/train.yaml", "--resume", value])

    def test_resume_requires_training_config(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            directory = root / "runs/train-iteration"
            directory.mkdir(parents=True)
            with mock.patch.object(workflow, "git_preflight", return_value="a" * 40), \
                    mock.patch.object(workflow, "check_benchmark_pin"), \
                    self.assertRaisesRegex(workflow_common.Blocked, "training configs"):
                workflow.create_iteration(
                    directory=directory,
                    source=PROJECT / "configs/benchmark-evaluation.yaml",
                    journal=workflow.Journal(directory=directory),
                    expected_commit=None,
                    branch="main",
                    resume="run1",
                )


class ResumePreparationTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.run_id = "2026-12-27_20-54-16-960797"
        self.config = {
            "num_steps": 100,
            "validation": {"enabled": True},
            "checkpoint": {"save_best": True},
        }
        self.iteration = self.root / "runs/train/iteration"
        self.iteration.mkdir(parents=True)
        self.journal = FakeJournal(directory=self.iteration)

    def _state(self, **changes):
        state = {
            "format_version": 13,
            "run_id": self.run_id,
            "global_step": 40,
            "config": self.config,
            "rollout_pending": False,
            "best_val_loss": float("inf"),
            "best_success_rate": None,
            "best_success_step": None,
        }
        state.update(changes)
        return state

    def test_prepare_downloads_private_and_preserves_s3_best_files(self):
        state = self._state(best_val_loss=0.4, best_success_rate=0.5, best_success_step=20)
        with mock.patch.object(workflow, "read_training_checkpoint", return_value=state):
            resume = workflow.prepare_resume(
                journal=self.journal, directory=self.iteration, config=self.config,
                run_id=self.run_id, root=self.root / "runs")
        local = self.iteration / resume["checkpoint"]
        self.assertTrue(local.is_file())
        self.assertEqual(local.stat().st_mode & 0o777, 0o600)
        self.assertEqual(self.iteration.joinpath("resume").stat().st_mode & 0o777, 0o700)
        self.assertEqual(resume["sha256"], workflow_common.digest(local))
        self.assertEqual(resume["required_best_files"], ["best_validation.pt", "best.pt"])
        commands = [call[0] for call in self.journal.calls]
        self.assertEqual(commands[0][:5], [
            "aws", "s3", "cp", f"s3://{workflow.BUCKET}/{workflow.CHECKPOINT_BASE}/{self.run_id}/latest.pt",
            str(self.iteration / "resume" / f".{self.run_id}-latest.pt.tmp"),
        ])
        self.assertTrue(all(command[:3] != ["aws", "s3", "rm"] for command in commands))
        self.assertFalse(any(
            command[:4] == ["aws", "s3", "cp"] and "s3://" in command[-1]
            for command in commands
        ))
        head_keys = [
            command[command.index("--key") + 1]
            for command in commands if command[:3] == ["aws", "s3api", "head-object"]
        ]
        self.assertEqual(head_keys, [
            f"{workflow.CHECKPOINT_BASE}/{self.run_id}/best_validation.pt",
            f"{workflow.CHECKPOINT_BASE}/{self.run_id}/best.pt",
        ])

    def test_disabled_validation_does_not_require_validation_checkpoint(self):
        """Offline loss must not require best_validation.pt when validation is off."""
        config = {
            **self.config,
            "validation": {"enabled": False, "fraction": 0.1, "every_n_steps": 200},
        }
        state = self._state(
            config=config,
            best_val_loss=0.4,
            best_success_rate=0.5,
            best_success_step=20,
        )
        with mock.patch.object(workflow, "read_training_checkpoint", return_value=state):
            resume = workflow.prepare_resume(
                journal=self.journal, directory=self.iteration, config=config,
                run_id=self.run_id, root=self.root / "runs")
        self.assertEqual(resume["required_best_files"], ["best.pt"])
        head_keys = [
            call[0][call[0].index("--key") + 1]
            for call in self.journal.calls
            if call[0][:3] == ["aws", "s3api", "head-object"]
        ]
        self.assertEqual(head_keys, [
            f"{workflow.CHECKPOINT_BASE}/{self.run_id}/best.pt",
        ])

    def test_missing_required_best_file_blocks(self):
        state = self._state(best_val_loss=float("inf"), best_success_rate=0.0, best_success_step=10)
        journal = FakeJournal(directory=self.iteration, missing_best={"best.pt"})
        with mock.patch.object(workflow, "read_training_checkpoint", return_value=state), \
                self.assertRaisesRegex(workflow_common.Blocked, "best.pt"):
            workflow.prepare_resume(
                journal=journal, directory=self.iteration, config=self.config,
                run_id=self.run_id, root=self.root / "runs")

    def test_checkpoint_identity_config_and_completion_are_rejected(self):
        cases = (
            (self._state(run_id="other"), "run_id"),
            (self._state(config={"num_steps": 100, "checkpoint": {"save_best": False}}), "config"),
            (self._state(global_step=100), "completed"),
            (self._state(completed=True, rollout_pending=False), "completed"),
        )
        for state, message in cases:
            with self.subTest(message=message), \
                    mock.patch.object(workflow, "read_training_checkpoint", return_value=state), \
                    self.assertRaisesRegex(workflow_common.Blocked, message):
                workflow.prepare_resume(
                    journal=FakeJournal(directory=self.iteration), directory=self.iteration,
                    config=self.config, run_id=self.run_id, root=self.root / "runs")

    def test_completed_checkpoint_with_pending_rollout_is_allowed(self):
        state = self._state(global_step=100, completed=True, rollout_pending=True)
        with mock.patch.object(workflow, "read_training_checkpoint", return_value=state):
            resume = workflow.prepare_resume(
                journal=self.journal, directory=self.iteration, config=self.config,
                run_id=self.run_id, root=self.root / "runs")
        self.assertTrue(resume["rollout_pending"])
        self.assertEqual(resume["global_step"], 100)

    def test_concurrent_or_unresolved_writer_blocks_before_download(self):
        old = self.root / "runs/train/old"
        old.mkdir(parents=True)
        (old / "state.json").write_text(json.dumps({
            "status": "handed_off",
            "remote_run_name": self.run_id,
            "training_launch_requested": True,
        }))
        (old / "manifest.json").write_text(json.dumps({"id": "old"}))
        state = self._state()
        with mock.patch.object(workflow, "read_training_checkpoint", return_value=state), \
                self.assertRaisesRegex(workflow_common.Blocked, "live writer"):
            workflow.prepare_resume(
                journal=self.journal, directory=self.iteration, config=self.config,
                run_id=self.run_id, root=self.root / "runs")
        self.assertEqual(self.journal.calls, [])

    def test_terminal_old_writer_with_report_is_allowed(self):
        old = self.root / "runs/train/old"
        old.mkdir(parents=True)
        (old / "state.json").write_text(json.dumps({
            "status": "handed_off",
            "remote_run_name": self.run_id,
            "training_launch_requested": True,
            "instance_id": 7,
        }))
        (old / "manifest.json").write_text(json.dumps({"id": "old"}))
        run_dir = self.root / ".vast-train-local/nano-pi0-7"
        run_dir.mkdir(parents=True)
        (run_dir / "report.txt").write_text("outcome: success\n")
        state = self._state()
        with mock.patch.object(provision, "REPO", self.root), \
                mock.patch.object(workflow, "read_training_checkpoint", return_value=state):
            resume = workflow.prepare_resume(
                journal=self.journal, directory=self.iteration, config=self.config,
                run_id=self.run_id, root=self.root / "runs")
        self.assertEqual(resume["run_id"], self.run_id)


class ResumeWorkflowTest(unittest.TestCase):
    def test_plan_records_resume_identity_without_cloud_calls(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = root / "train.yaml"
            config.write_text((PROJECT / "configs/vast-train.yaml").read_text())
            with mock.patch.object(workflow, "ROOT", root / "runs"), \
                    mock.patch.object(workflow, "git_preflight", return_value="a" * 40), \
                    mock.patch.object(workflow, "download_resume_checkpoint",
                                      side_effect=AssertionError("cloud download")):
                code = workflow.main(
                    argv=["--config", str(config), "--resume", "run-1", "--plan"])
            self.assertEqual(code, 0)
            iteration = next((root / "runs").glob("train/*"))
            manifest = json.loads((iteration / "manifest.json").read_text())
            self.assertEqual(manifest["resume_run_id"], "run-1")
            self.assertEqual(manifest["resume"]["run_id"], "run-1")
            self.assertEqual(manifest["resume"]["s3_uri"],
                             f"s3://{workflow.BUCKET}/{workflow.CHECKPOINT_BASE}/run-1/latest.pt")

    def test_invalid_resume_checkpoint_blocks_before_rental(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = root / "train.yaml"
            config.write_text((PROJECT / "configs/vast-train.yaml").read_text())
            with mock.patch.object(workflow, "ROOT", root / "runs"), \
                    mock.patch.object(workflow, "git_preflight", return_value="a" * 40), \
                    mock.patch.object(workflow, "local_preflight"), \
                    mock.patch.object(workflow, "prepare_resume",
                                      side_effect=workflow_common.Blocked("bad checkpoint")), \
                    mock.patch.object(workflow, "provision") as rent, \
                    mock.patch.object(sys, "stderr", new_callable=io.StringIO) as stderr:
                code = workflow.main(argv=["--config", str(config), "--resume", "run-1"])
            self.assertEqual(code, 1)
            self.assertIn("bad checkpoint", stderr.getvalue())
            rent.assert_not_called()
            iteration = next((root / "runs").glob("train/*"))
            state = json.loads((iteration / "state.json").read_text())
            self.assertEqual(state["driver_status"], "blocked")

    def test_resume_metadata_reaches_setup_state(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = root / "train.yaml"
            config.write_text((PROJECT / "configs/vast-train.yaml").read_text())
            resume = {"run_id": "run-1", "checkpoint": "resume/latest.pt",
                      "sha256": "b" * 64, "global_step": 10, "rollout_pending": False}
            seen = []

            def fake_provision(*, journal, state, directory, commit, save, branch):
                seen.append(("provision", dict(state)))
                state["instance_id"] = 321
                state["run"] = {"instance_id": 321, "label": "lbl",
                                "offer": {"dph_total": 0.5}, "actual_price": 0.5}
                state["status"] = "setup"
                save()
                return state["run"]

            def fake_setup(*, journal, state, config_path, config_sha256, commit, save, branch):
                seen.append(("setup", dict(state)))
                state["status"] = "ready_to_launch"
                save()

            def fake_launch(*, journal, state, save):
                state["status"] = "awaiting_handoff"
                save()

            def fake_handoff(*, journal, state, save, wait_seconds=690):
                state["status"] = "running"
                save()
                return 0

            with mock.patch.object(workflow, "ROOT", root / "runs"), \
                    mock.patch.object(workflow, "git_preflight", return_value="a" * 40), \
                    mock.patch.object(workflow, "local_preflight"), \
                    mock.patch.object(workflow, "prepare_resume", return_value=resume), \
                    mock.patch.object(workflow, "provision", side_effect=fake_provision), \
                    mock.patch.object(workflow, "setup", side_effect=fake_setup), \
                    mock.patch.object(workflow, "launch", side_effect=fake_launch), \
                    mock.patch.object(workflow, "handoff", side_effect=fake_handoff):
                code = workflow.main(argv=["--config", str(config), "--resume", "run-1"])
            self.assertEqual(code, 0)
            self.assertEqual(seen[0][0], "provision")
            self.assertEqual(seen[0][1]["resume"]["run_id"], "run-1")
            self.assertEqual(seen[1][1]["resume"]["run_id"], "run-1")
            iteration = next((root / "runs").glob("train/*"))
            manifest = json.loads((iteration / "manifest.json").read_text())
            self.assertEqual(manifest["resume"]["sha256"], "b" * 64)
            state = json.loads((iteration / "state.json").read_text())
            self.assertEqual(state["resume"]["run_id"], "run-1")


class ResumeUploadTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.run = {"host": "example", "port": 22, "known_hosts": "hosts"}
        self.local = self.root / "resume/latest.pt"
        self.local.parent.mkdir(parents=True)
        self.local.write_bytes(b"resume-checkpoint")
        self.sha = workflow_common.digest(self.local)
        self.resume = {
            "run_id": "run-1",
            "s3_uri": f"s3://{workflow.BUCKET}/{workflow.CHECKPOINT_BASE}/run-1/latest.pt",
            "checkpoint": "resume/latest.pt",
            "sha256": self.sha,
            "global_step": 12,
            "rollout_pending": False,
        }

    def test_upload_uses_private_control_path_and_verifies_checksum(self):
        journal = mock.Mock()
        journal.run.side_effect = [
            mock.Mock(stdout=""),
            mock.Mock(stdout=f"{self.sha}  /workspace/nano-pi0/.vast-train/resume.pt\n"),
        ]
        setup_run.upload_resume_checkpoint(
            journal=journal, run=self.run, resume=self.resume,
            directory=self.root, log_path=self.root / "setup.log")
        upload = journal.run.call_args_list[0].kwargs["args"]
        self.assertEqual(upload[0], "scp")
        self.assertEqual(upload[-2], str(self.local.resolve()))
        self.assertEqual(upload[-1], "root@example:/workspace/nano-pi0/.vast-train/resume.pt")
        self.assertNotIn("/outputs/", upload[-1])
        verify = journal.run.call_args_list[1].kwargs["args"]
        self.assertEqual(verify[-1], "sha256sum /workspace/nano-pi0/.vast-train/resume.pt")

    def test_upload_rejects_tampered_or_mismatched_local_checkpoint(self):
        self.local.write_bytes(b"tampered")
        journal = mock.Mock()
        with self.assertRaisesRegex(workflow_common.Blocked, "checksum"):
            setup_run.upload_resume_checkpoint(
                journal=journal, run=self.run, resume=self.resume,
                directory=self.root, log_path=self.root / "setup.log")
        journal.run.assert_not_called()

    def test_upload_rejects_remote_checksum_mismatch(self):
        journal = mock.Mock()
        journal.run.side_effect = [
            mock.Mock(stdout=""),
            mock.Mock(stdout="0" * 64 + "  /workspace/nano-pi0/.vast-train/resume.pt\n"),
        ]
        with self.assertRaisesRegex(workflow_common.Blocked, "Uploaded resume"):
            setup_run.upload_resume_checkpoint(
                journal=journal, run=self.run, resume=self.resume,
                directory=self.root, log_path=self.root / "setup.log")

    def test_setup_records_resume_identity_and_uploads_before_launch(self):
        iteration = self.root / "iteration"
        run_dir = iteration / "run"
        run_dir.mkdir(parents=True)
        iteration.joinpath("resume").mkdir(parents=True)
        local = iteration / "resume/latest.pt"
        local.write_bytes(b"resume-checkpoint")
        resume = {**self.resume, "checkpoint": "resume/latest.pt",
                  "sha256": workflow_common.digest(local)}
        config = iteration / "inputs/000-train.yaml"
        config.parent.mkdir(parents=True)
        config.write_bytes((PROJECT / "configs/vast-train.yaml").read_bytes())
        config_sha = workflow_common.digest(config)
        run = {
            "instance_id": 321, "label": "nano-pi0-train-test", "host": "example",
            "port": 22, "known_hosts": str(run_dir / "known_hosts"),
            "offer": {"id": 7, "machine_id": 8, "dph_total": 0.5},
            "actual_price": 0.5, "run_dir": str(run_dir),
        }
        state = {"run": run, "resume": resume}
        journal = mock.Mock()
        journal.directory = iteration
        seen = []

        def fake_run(*, args, **kwargs):
            seen.append(args)
            if args[0] == "ssh" and args[-1] == "bash -s":
                return mock.Mock(stdout="", stderr="")
            if args[0] == "scp":
                return mock.Mock(stdout="", stderr="")
            if args[0] == "ssh" and "train-config.yaml" in args[-1]:
                return mock.Mock(stdout=f"{config_sha}  -\n", stderr="")
            if args[0] == "ssh" and "resume.pt" in args[-1]:
                return mock.Mock(stdout=f"{resume['sha256']}  -\n", stderr="")
            raise AssertionError(f"unexpected command: {args}")

        journal.run.side_effect = fake_run
        lease = {"INDEX": 0, "SSH_SESSION": "ssh", "TB_SESSION": "tb",
                 "TB_PORT": 6006, "LOCAL_OWNER_FILE": "/tmp/owner"}
        with mock.patch.object(setup_run, "transfer_secrets"), \
                mock.patch.object(setup_run, "prepare_dataset"), \
                mock.patch.object(setup_run, "verify_vlm"), \
                mock.patch.object(setup_run, "allocate_lease", return_value=lease):
            setup_run.setup(
                journal=journal, state=state, config_path=config,
                config_sha256=config_sha, commit="a" * 40,
                save=mock.Mock(), branch="main")
        destinations = [args[-1] for args in seen if args[0] == "scp"]
        self.assertIn("root@example:/workspace/nano-pi0/.vast-train/resume.pt", destinations)
        values = dict(token.split("=", 1) for token in shlex.split(
            (run_dir / "setup.env").read_text()))
        self.assertEqual(values["RESUME_RUN_ID"], "run-1")
        self.assertEqual(values["RESUME_SHA256"], resume["sha256"])
        self.assertEqual(values["RESUME_GLOBAL_STEP"], "12")
        self.assertEqual(values["RESUME_ROLLOUT_PENDING"], "no")
        self.assertEqual(state["resume"]["remote_path"], setup_run.REMOTE_RESUME_CHECKPOINT)


if __name__ == "__main__":
    unittest.main()
