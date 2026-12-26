"""Dependency-light checks for the Vast prompt and helper workflow."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

PROJECT = Path(__file__).resolve().parents[1]
SCRIPTS = PROJECT / ".agents/commands/vast-train/scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import backup
import create_request
import hardware_gate
import provision
import s3_presign
import setup_run
import ssh_endpoint
import workflow
import workflow_common


class PromptAndSyntaxTest(unittest.TestCase):
    def test_prompt_and_2a_2b_helpers_exist(self):
        settings = json.loads((PROJECT / ".pi/settings.json").read_text())
        self.assertIn("../.agents/commands", settings["prompts"])
        self.assertTrue((PROJECT / ".agents/commands/vast-train.md").is_file())
        for name in ("workflow.py", "workflow_common.py", "provision.py", "setup_run.py",
                     "s3_presign.py", "create_request.py", "ssh_endpoint.py", "hardware_gate.py",
                     "backup.py", "verify-vlm.py", "hardware-probe.sh", "network-gate.sh",
                     "git-preflight.sh", "remote-setup.sh", "verify-dataset.sh", "runner.sh",
                     "start-services.sh", "ckpt-bkp-wrapper.sh", "local-watcher.sh",
                     "check-handoff.py", "local-wrapper-lease.sh"):
            self.assertTrue((SCRIPTS / name).is_file(), name)

    def test_no_old_toy_act_or_resume_references(self):
        for path in [PROJECT / ".agents/commands/vast-train.md", *sorted(SCRIPTS.iterdir())]:
            if not path.is_file() or path.suffix not in {".md", ".py", ".sh"}:
                continue
            text = path.read_text()
            for needle in ("toy-act", "act_v2", "act-v2", "--resume"):
                self.assertNotIn(needle, text, f"{path} contains {needle}")

    def test_shell_scripts_parse(self):
        for path in sorted(SCRIPTS.glob("*.sh")):
            result = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, f"{path}: {result.stderr}")


class WorkflowArgumentTest(unittest.TestCase):
    def test_config_is_required(self):
        with self.assertRaises(SystemExit):
            workflow.parse_args(argv=[])

    def test_resume_flag_is_rejected(self):
        with self.assertRaises(SystemExit):
            workflow.parse_args(argv=["--config", "configs/train.yaml", "--resume", "i1234567890ab"])

    def test_plan_and_branch_parse(self):
        args = workflow.parse_args(argv=["--config", "configs/train.yaml", "--plan", "--branch", "main"])
        self.assertTrue(args.plan)
        self.assertEqual(args.branch, "main")


class PlanCoreTest(unittest.TestCase):
    def _config_copy(self, directory: Path, *, resume_from: str = "null") -> Path:
        text = (PROJECT / "configs/train.yaml").read_text()
        text = text.replace("resume_from: null", f"resume_from: {resume_from}")
        path = directory / "train.yaml"
        path.write_text(text)
        return path

    def test_plan_rejects_mutable_revision(self):
        with tempfile.TemporaryDirectory() as temp:
            config = self._config_copy(Path(temp))
            revision = workflow.yaml.safe_load(config.read_text())["vlm"]["revision"]
            config.write_text(config.read_text().replace(revision, "main"))
            with self.assertRaisesRegex(workflow_common.Blocked, "vlm.revision"):
                workflow.validate_training_config(config_path=config)

    def test_plan_cli_snapshots_without_cloud_calls(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = self._config_copy(root)
            with mock.patch.object(workflow, "ROOT", root / "runs"), \
                    mock.patch.object(workflow, "git_preflight", return_value="a" * 40):
                code = workflow.main(argv=["--config", str(config), "--plan"])
            self.assertEqual(code, 0)
            iterations = list((root / "runs").glob("train/*"))
            self.assertEqual(len(iterations), 1)
            iteration = iterations[0]
            manifest = json.loads((iteration / "manifest.json").read_text())
            self.assertEqual(manifest["git_commit"], "a" * 40)
            snapshot = iteration / manifest["config"]
            self.assertTrue(snapshot.is_file())
            self.assertEqual(workflow_common.digest(snapshot), manifest["config_sha256"])
            self.assertEqual(json.loads((iteration / "state.json").read_text())["status"], "planned")
            self.assertTrue((iteration / "summary.txt").is_file())

    def test_resume_from_checkpoint_is_rejected_for_fresh_runs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = self._config_copy(root, resume_from="outputs/checkpoints/old/latest.pt")
            directory = root / "iteration"
            directory.mkdir()
            with mock.patch.object(workflow, "git_preflight", return_value="a" * 40):
                with self.assertRaisesRegex(workflow_common.Blocked, "resume_from"):
                    workflow.create_iteration(directory=directory, source=config,
                                              journal=workflow.Journal(directory=directory),
                                              expected_commit=None, branch="main")

    def test_non_plan_runs_full_workflow_with_mocked_stages(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = self._config_copy(root)
            calls = []

            def fake_preflight(journal):
                calls.append("preflight")

            def fake_provision(*, journal, state, directory, commit, save, branch):
                calls.append("provision")
                state["instance_id"] = 321
                state["run"] = {"instance_id": 321, "label": "nano-pi0-train-test",
                                "offer": {"dph_total": 0.5}, "actual_price": 0.5}
                state["status"] = "setup"
                save()
                return state["run"]

            def fake_setup(*, journal, state, config_path, commit, save, branch):
                calls.append("setup")
                state["status"] = "ready_to_launch"
                save()

            def fake_launch(*, journal, state, save):
                calls.append("launch")
                state["status"] = "awaiting_handoff"
                save()

            def fake_handoff(*, journal, state, save, wait_seconds=690):
                calls.append("handoff")
                if wait_seconds:
                    state["status"] = "running"
                    save()
                return 0

            with mock.patch.object(workflow, "ROOT", root / "runs"), \
                    mock.patch.object(workflow, "git_preflight", return_value="b" * 40), \
                    mock.patch.object(workflow, "local_preflight", side_effect=fake_preflight), \
                    mock.patch.object(workflow, "provision", side_effect=fake_provision), \
                    mock.patch.object(workflow, "setup", side_effect=fake_setup), \
                    mock.patch.object(workflow, "launch", side_effect=fake_launch), \
                    mock.patch.object(workflow, "handoff", side_effect=fake_handoff):
                code = workflow.main(argv=["--config", str(config)])
            self.assertEqual(code, 0)
            self.assertEqual(calls, ["preflight", "provision", "setup", "launch",
                                     "handoff", "handoff"])
            iteration = next((root / "runs").glob("train/*"))
            state = json.loads((iteration / "state.json").read_text())
            self.assertEqual(state["driver_status"], "handed_off")
            self.assertEqual(state["instance_id"], 321)

    def _fake_provision_state(self, *, state, save):
        state["instance_id"] = 321
        state["run"] = {"instance_id": 321, "label": "nano-pi0-train-test",
                        "offer": {"dph_total": 0.5}, "actual_price": 0.5}
        state["attempts"] = [{"instance_id": 321, "label": "nano-pi0-train-test",
                              "status": "accepted"}]
        state["status"] = "setup"
        save()
        return state["run"]

    def test_setup_failure_destroys_unlaunched_instance(self):
        self._check_setup_cleanup(error=workflow_common.Blocked("setup failed"), code=1, status="blocked")

    def test_setup_interrupt_destroys_unlaunched_instance(self):
        self._check_setup_cleanup(error=KeyboardInterrupt(), code=130, status="interrupted")

    def _check_setup_cleanup(self, *, error, code, status):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = self._config_copy(root)
            calls = []

            def fake_preflight(journal):
                calls.append("preflight")

            def fake_provision(*, journal, state, directory, commit, save, branch):
                calls.append("provision")
                return self._fake_provision_state(state=state, save=save)

            def fake_setup(*, journal, state, config_path, commit, save, branch):
                calls.append("setup")
                raise error

            def fake_cleanup(*, journal, state, save):
                calls.append("cleanup")
                state["failure_cleanup"] = "removed_and_verified"
                save()
                return "removed_and_verified"

            with mock.patch.object(workflow, "ROOT", root / "runs"), \
                    mock.patch.object(workflow, "git_preflight", return_value="c" * 40), \
                    mock.patch.object(workflow, "local_preflight", side_effect=fake_preflight), \
                    mock.patch.object(workflow, "provision", side_effect=fake_provision), \
                    mock.patch.object(workflow, "setup", side_effect=fake_setup), \
                    mock.patch.object(workflow, "cleanup_unlaunched", side_effect=fake_cleanup):
                result = workflow.main(argv=["--config", str(config)])
            self.assertEqual(result, code)
            self.assertEqual(calls, ["preflight", "provision", "setup", "cleanup"])
            iteration = next((root / "runs").glob("train/*"))
            state = json.loads((iteration / "state.json").read_text())
            self.assertEqual(state["driver_status"], status)
            self.assertEqual(state["failure_cleanup"], "removed_and_verified")

    def test_failure_after_launch_intent_does_not_destroy_instance(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = self._config_copy(root)

            def fake_preflight(journal):
                pass

            def fake_provision(*, journal, state, directory, commit, save, branch):
                return self._fake_provision_state(state=state, save=save)

            def fake_setup(*, journal, state, config_path, commit, save, branch):
                state["status"] = "ready_to_launch"
                save()

            def fake_launch(*, journal, state, save):
                state["training_launch_requested"] = True
                save()
                raise workflow_common.Blocked("launch failed after intent")

            with mock.patch.object(workflow, "ROOT", root / "runs"), \
                    mock.patch.object(workflow, "git_preflight", return_value="d" * 40), \
                    mock.patch.object(workflow, "local_preflight", side_effect=fake_preflight), \
                    mock.patch.object(workflow, "provision", side_effect=fake_provision), \
                    mock.patch.object(workflow, "setup", side_effect=fake_setup), \
                    mock.patch.object(workflow, "launch", side_effect=fake_launch), \
                    mock.patch.object(workflow, "cleanup_unlaunched") as cleanup:
                code = workflow.main(argv=["--config", str(config)])
            self.assertEqual(code, 1)
            cleanup.assert_not_called()
            iteration = next((root / "runs").glob("train/*"))
            state = json.loads((iteration / "state.json").read_text())
            self.assertTrue(state["training_launch_requested"])
            self.assertNotIn("failure_cleanup", state)

    def test_cleanup_unlaunched_destroys_exact_attempt(self):
        state = {"attempts": [{"instance_id": 42, "label": "lbl", "status": "accepted"}]}
        with mock.patch.object(provision, "destroy_provisional") as destroy:
            result = provision.cleanup_unlaunched(
                journal=mock.Mock(), state=state, save=mock.Mock())
        self.assertEqual(result, "removed_and_verified")
        destroy.assert_called_once()
        self.assertEqual(destroy.call_args.kwargs["attempt"], state["attempts"][0])

    def test_cleanup_unlaunched_refuses_after_launch_intent(self):
        with self.assertRaises(workflow_common.Blocked):
            provision.cleanup_unlaunched(
                journal=mock.Mock(), state={"training_launch_requested": True},
                save=mock.Mock())

    def test_redact_hides_hf_token(self):
        with mock.patch.dict(os.environ, {"HF_TOKEN_TRANSFER": "hf_secret_value_123"}):
            self.assertNotIn("hf_secret_value_123",
                             workflow_common.redact("HF_TOKEN_TRANSFER=hf_secret_value_123"))


class ProvisioningUnitTest(unittest.TestCase):
    def _offer(self, **overrides):
        offer = {
            "id": 123, "machine_id": 456, "cpu_name": "AMD EPYC 9005 Series",
            "gpu_name": "RTX 4090", "num_gpus": 1, "rentable": True,
            "verification": "verified", "gpu_display_active": False,
            "gpu_ram": 24564, "gpu_max_power": 450, "compute_cap": 890,
            "cpu_cores_effective": 32, "cpu_ram": 128000, "pci_gen": 4,
            "pcie_bw": 25, "inet_down": 1000, "inet_up": 500, "reliability": 0.999,
            "disk_space": 120, "dph_total": 0.5, "disk_bw": 1000,
        }
        offer.update(overrides)
        return offer

    def test_shortlist_filters_and_ranks_offers(self):
        good = self._offer()
        expensive = self._offer(id=2, machine_id=457, dph_total=1.5)
        quarantined = self._offer(id=3, machine_id=458)
        wrong_gpu = self._offer(id=4, machine_id=459, gpu_name="RTX 3090")
        chosen = provision.shortlist(
            offers=[expensive, wrong_gpu, good, quarantined],
            quarantine={"458": 1_000_000_000.0}, epoch=1_000_000_000.0)
        self.assertEqual([offer["id"] for offer in chosen], [123])

    def test_hardware_gate_accepts_valid_probe(self):
        offer = self._offer()
        probe = {
            "cpu_model": "AMD EPYC 9005 Series",
            "physical_cores": 32, "logical_cpus": 32, "cpu_quota": None,
            "memory_bytes": 128_000_000_000, "workspace_available_bytes": 200_000_000_000,
            "gpus": [{"name": "NVIDIA GeForce RTX 4090", "memory_mib": 24564,
                      "power_watts": 450, "pcie_gen": 4, "pcie_width": 16,
                      "pcie_h2d_gbps": 25, "sw_thermal_slowdown": "Not Active",
                      "sw_power_cap": "Not Active", "thermal_slowdown": "Not Active", "power_brake_slowdown": "Not Active"}],
        }
        report = hardware_gate.evaluate(probe=probe, offer=offer)
        self.assertTrue(report["passed"], report["failures"])

    def test_ssh_endpoint_validates_bindings(self):
        record = {"ports": {"22/tcp": [{"HostPort": "2222"}]},
                  "public_ipaddr": "8.8.8.8"}
        self.assertEqual(ssh_endpoint.candidates(record), [{"host": "8.8.8.8", "port": 2222}])
        with self.assertRaises(workflow_common.Blocked):
            ssh_endpoint.candidates({"ports": {"22/tcp": [{"HostPort": "bad"}]},
                                     "public_ipaddr": "8.8.8.8"})

    def test_create_response_classification(self):
        created = create_request.classify_response(
            status=200, body=b'{"success": true, "new_contract": 123}')
        self.assertEqual(created["outcome"], "created")
        self.assertEqual(created["instance_id"], 123)
        unknown = create_request.classify_response(status=500, body=b"{}")
        self.assertEqual(unknown["outcome"], "unknown")
        self.assertEqual(unknown["reason"], "http_error")

    def test_receipt_label_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "create-nano-pi0-train-abc.json"
            path.write_text(json.dumps({"label": "wrong-label"}))
            with self.assertRaises(workflow_common.Blocked):
                provision._read_receipt(path=path)

    def test_created_instance_requires_exact_label(self):
        journal = mock.Mock()
        with mock.patch.object(provision, "instances", return_value=[
                {"id": 99, "label": "different-label"}]):
            with self.assertRaisesRegex(workflow_common.Blocked, "label differs"):
                provision._wait_for_created_instance(
                    journal=journal, attempt={"label": "nano-pi0-train-abc"}, identity=99)

    def test_dataset_manifest_hashes_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "nested").mkdir()
            (root / "a.hdf5").write_bytes(b"abc")
            (root / "nested" / "b.txt").write_text("hello")
            manifest = setup_run.dataset_manifest(root)
            self.assertEqual(set(manifest["files"]), {"a.hdf5", "nested/b.txt"})
            self.assertEqual(manifest["files"]["a.hdf5"]["bytes"], 3)

    def test_backup_waits_for_checkpoint_and_tensorboard_before_discovery(self):
        with tempfile.TemporaryDirectory() as temp:
            project = Path(temp)
            config = project / ".vast-train/train-config.yaml"
            config.parent.mkdir(parents=True)
            config.write_text(
                "checkpoint:\n  save_dir: outputs/checkpoints\n"
                "tensorboard:\n  log_dir: outputs/tensorboard\n")
            run_id = "2026-01-01_00-00-00-000000"
            tensorboard = project / "outputs/tensorboard" / run_id / "train"
            tensorboard.mkdir(parents=True)
            (tensorboard / "events.out.tfevents.test").write_bytes(b"x")
            with mock.patch.object(backup, "REPO", project):
                # TensorBoard-only output must not mark the run ready.
                with self.assertRaises(RuntimeError):
                    backup.discover(config_path=config)
                checkpoint = project / "outputs/checkpoints" / run_id
                checkpoint.mkdir(parents=True)
                (checkpoint / "latest.pt").write_bytes(b"x")
                self.assertEqual(backup.discover(config_path=config), run_id)
                second = project / "outputs/checkpoints/2026-01-02_00-00-00-000000"
                second.mkdir(parents=True)
                (second / "latest.pt").write_bytes(b"x")
                second_tb = project / "outputs/tensorboard/2026-01-02_00-00-00-000000/train"
                second_tb.mkdir(parents=True)
                (second_tb / "events.out.tfevents.test").write_bytes(b"x")
                with self.assertRaises(RuntimeError):
                    backup.discover(config_path=config)

    def test_local_preflight_reports_missing_bucket_clearly(self):
        journal = mock.Mock()
        journal.directory = Path("/tmp")
        journal.run.side_effect = [
            mock.Mock(),  # aws sts
            mock.Mock(returncode=1, stderr="aws: [ERROR]: (404) Not Found"),
        ]
        with mock.patch.object(provision.shutil, "which", return_value="/bin/tool"), \
                mock.patch.object(provision, "instances", return_value=[]), \
                mock.patch.object(provision, "verify_s3_access") as verify_mock:
            with self.assertRaisesRegex(workflow_common.Blocked, "does not exist"):
                provision.local_preflight(journal)
            verify_mock.assert_not_called()

    def _run_cleanup_probe(self, *, verified: str, override: str) -> str:
        script = (SCRIPTS / "local-watcher.sh").read_text()
        start = script.index("cleanup() {")
        end = script.index("\nwrite_report() {", start)
        cleanup = script[start:end]
        harness = f"""
log() {{ :; }}
instance_status() {{ echo absent; }}
timeout() {{ echo destroy-called; return 0; }}
{cleanup}
OUTCOME=success
SUCCESS_BACKUP_VERIFIED={verified}
DESTROY_ON_BACKUP_FAILURE={override}
RUN_STARTED=yes
TERMINAL_CONFIRMED=yes
WATCHER_DRY_RUN=no
INSTANCE_ID=123
INSTANCE_LABEL=test
OWNER_FILE=
LOG=/dev/stdout
cleanup
printf 'STATUS=%s' "$CLEANUP_STATUS"
"""
        result = subprocess.run(["bash", "-c", harness], capture_output=True, text=True, check=True)
        return result.stdout

    def test_watcher_refuses_cleanup_when_backup_verification_failed(self):
        script = (SCRIPTS / "local-watcher.sh").read_text()
        self.assertNotIn('verify_run "$RUN_NAME" || true', script)
        output = self._run_cleanup_probe(verified="no", override="no")
        self.assertIn("STATUS=refused_verification_failed", output)
        self.assertNotIn("destroy-called", output)

    def test_watcher_allows_cleanup_after_verified_backup(self):
        output = self._run_cleanup_probe(verified="yes", override="no")
        self.assertIn("STATUS=destroyed_and_verified", output)
        self.assertIn("destroy-called", output)

    def test_watcher_allows_cleanup_override(self):
        output = self._run_cleanup_probe(verified="no", override="yes")
        self.assertIn("STATUS=destroyed_and_verified", output)
        self.assertIn("destroy-called", output)

    def _run_start_services(self, *, curl_ok: bool, runner_exits: bool = False) -> tuple[int, Path]:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        project = root / "project"
        (project / ".vast-train/state").mkdir(parents=True)
        (project / ".vast-train/logs").mkdir(parents=True)
        (project / ".vast-train/train-config.yaml").write_text("tensorboard: {log_dir: outputs/tensorboard}\n")
        bin_dir = root / "bin"
        bin_dir.mkdir()
        tmux_state = root / "tmux"
        tmux_state.mkdir()
        uv = bin_dir / "uv"
        uv.write_text('#!/usr/bin/env bash\necho "$LOG_PATH"\n')
        uv.chmod(0o755)
        curl = bin_dir / "curl"
        curl.write_text("#!/usr/bin/env bash\nexit " + ("0" if curl_ok else "1") + "\n")
        curl.chmod(0o755)
        tmux = bin_dir / "tmux"
        tmux.write_text(
            "#!/usr/bin/env bash\n"
            "if [ \"$1\" = has-session ]; then\n"
            "  name=\"${3#=}\"; test -f \"$TMUX_STATE/$name\"\n"
            "elif [ \"$1\" = new-session ]; then\n"
            "  name=\"${4:-}\"\n"
            '  if [[ $name == tensorboard && ${13} != "$LOG_PATH" ]]; then exit 1; fi\n'
            '  if [[ $name == train && $RUNNER_EXITS == yes ]]; then exit 0; fi\n'
            '  touch "$TMUX_STATE/$name"\n'
            "fi\n")
        tmux.chmod(0o755)
        script = (SCRIPTS / "start-services.sh").read_text()
        script = script.replace("/workspace/nano-pi0", str(project))
        script = script.replace("/root/.local/bin/uv", "uv")
        script = script.replace("sleep 5", "sleep 0").replace("sleep 1", "sleep 0")
        script = script.replace("seq 1 12", "seq 1 2")
        script_path = root / "start-services.sh"
        script_path.write_text(script)
        env = dict(os.environ,
                   PATH=f"{bin_dir}:{os.environ['PATH']}",
                   LOG_PATH="outputs/run's logs $(exit 1)",
                   RUNNER_EXITS="yes" if runner_exits else "no",
                   TMUX_STATE=str(tmux_state))
        result = subprocess.run(["bash", str(script_path)], env=env, capture_output=True, text=True)
        return result.returncode, project / ".vast-train/state/failed"

    def test_start_services_failure_writes_failed_marker(self):
        code, failed = self._run_start_services(curl_ok=False)
        self.assertNotEqual(code, 0)
        self.assertTrue(failed.is_file())
        self.assertIn("failed launch", failed.read_text())

    def test_runner_disappears_before_writing_status(self):
        code, failed = self._run_start_services(curl_ok=True, runner_exits=True)
        self.assertNotEqual(code, 0)
        self.assertIn("failed launch", failed.read_text())

    def test_start_services_success_leaves_no_failed_marker(self):
        code, failed = self._run_start_services(curl_ok=True)
        self.assertEqual(code, 0)
        self.assertFalse(failed.exists())

    def test_launch_ssh_failure_best_effort_writes_remote_failed_marker(self):
        journal = mock.Mock()
        journal.run.side_effect = [workflow_common.Blocked("ssh launch failed"), mock.Mock()]
        with tempfile.TemporaryDirectory() as temp:
            state = {"run": {"host": "h", "port": 1, "known_hosts": "/tmp/known",
                             "run_dir": temp},
                     "status": "awaiting_handoff", "training_launch_requested": True}
            with mock.patch.object(setup_run, "ensure_forwarding"), \
                    mock.patch.object(setup_run, "ensure_watcher") as watcher:
                watcher.return_value.poll.return_value = None
                with self.assertRaises(workflow_common.Blocked):
                    setup_run.launch(journal=journal, state=state, save=mock.Mock())
        self.assertEqual(journal.run.call_count, 2)
        fallback = journal.run.call_args.kwargs["args"][-1]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fallback = fallback.replace("/workspace/nano-pi0/.vast-train/state", temp)
            for name in ("runner-requested", "run-status", "completed", "failed"):
                marker = root / name
                marker.write_text("original")
                subprocess.run(["bash", "-c", fallback], check=False)
                self.assertEqual(marker.read_text(), "original")
                marker.unlink()
                self.assertFalse((root / "failed").exists())
            subprocess.run(["bash", "-c", fallback], check=True)
            self.assertIn("failed launch driver", (root / "failed").read_text())

    def test_presign_has_expected_host_and_signature(self):
        url = s3_presign.presign(
            method="PUT", bucket="nano-pi0", key="runs/.netgate/test", region="ap-south-1",
            credentials={"AWS_ACCESS_KEY_ID": "AKID", "AWS_SECRET_ACCESS_KEY": "SECRET"})
        self.assertTrue(url.startswith(
            "https://nano-pi0.s3.ap-south-1.amazonaws.com/runs/.netgate/test?"))
        self.assertIn("X-Amz-Algorithm=AWS4-HMAC-SHA256", url)
        self.assertIn("X-Amz-Signature=", url)


if __name__ == "__main__":
    unittest.main()
