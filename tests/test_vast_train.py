"""Dependency-light checks for the Vast prompt and helper workflow."""

import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import h5py
import numpy as np
import yaml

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
import verify_dataset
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
                     "git-preflight.sh", "remote-setup.sh", "verify-dataset.sh", "verify_dataset.py", "runner.sh",
                     "start-services.sh", "ckpt-bkp-wrapper.sh", "local-watcher.sh",
                     "check-handoff.py", "local-wrapper-lease.sh"):
            self.assertTrue((SCRIPTS / name).is_file(), name)

    def test_no_retired_cli_references(self):
        for path in [PROJECT / ".agents/commands/vast-train.md", *sorted(SCRIPTS.iterdir())]:
            if not path.is_file() or path.suffix not in {".md", ".py", ".sh"}:
                continue
            text = path.read_text()
            for needle in ("toy-act", "act_v2", "act-v2"):
                self.assertNotIn(needle, text, f"{path} contains {needle}")

    def test_shell_scripts_parse(self):
        for path in sorted(SCRIPTS.glob("*.sh")):
            result = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, f"{path}: {result.stderr}")


class WorkflowArgumentTest(unittest.TestCase):
    def test_config_is_required(self):
        with self.assertRaises(SystemExit):
            workflow.parse_args(argv=[])

    def test_unknown_flag_is_rejected(self):
        with self.assertRaises(SystemExit):
            workflow.parse_args(argv=["--config", "configs/train.yaml", "--unknown", "value"])

    def test_plan_and_branch_parse(self):
        args = workflow.parse_args(argv=["--config", "configs/train.yaml", "--plan", "--branch", "main"])
        self.assertTrue(args.plan)
        self.assertEqual(args.branch, "main")


class PlanCoreTest(unittest.TestCase):
    def _config_copy(self, directory: Path) -> Path:
        path = directory / "train.yaml"
        path.write_text((PROJECT / "configs/train.yaml").read_text())
        return path

    def test_dataloader_manifest_plan_binds_schedule_and_exact_bytes(self):
        config = workflow.validate_training_config(
            config_path=PROJECT / "configs/benchmark-dataloader.yaml")
        self.assertEqual(len(config["cases"]), 14)
        self.assertEqual(config["steps_per_case"], 800)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "benchmark-dataloader.yaml"
            path.write_bytes((PROJECT / "configs/benchmark-dataloader.yaml").read_bytes())
            self.assertEqual(
                len(workflow.validate_training_config(config_path=path)["cases"]), 14)
            path.write_bytes(b"# drift\n" + path.read_bytes())
            with self.assertRaisesRegex(workflow_common.Blocked, "byte-identical"):
                workflow.validate_training_config(config_path=path)

    def test_plan_rejects_mutable_revision(self):
        with tempfile.TemporaryDirectory() as temp:
            config = self._config_copy(Path(temp))
            revision = workflow.yaml.safe_load(config.read_text())["vlm"]["revision"]
            config.write_text(config.read_text().replace(revision, "main"))
            with self.assertRaisesRegex(workflow_common.Blocked, "vlm.revision"):
                workflow.validate_training_config(config_path=config)

    def test_plan_rejects_unsupported_dataset_root(self):
        with tempfile.TemporaryDirectory() as temp:
            config = self._config_copy(Path(temp))
            settings = workflow.yaml.safe_load(config.read_text())
            settings["dataset"]["root"] = "datasets/other"
            config.write_text(workflow.yaml.safe_dump(settings))
            with self.assertRaisesRegex(workflow_common.Blocked, "dataset.root"):
                workflow.validate_training_config(config_path=config)

    def test_feature_cache_extraction_config_is_accepted_on_vast(self):
        """Example feature cache configs pass pre-rental validation for on-instance extraction."""
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "train.yaml"
            settings = yaml.safe_load((PROJECT / "configs/train.yaml").read_text())
            settings["vlm_feature_cache"] = {
                "enabled": True,
                "directory": "outputs/features",
                "shard_rows": 4096,
                "gpu_resident": True,
            }
            path.write_text(yaml.safe_dump(settings))
            config = workflow.validate_training_config(config_path=path)
        self.assertTrue(config["vlm_feature_cache"]["enabled"])

    def test_retired_rollout_benchmark_is_blocked_before_rental(self):
        """The old training-loop benchmark cannot rent a machine after scoring removal."""
        config = PROJECT / "configs/benchmark-rollouts.yaml"
        with self.assertRaisesRegex(workflow_common.Blocked, "benchmark-rollouts"):
            workflow.validate_training_config(config_path=config)

    def test_incompatible_benchmark_pins_block_before_local_preflight(self):
        for suite in ("evaluation", "followup"):
            source = PROJECT / f"configs/benchmark-{suite}.yaml"
            with (
                self.subTest(suite=suite),
                tempfile.TemporaryDirectory() as temp,
                mock.patch.object(workflow, "ROOT", Path(temp) / "runs"),
                mock.patch.object(workflow, "git_preflight", return_value="a" * 40),
                mock.patch.object(workflow, "local_preflight") as preflight,
                mock.patch.object(workflow, "provision") as provision_run,
                mock.patch.object(sys, "stderr", new_callable=io.StringIO) as stderr,
            ):
                self.assertEqual(workflow.main(argv=["--config", str(source)]), 1)
                self.assertIn(f"format_version 8; expected {workflow.FORMAT_VERSION}", stderr.getvalue())
                preflight.assert_not_called()
                provision_run.assert_not_called()

    def test_unknown_benchmark_pin_is_not_assumed_incompatible(self):
        workflow.check_benchmark_pin("a" * 64)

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

    def test_non_plan_runs_full_workflow_with_mocked_stages(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = self._config_copy(root)
            calls = []

            def fake_preflight(journal, *, config):
                calls.append("preflight")

            def fake_provision(*, journal, state, directory, commit, save, branch):
                calls.append("provision")
                state["instance_id"] = 321
                state["run"] = {"instance_id": 321, "label": "nano-pi0-train-test",
                                "offer": {"dph_total": 0.5}, "actual_price": 0.5}
                state["status"] = "setup"
                save()
                return state["run"]

            def fake_setup(*, journal, state, config_path, config_sha256, commit, save, branch):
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

            def fake_preflight(journal, *, config):
                calls.append("preflight")

            def fake_provision(*, journal, state, directory, commit, save, branch):
                calls.append("provision")
                return self._fake_provision_state(state=state, save=save)

            def fake_setup(*, journal, state, config_path, config_sha256, commit, save, branch):
                calls.append("setup")
                raise error

            def fake_cleanup(*, journal, state, save):
                calls.append("cleanup")
                state['attempts'][-1]['status'] = 'removed'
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

            def fake_preflight(journal, *, config):
                pass

            def fake_provision(*, journal, state, directory, commit, save, branch):
                return self._fake_provision_state(state=state, save=save)

            def fake_setup(*, journal, state, config_path, config_sha256, commit, save, branch):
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

    def test_dataset_manifest_hashes_only_configured_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "nested").mkdir()
            (root / "a.hdf5").write_bytes(b"abc")
            (root / "unused.hdf5").write_bytes(b"unused")
            (root / "nested" / "b.txt").write_text("hello")
            manifest = setup_run.dataset_manifest(
                {"first": root / "a.hdf5"}, local_root=root)
            self.assertEqual(set(manifest["files"]), {"a.hdf5"})
            self.assertEqual(manifest["files"]["a.hdf5"]["bytes"], 3)

    def test_dataset_transfer_limits_upload_and_download_to_configured_files(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            root = base / "dataset"
            root.mkdir()
            configured_file = root / "a_demo.hdf5"
            configured_file.write_bytes(b"abc")
            (root / "unused_demo.hdf5").write_bytes(b"unused")
            configured = {"first": configured_file}

            manifest = setup_run.dataset_manifest(configured, local_root=root)
            journal = mock.Mock()
            journal.directory = base
            setup_run.upload_dataset(
                journal=journal,
                local_root=root,
                manifest=manifest,
                manifest_path=base / "manifest.json",
            )
            sync_args = journal.run.call_args_list[0].kwargs["args"]
            self.assertIn("a_demo.hdf5", sync_args)
            self.assertNotIn("unused_demo.hdf5", sync_args)

            journal = mock.Mock()
            journal.directory = base
            run = {
                "run_dir": str(base),
                "host": "h",
                "port": 22,
                "known_hosts": str(base / "known_hosts"),
            }
            config = {"dataset": {"root": "dataset", "tasks": ["first"]}}
            with mock.patch.object(setup_run, "REPO", base), \
                    mock.patch.object(setup_run, "DATASET_PATH", "dataset"), \
                    mock.patch.object(setup_run, "dataset_paths", return_value=configured):
                setup_run.prepare_dataset(
                    journal=journal, run=run, directory=base, config=config)
            download_script = journal.run.call_args_list[3].kwargs["input_text"]
            self.assertIn("a_demo.hdf5", download_script)
            self.assertNotIn("unused_demo.hdf5", download_script)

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
            config = {"dataset": {"root": provision.DATASET_PATH, "tasks": ["pick_up_bowl"]}}
            with self.assertRaisesRegex(workflow_common.Blocked, "does not exist"):
                provision.local_preflight(journal, config=config)
            verify_mock.assert_not_called()

    def _run_cleanup_probe(self, *, verified: str, override: str, label: str = 'test') -> str:
        script = (SCRIPTS / "local-watcher.sh").read_text()
        start = script.index("cleanup() {")
        end = script.index("\nwrite_report() {", start)
        cleanup = script[start:end]
        status = script[script.index('instance_status() {'):script.index('probe() {')]
        harness = f"""
log() {{ :; }}
{status}
timeout() {{
  if [[ $* == *'show instances'* ]]; then
    if [[ $removed == yes ]]; then echo '[]'; else echo '[{{"id":123,"label":"{label}"}}]'; fi
  else
    removed=yes
    echo destroy-called
  fi
}}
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

    def test_watcher_rejects_mismatched_rental_label(self):
        output = self._run_cleanup_probe(verified='yes', override='no', label='other')
        self.assertIn('STATUS=refused_identity_unverified', output)
        self.assertNotIn('destroy-called', output)

    def test_watcher_allows_cleanup_after_verified_backup(self):
        output = self._run_cleanup_probe(verified="yes", override="no")
        self.assertIn("STATUS=destroyed_and_verified", output)
        self.assertIn("destroy-called", output)

    def test_watcher_allows_cleanup_override(self):
        output = self._run_cleanup_probe(verified="no", override="yes")
        self.assertIn("STATUS=destroyed_and_verified", output)
        self.assertIn("destroy-called", output)

    def _run_start_services(
            self,
            *,
            curl_ok: bool,
            runner_exits: bool = False,
            tensorboard: bool = True) -> tuple[int, Path]:
        """Run the remote launcher against stub sessions and a configurable dashboard."""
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
                   TB_ENABLED="yes" if tensorboard else "no",
                   WANDB_ENABLED="no" if tensorboard else "yes",
                   RESUME_ENABLED="no",
                   TMUX_STATE=str(tmux_state))
        result = subprocess.run(["bash", str(script_path)], env=env, capture_output=True, text=True)
        return result.returncode, project / ".vast-train/state/failed"

    def test_start_services_skips_disabled_dashboard(self):
        code, failed = self._run_start_services(curl_ok=False, tensorboard=False)
        self.assertEqual(code, 0)
        self.assertFalse(failed.exists())
        sessions = failed.parents[3] / "tmux"
        self.assertEqual({path.name for path in sessions.iterdir()}, {"train", "ckpt-bkp"})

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
                     "wandb_enabled": True, "tensorboard_enabled": False,
                     "status": "awaiting_handoff", "training_launch_requested": True}
            with mock.patch.object(setup_run, "ensure_forwarding"), \
                    mock.patch.object(setup_run, "ensure_watcher") as watcher:
                watcher.return_value.poll.return_value = None
                with self.assertRaises(workflow_common.Blocked):
                    setup_run.launch(journal=journal, state=state, save=mock.Mock())
        self.assertEqual(journal.run.call_count, 2)
        launch_script = journal.run.call_args_list[0].kwargs["input_text"]
        self.assertTrue(launch_script.startswith("WANDB_ENABLED=yes\nTB_ENABLED=no\n"))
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

    def test_local_dataset_preflight_rejects_missing_task_and_root(self):
        missing = {"dataset": {"root": provision.DATASET_PATH, "tasks": ["missing_task_123"]}}
        with self.assertRaisesRegex(workflow_common.Blocked, "missing_task_123"):
            provision.validate_local_dataset(missing)
        wrong_root = {"dataset": {"root": "datasets/other", "tasks": ["task"]}}
        with self.assertRaisesRegex(workflow_common.Blocked, "dataset.root"):
            provision.validate_local_dataset(wrong_root)

    def test_prepare_features_extracts_and_verifies_on_instance(self):
        """Enabled feature caches are extracted and verified remotely before launch."""
        journal = mock.Mock()
        run = {"host": "h", "port": 22, "known_hosts": "/tmp/hosts"}
        config = {
            "vlm": {"revision": "a" * 40},
            "vlm_feature_cache": {
                "enabled": True,
                "directory": "outputs/features",
                "shard_rows": 4096,
                "gpu_resident": True,
            }
        }
        setup_run.prepare_features(
            journal=journal,
            run=run,
            config=config,
            log_path=Path("/tmp/setup.log"),
        )
        warmup, call = journal.run.call_args_list
        self.assertTrue(warmup.kwargs["sensitive"])
        self.assertIn("SmolVLM2Wrapper(revision=sys.argv[1])", warmup.kwargs["input_text"])
        self.assertIn(config["vlm"]["revision"], warmup.kwargs["input_text"])
        self.assertNotIn("HF_HUB_OFFLINE=1", warmup.kwargs["input_text"])
        self.assertFalse(call.kwargs.get("sensitive", False))
        self.assertNotIn("hf.env", call.kwargs["input_text"])
        self.assertIn("HF_HUB_DISABLE_IMPLICIT_TOKEN=1", call.kwargs["input_text"])
        self.assertEqual(call.kwargs["timeout"], 7200)
        self.assertIn("scripts/extract_features.py", call.kwargs["input_text"])
        self.assertIn("scripts/verify_features.py", call.kwargs["input_text"])
        self.assertIn("HF_HUB_OFFLINE=1", call.kwargs["input_text"])
        self.assertIn("outputs/features", call.kwargs["description"])

        disabled = mock.Mock()
        setup_run.prepare_features(
            journal=disabled,
            run=run,
            config={"vlm_feature_cache": {"enabled": False}},
            log_path=Path("/tmp/setup.log"),
        )
        disabled.run.assert_not_called()

    def test_feature_failure_logs_offline_error_but_not_download_output(self):
        """Exercise real journal capture with local stand-ins for both SSH commands."""
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp) / "setup.log"
            commands = [
                ["bash", "-c", "echo private-download-output >&2"],
                ["bash", "-c", "echo 'ImportError: missing kernel' >&2; exit 1"],
            ]
            with mock.patch.object(setup_run, "ssh_args", side_effect=commands), \
                    mock.patch("sys.stderr", new_callable=io.StringIO) as console:
                with self.assertRaisesRegex(workflow_common.Blocked, "Extract and verify"):
                    setup_run.prepare_features(
                        journal=workflow_common.Journal(directory=Path(temp)),
                        run={},
                        config={"vlm": {"revision": "a" * 40},
                                "vlm_feature_cache": {"enabled": True, "directory": "outputs/features"}},
                        log_path=log,
                    )
            for output in (log.read_text(), console.getvalue()):
                self.assertIn("ImportError: missing kernel", output)
                self.assertNotIn("private-download-output", output)

    def test_setup_rejects_modified_snapshot_digest(self):
        with tempfile.TemporaryDirectory() as temp:
            config = Path(temp) / "train.yaml"
            config.write_text((PROJECT / "configs/train.yaml").read_text())
            with self.assertRaisesRegex(workflow_common.Blocked, "snapshot digest"):
                setup_run.setup(
                    journal=mock.Mock(),
                    state={},
                    config_path=config,
                    config_sha256="0" * 64,
                    commit="a" * 40,
                    save=mock.Mock(),
                    branch="main")

    def test_presign_has_expected_host_and_signature(self):
        url = s3_presign.presign(
            method="PUT", bucket="nano-pi0", key="runs/.netgate/test", region="ap-south-1",
            credentials={"AWS_ACCESS_KEY_ID": "AKID", "AWS_SECRET_ACCESS_KEY": "SECRET"})
        self.assertTrue(url.startswith(
            "https://nano-pi0.s3.ap-south-1.amazonaws.com/runs/.netgate/test?"))
        self.assertIn("X-Amz-Algorithm=AWS4-HMAC-SHA256", url)
        self.assertIn("X-Amz-Signature=", url)


class DatasetVerificationTests(unittest.TestCase):
    def _write_task(self, *, path: Path, lengths=(2,), action_dim=7):
        with h5py.File(path, "w") as file:
            data = file.create_group("data")
            data.attrs["problem_info"] = json.dumps({"language_instruction": "test"})
            for index, length in enumerate(lengths):
                demo = data.create_group(f"demo_{index}")
                demo["actions"] = np.zeros((length + 1, action_dim), dtype=np.float32)
                demo["robot_states"] = np.zeros((length + 1, 9), dtype=np.float32)
                obs = demo.create_group("obs")
                for key in ("agentview_rgb", "eye_in_hand_rgb"):
                    obs[key] = np.zeros((length + 1, 4, 4, 3), dtype=np.uint8)

    def _write_config(self, *, path: Path, root: Path, tasks: list[str], H: int = 17) -> Path:
        settings = yaml.safe_load((PROJECT / "configs/train.yaml").read_text())
        settings["dataset"] = {"root": str(root), "tasks": tasks}
        settings["model"]["action_chunk_size"] = H
        # The synthetic dataset uses a shorter horizon than the training preset.
        settings["rollout"]["execute_action_steps"] = H
        path.write_text(yaml.safe_dump(settings))
        return path

    def _write_manifest(
            self, *, path: Path, root: Path, overrides: dict[str, dict] | None = None) -> Path:
        files = {}
        for item in sorted(root.rglob("*")):
            if not item.is_file():
                continue
            relative = item.relative_to(root).as_posix()
            entry = {"bytes": item.stat().st_size, "sha256": verify_dataset.file_sha256(item)}
            entry.update((overrides or {}).get(relative, {}))
            files[relative] = entry
        path.write_text(json.dumps({"root": str(root), "files": files}))
        return path

    def test_verify_transfer_uses_selected_config_and_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            root = base / "dataset"
            root.mkdir()
            self._write_task(path=root / "first_demo.hdf5", lengths=(2, 1))
            self._write_task(path=root / "second_demo.hdf5", lengths=(3,))
            config = self._write_config(
                path=base / "train.yaml", root=root, tasks=["first", "second"], H=17)
            manifest = self._write_manifest(path=base / "manifest.json", root=root)
            with mock.patch.object(verify_dataset, "verify_initial_states") as verify:
                summary = verify_dataset.verify_transfer(
                    config_path=config, manifest_path=manifest, dataset_root=root)
            verify.assert_not_called()
            self.assertEqual(summary["files"], 2)
            self.assertEqual(summary["tasks"], 2)
            self.assertEqual(summary["action_chunk_size"], 17)
            self.assertEqual(summary["per_task"], {"first": 3, "second": 3})
            self.assertEqual(summary["samples"], 6)

    def test_verify_transfer_checks_initial_states_when_rollout_enabled(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            root = base / "dataset"
            root.mkdir()
            self._write_task(path=root / "first_demo.hdf5")
            config = self._write_config(path=base / "train.yaml", root=root, tasks=["first"])
            settings = yaml.safe_load(config.read_text())
            settings["rollout"]["enabled"] = True
            config.write_text(yaml.safe_dump(settings))
            manifest = self._write_manifest(path=base / "manifest.json", root=root)
            with mock.patch.object(verify_dataset, "verify_initial_states") as verify:
                verify_dataset.verify_transfer(
                    config_path=config, manifest_path=manifest, dataset_root=root)
            verify.assert_called_once_with(
                task_files={"first": root / "first_demo.hdf5"},
                libero_checkout=PROJECT / "third_party" / "LIBERO",
            )

    def test_verify_transfer_rejects_unlisted_configured_task(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            root = base / "dataset"
            root.mkdir()
            self._write_task(path=root / "first_demo.hdf5")
            config = self._write_config(
                path=base / "train.yaml", root=root, tasks=["first", "missing"])
            manifest = self._write_manifest(path=base / "manifest.json", root=root)
            with self.assertRaisesRegex(ValueError, "absent from dataset manifest"):
                verify_dataset.verify_transfer(
                    config_path=config, manifest_path=manifest, dataset_root=root)

    def test_verify_transfer_rejects_missing_size_checksum_and_schema(self):
        cases = (
            ("bytes", {"bytes": 1}, "size mismatch"),
            ("sha256", {"sha256": "0" * 64}, "SHA-256 mismatch"),
        )
        for field, override, message in cases:
            with self.subTest(field=field), tempfile.TemporaryDirectory() as temp:
                base = Path(temp)
                root = base / "dataset"
                root.mkdir()
                self._write_task(path=root / "first_demo.hdf5")
                config = self._write_config(
                    path=base / "train.yaml", root=root, tasks=["first"])
                manifest = self._write_manifest(
                    path=base / "manifest.json", root=root,
                    overrides={"first_demo.hdf5": override})
                with self.assertRaisesRegex(ValueError, message):
                    verify_dataset.verify_transfer(
                        config_path=config, manifest_path=manifest, dataset_root=root)

        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            root = base / "dataset"
            root.mkdir()
            self._write_task(path=root / "first_demo.hdf5", action_dim=6)
            config = self._write_config(path=base / "train.yaml", root=root, tasks=["first"])
            manifest = self._write_manifest(path=base / "manifest.json", root=root)
            with self.assertRaisesRegex(ValueError, "7-dim actions"):
                verify_dataset.verify_transfer(
                    config_path=config, manifest_path=manifest, dataset_root=root)

    def test_verify_transfer_rejects_manifest_root_and_missing_file(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            root = base / "dataset"
            root.mkdir()
            self._write_task(path=root / "first_demo.hdf5")
            config = self._write_config(path=base / "train.yaml", root=root, tasks=["first"])
            manifest = self._write_manifest(path=base / "manifest.json", root=root)
            data = json.loads(manifest.read_text())
            data["root"] = str(base / "other")
            manifest.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "manifest root"):
                verify_dataset.verify_transfer(
                    config_path=config, manifest_path=manifest, dataset_root=root)

        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            root = base / "dataset"
            root.mkdir()
            task = root / "first_demo.hdf5"
            self._write_task(path=task, lengths=(2,))
            config = self._write_config(path=base / "train.yaml", root=root, tasks=["first"])
            manifest = self._write_manifest(path=base / "manifest.json", root=root)
            task.unlink()
            with self.assertRaisesRegex(FileNotFoundError, "Missing dataset file"):
                verify_dataset.verify_transfer(
                    config_path=config, manifest_path=manifest, dataset_root=root)


if __name__ == "__main__":
    unittest.main()
