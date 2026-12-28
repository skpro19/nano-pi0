"""Exercise W&B credential handling without cloud access or real secrets."""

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

import provision
import setup_run
import workflow
import workflow_common


class VastWandbTest(unittest.TestCase):
    def setUp(self):
        """Isolate both local credential sources and the redaction registry."""
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(mock.patch.object(workflow_common, "REPO", self.root))
        self.enterContext(mock.patch.object(workflow_common, "_wandb_secrets", set()))
        self.enterContext(mock.patch.dict(os.environ, WANDB_API_KEY=""))

    def test_plan_allows_training_without_tensorboard_or_key(self):
        config = workflow.validate_training_config(config_path=PROJECT / "configs/vast-train.yaml")
        self.assertFalse(config["tensorboard"]["enabled"])
        self.assertTrue(config["wandb"]["enabled"])
        with mock.patch.object(provision, "instances") as instances:
            with self.assertRaisesRegex(workflow_common.Blocked, "WANDB_API_KEY"):
                provision.local_preflight(mock.Mock(), config=config)
            instances.assert_not_called()

    def test_literal_dotenv_and_environment_precedence_and_redaction(self):
        marker = self.root / "executed"
        (self.root / ".env").write_text(
            f"touch {marker}\nexport WANDB_API_KEY='fake-dotenv-key' # comment\n")
        self.assertEqual(workflow_common.load_wandb_key(), "fake-dotenv-key")
        self.assertFalse(marker.exists())
        self.assertFalse(os.environ["WANDB_API_KEY"])
        os.environ["WANDB_API_KEY"] = "fake-env-key"
        self.assertEqual(workflow_common.load_wandb_key(), "fake-env-key")
        message = workflow_common.redact("fake-env-key fake-dotenv-key WANDB_API_KEY=other-secret")
        self.assertEqual(message, "[redacted] [redacted] WANDB_API_KEY=[redacted]")
        self.assertEqual(workflow_common.safe_value({"wandb_api_key": "other-secret"}),
                         {"wandb_api_key": "[redacted]"})

    def test_transfer_is_private_and_opt_in(self):
        """Inspect the temporary file while scp runs and ensure it is removed."""
        key = "fake-local-key"
        run = {"known_hosts": "hosts", "port": 22, "host": "example.invalid"}
        paths = []

        def command(*, args, sensitive, **kwargs):
            self.assertTrue(sensitive)
            self.assertNotIn(key, repr((args, kwargs)))
            if args[0] == "scp" and args[-1].endswith("/wandb.key"):
                path = Path(args[-2])
                paths.append(path)
                self.assertEqual(path.stat().st_mode & 0o777, 0o600)
                self.assertEqual(path.read_text(), key + "\n")
            return mock.Mock(stdout="AWS_ACCESS_KEY_ID=fake\nAWS_SECRET_ACCESS_KEY=fake\n")

        journal = mock.Mock()
        journal.run.side_effect = command
        with mock.patch.object(setup_run, "load_hf_token", return_value="fake-hf-token"):
            setup_run.transfer_secrets(journal=journal, run=run, wandb_enabled=False)
            self.assertFalse(paths)
            os.environ["WANDB_API_KEY"] = key
            setup_run.transfer_secrets(journal=journal, run=run, wandb_enabled=True)
        self.assertEqual(len(paths), 1)
        self.assertFalse(paths[0].exists())

    def test_runner_delivers_only_enabled_key_and_filters_output(self):
        """Use a stub trainer to verify delivery, fail-closed behavior and log filtering."""
        control = self.root / ".vast-train"
        (control / "logs").mkdir(parents=True)
        (control / "state").mkdir()
        (control / "train-config.yaml").write_text("training\n")
        (self.root / "configs").mkdir()
        for path in (PROJECT / "configs").glob("benchmark-*.yaml"):
            (self.root / "configs" / path.name).write_text("benchmark\n")
        uv = self.root / "uv"
        uv.write_text('''#!/bin/bash
while ! test -f .vast-train/state/run-status; do sleep 0.01; done
printf '%s' "${WANDB_API_KEY:-}" > delivered
printf '%s ' "$@" > arguments
echo "received: ${WANDB_API_KEY:-}"
''')
        uv.chmod(0o700)
        runner = (SCRIPTS / "runner.sh").read_text().replace("/workspace/nano-pi0", str(self.root))
        runner = runner.replace("/root/.local/bin/uv", str(uv)).replace("sleep 2", "sleep 0.1")
        key = "fake-$literal*key"
        credential = control / "wandb.key"
        credential.write_text(key + "\n")
        delivered = self.root / "delivered"
        (control / "resume.pt").write_bytes(b"checkpoint")
        for enabled, expected in [("no", ""), ("yes", key), ("yes", None)]:
            for marker in (control / "state").iterdir():
                marker.unlink()
            delivered.unlink(missing_ok=True)
            result = subprocess.run(
                ["bash", "-c", runner], capture_output=True, text=True, timeout=5,
                env={**os.environ, "WANDB_ENABLED": enabled, "RESUME_ENABLED": enabled,
                     "WANDB_API_KEY": "stale-remote-key",
                     "TRAIN_CONFIG": str(control / "train-config.yaml")})
            self.assertNotIn(key, result.stdout + result.stderr)
            self.assertNotIn(key, (control / "logs/training.log").read_text())
            if expected is None:
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("WANDB_API_KEY", result.stderr)
                self.assertFalse(delivered.exists())
            else:
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(delivered.read_text(), expected)
                args = (self.root / "arguments").read_text()
                self.assertEqual(f"--resume {control}/resume.pt" in args, enabled == "yes")
            self.assertEqual(credential.exists(), enabled == "no")
