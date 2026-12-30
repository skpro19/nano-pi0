"""Check the training entrypoint without starting a GPU workload."""

from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import train


class TrainCliTest(unittest.TestCase):
    def test_script_reads_requested_config(self):
        """Executing the script must reach training, not silently exit after imports."""
        script = train.__file__
        with (
            patch.object(sys, "argv", [script, "--config", "requested.yaml"]),
            patch.object(sys, "path", sys.path.copy()),
            patch("nano_pi0.training.config.load_config", side_effect=FileNotFoundError) as load,
        ):
            with self.assertRaises(FileNotFoundError):
                runpy.run_path(script, run_name="__main__")
            load.assert_called_once_with(path="requested.yaml")

    def test_backup_gate_requires_matching_run(self):
        """Exercise both sides of the trainer's marker handshake without a rental."""
        for reply in ("test-run", "different-run", None):
            with self.subTest(reply=reply), TemporaryDirectory() as temp:
                directory = Path(temp)

                def respond(_):
                    self.assertEqual((directory / "training-completed").read_text(), "test-run\n")
                    if reply is None:
                        (directory / "backup-failed").touch()
                    else:
                        (directory / "training-backup-verified").write_text(reply + "\n")

                with patch.object(train, "sleep", side_effect=respond):
                    if reply == "test-run":
                        train.wait_for_training_backup(directory=directory, run_id="test-run")
                    else:
                        with self.assertRaisesRegex(RuntimeError, "backup"):
                            train.wait_for_training_backup(directory=directory, run_id="test-run")

    def test_main_forwards_resume_path(self):
        """Pass the exact requested checkpoint through to training."""
        with patch.object(train, "train") as launch:
            train.main(argv=["--config", "requested.yaml", "--resume", "resume.pt"])
            launch.assert_called_once_with(config_path="requested.yaml", resume=Path("resume.pt"))
