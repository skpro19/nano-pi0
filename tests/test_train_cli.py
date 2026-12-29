"""Check the training entrypoint without starting a GPU workload."""

from pathlib import Path
import runpy
import sys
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

    def test_main_forwards_resume_path(self):
        """Pass the exact requested checkpoint through to training."""
        with patch.object(train, "train") as launch:
            train.main(argv=["--config", "requested.yaml", "--resume", "resume.pt"])
            launch.assert_called_once_with(config_path="requested.yaml", resume=Path("resume.pt"))
