"""Run the instrumented synchronous baseline using the production training loop."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import train
from nano_pi0.benchmarking.baseline import Baseline
from nano_pi0.benchmarking.resources import sample_resources
from nano_pi0.training.rollout import evaluate_rollouts_sequential

CONFIG = ROOT / "configs/benchmark-rollouts.yaml"


def parse_args(*, argv=None):
    """Accept the Vast driver's byte-identical config snapshot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    return parser.parse_args(argv)


def main():
    """Publish only a complete report alongside the run's TensorBoard events."""
    args = parse_args()
    if args.config.read_bytes() != CONFIG.read_bytes():
        raise ValueError("Expected the pinned benchmark config")
    config = train.load_config(path=args.config)
    settings = config["rollout"]
    profile = Baseline(synchronize=torch.cuda.synchronize,
                       interval=config["checkpoint"]["save_every_n_steps"])
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    # The baseline instruments in-process episode hooks, so evaluate sequentially.
    with sample_resources() as samples, patch.object(train, "evaluate_rollouts", evaluate_rollouts_sequential), profile.instrument(train):
        train.train(config_path=args.config)
    summary = profile.summary(
        steps=config["num_steps"],
        trials_per_round=len(config["dataset"]["tasks"]) * settings["trials_per_task"],
    )
    report = {
        "commit": commit, "run_id": profile.run_id, "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__, "cuda": torch.version.cuda, "config": config,
        "summary": summary, "rounds": profile.rounds, "resources": samples,
    }
    directory = ROOT / config["tensorboard"]["log_dir"] / profile.run_id
    temporary = directory / "baseline.json.tmp"
    temporary.write_text(json.dumps(report, allow_nan=False), encoding="utf-8")
    temporary.replace(directory / "baseline.json")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
