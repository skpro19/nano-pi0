#!/usr/bin/env python3
"""Score saved checkpoints serially and log local, TensorBoard and W&B metrics."""

import argparse
import copy
from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from nano_pi0.checkpoint_evaluation import evaluate_checkpoints
from nano_pi0.training.config import load_config


def parse_args(*, argv: list[str] | None = None) -> argparse.Namespace:
    """Parse checkpoint paths, output directory and optional evaluation identity."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        action="append",
        type=Path,
        required=True,
        help="Checkpoint file to score; repeat for serial multi-checkpoint evaluation",
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Explicit YAML config whose rollout block is the evaluation protocol",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs/evaluations",
        help="Directory for the local evaluation run record",
    )
    parser.add_argument("--run-id", help="Optional safe evaluation run identifier")
    parser.add_argument("--seed", type=int, help="Optional override for the evaluation protocol seed")
    return parser.parse_args(argv)


def main(*, argv: list[str] | None = None):
    """Evaluate the requested checkpoints serially on CUDA and print the run path."""
    args = parse_args(argv=argv)
    if not torch.cuda.is_available():
        raise ValueError("CUDA is not available")
    config = load_config(path=args.config)
    if args.seed is not None:
        config = copy.deepcopy(config)
        config["rollout"]["seed"] = args.seed
    result = evaluate_checkpoints(
        checkpoint_paths=args.checkpoint,
        config=config,
        output_dir=args.output_dir,
        device=torch.device("cuda"),
        run_id=args.run_id,
    )
    print(f"Evaluation run {result['run_id']} written to {result['run_dir']}")


if __name__ == "__main__":
    main()
