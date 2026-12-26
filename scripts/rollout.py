#!/usr/bin/env python3
"""Run one closed-loop LIBERO episode with the trained Nano Pi 0 policy."""

import argparse
from contextlib import nullcontext
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nano_pi0.inference import load_policy
from nano_pi0.libero_demo import DEFAULT_DEMO, live_viewer
from nano_pi0.rollout import DEFAULT_LIBERO_CHECKOUT, open_episode, run_episode


def parse_args(*, argv: list[str] | None = None):
    """Parse command-line arguments for one rollout episode."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="path to the trained checkpoint")
    parser.add_argument("--demo-file", type=Path, default=DEFAULT_DEMO,
                        help="original LIBERO task HDF5 file (defaults to the local smoke-test demo)")
    parser.add_argument("--episode", default="demo_0", help="HDF5 episode name (default: demo_0)")
    parser.add_argument("--execute-steps", type=int, default=10,
                        help="actions to execute per predicted chunk (default: 10)")
    parser.add_argument("--max-steps", type=int, default=300,
                        help="maximum simulator actions before timeout (default: 300)")
    parser.add_argument("--viewer", action="store_true", help="open a live MuJoCo window")
    parser.add_argument("--libero-checkout", type=Path, default=DEFAULT_LIBERO_CHECKOUT)
    return parser.parse_args(argv)


def main():
    """Load the selected checkpoint and report one episode's outcome."""
    args = parse_args()

    if not torch.cuda.is_available():
        raise ValueError("CUDA is not available")
    policy = load_policy(ckpt_path=args.checkpoint, device=torch.device("cuda"))
    with open_episode(
        demo_file=args.demo_file,
        episode_name=args.episode,
        libero_checkout=args.libero_checkout,
    ) as (env, instruction, observation):
        viewer_context = live_viewer(env) if args.viewer else nullcontext()
        with viewer_context as viewer:
            success, steps, exit_reason = run_episode(
                env=env,
                obs=observation,
                instruction=instruction,
                policy=policy,
                execute_action_steps=args.execute_steps,
                max_env_steps=args.max_steps,
                viewer=viewer,
            )
        print(f"exit reason: {exit_reason}, actions: {steps}")
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())