#!/usr/bin/env python3
"""Run closed-loop LIBERO episodes with the trained Nano Pi 0 policy."""

import argparse
from contextlib import nullcontext
import random
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nano_pi0.inference import load_policy
from nano_pi0.libero_demo import live_viewer
from nano_pi0.rollout import DEFAULT_LIBERO_CHECKOUT, open_benchmark_episode, open_episode, run_episode
from nano_pi0.training.rollout import _rollout_jobs


def parse_args(*, argv: list[str] | None = None):
    """Parse command-line arguments for single-episode or multi-task rollout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="path to the trained checkpoint (use best.pt to evaluate the best rollout model)")
    parser.add_argument("--task",
                        help="task name from the checkpoint config (default: the first configured task; selects one task in suite mode)")
    parser.add_argument("--demo-file", type=Path,
                        help="override the LIBERO task HDF5 file stored in the checkpoint config")
    parser.add_argument("--episode", default="demo_0", help="HDF5 episode name (default: demo_0)")
    parser.add_argument("--episodes-per-task", type=int,
                        help="run this many official benchmark episodes for every configured task")
    parser.add_argument("--seed", type=int,
                        help="suite seed for benchmark trial seeds (default: checkpoint rollout seed)")
    parser.add_argument("--num-action-steps", type=int, default=None,
                        help="flow-matching refinement steps per chunk (default: checkpoint rollout.num_action_steps)")
    parser.add_argument("--execute-steps", type=int, default=10,
                        help="actions to execute per predicted chunk (default: 10)")
    parser.add_argument("--max-steps", type=int, default=220,
                        help="maximum policy steps before timeout (default: 220)")
    parser.add_argument("--viewer", action="store_true", help="open a live MuJoCo window")
    parser.add_argument("--libero-checkout", type=Path, default=DEFAULT_LIBERO_CHECKOUT)
    return parser.parse_args(argv)


def _selected_task_files(*, task_files, task):
    """Validate an optional task selector while preserving configured task order."""
    if task is None:
        return task_files
    if task not in task_files:
        raise ValueError(f"Unknown task {task!r}; checkpoint tasks: {', '.join(task_files)}")
    return {task: task_files[task]}


class SuiteStatus:
    """Render the active task and its progress in a two-line terminal block."""

    def __init__(self, *, stream=sys.stdout, total_per_task):
        self.stream = stream
        self.total = total_per_task
        self.started = {}
        self._rendered = False
        self._interactive = bool(getattr(stream, "isatty", lambda: False)())

    def rolling_out(self, *, task):
        """Update both status lines for the next episode of the selected task."""
        self.started[task] = self.started.get(task, 0) + 1
        lines = (
            f"currently rolling out => {task}",
            f"{task} ==> [{self.started[task]} / {self.total}]",
        )
        if self._interactive:
            if self._rendered:
                self.stream.write("\x1b[2A")
            for line in lines:
                self.stream.write("\x1b[2K" + line + "\n")
            self.stream.flush()
            self._rendered = True
        else:
            for line in lines:
                print(line, file=self.stream, flush=True)


def run_suite(
    *,
    policy,
    checkpoint_state,
    episodes_per_task,
    seed,
    num_action_steps,
    execute_action_steps,
    max_env_steps,
    libero_checkout,
    viewer_enabled,
    task=None,
    stream=sys.stdout):
    """Run official fixed-state benchmark episodes and print live task progress."""
    task_files = _selected_task_files(task_files=policy["task_files"], task=task)
    jobs = _rollout_jobs(
        task_files=task_files,
        settings={"seed": seed, "trials_per_task": episodes_per_task},
    )
    status = SuiteStatus(stream=stream, total_per_task=episodes_per_task)
    results = []
    for job in jobs:
        random.seed(job["env_seed"])
        np.random.seed(job["env_seed"])
        with open_benchmark_episode(
            demo_file=job["demo_file"],
            state_index=job["state_index"],
            libero_checkout=libero_checkout,
        ) as (env, instruction, observation):
            torch.manual_seed(job["policy_seed"])
            viewer_context = live_viewer(env, label=job["task"]) if viewer_enabled else nullcontext()
            with viewer_context as viewer:
                status.rolling_out(task=job["task"])
                success, steps, exit_reason = run_episode(
                    env=env,
                    obs=observation,
                    instruction=instruction,
                    policy=policy,
                    num_action_steps=num_action_steps,
                    execute_action_steps=execute_action_steps,
                    max_env_steps=max_env_steps,
                    viewer=viewer,
                )
        results.append({
            **job,
            "success": bool(success),
            "steps": steps,
            "exit_reason": exit_reason,
        })
        if exit_reason == "viewer_closed":
            break

    per_task = {}
    for result in results:
        stats = per_task.setdefault(result["task"], {"successes": 0, "trials": 0})
        stats["trials"] += 1
        stats["successes"] += int(result["success"])
    if results:
        successes = sum(stats["successes"] for stats in per_task.values())
        print(f"completed {len(results)}/{len(jobs)} episodes: {successes}/{len(results)} successes",
              file=stream, flush=True)
        for task_name in checkpoint_state["config"]["dataset"]["tasks"]:
            if task_name in per_task:
                stats = per_task[task_name]
                print(f"{task_name} ==> [{stats['successes']} / {stats['trials']}] successes",
                      file=stream, flush=True)
    if len(results) != len(jobs):
        print("stopped early (viewer closed)", file=stream, flush=True)
    return results


def _run_single(*, args, policy, num_action_steps):
    """Run one selected LIBERO episode from the chosen checkpoint and state."""
    task_files = policy["task_files"]
    task = args.task or next(iter(task_files))
    if task not in task_files:
        raise ValueError(f"Unknown task {task!r}; checkpoint tasks: {', '.join(task_files)}")
    with open_episode(
        demo_file=args.demo_file or task_files[task],
        episode_name=args.episode,
        libero_checkout=args.libero_checkout,
    ) as (env, instruction, observation):
        viewer_context = live_viewer(env, label=task) if args.viewer else nullcontext()
        with viewer_context as viewer:
            success, steps, exit_reason = run_episode(
                env=env,
                obs=observation,
                instruction=instruction,
                policy=policy,
                num_action_steps=num_action_steps,
                execute_action_steps=args.execute_steps,
                max_env_steps=args.max_steps,
                viewer=viewer,
            )
        print(f"exit reason: {exit_reason}, actions: {steps}")
    return 0 if success else 1


def main():
    """Load the selected checkpoint and run one episode or the official benchmark suite."""
    args = parse_args()

    if not torch.cuda.is_available():
        raise ValueError("CUDA is not available")
    policy = load_policy(ckpt_path=args.checkpoint, device=torch.device("cuda"))
    config = policy["config"]
    num_action_steps = (
        args.num_action_steps
        if args.num_action_steps is not None
        else config["rollout"]["num_action_steps"]
    )
    if args.episodes_per_task is None:
        return _run_single(args=args, policy=policy, num_action_steps=num_action_steps)

    if args.demo_file is not None:
        raise ValueError("--demo-file applies only to single-episode mode")
    seed = args.seed if args.seed is not None else config["rollout"]["seed"]
    results = run_suite(
        policy=policy,
        checkpoint_state={"config": config},
        episodes_per_task=args.episodes_per_task,
        seed=seed,
        num_action_steps=num_action_steps,
        execute_action_steps=args.execute_steps,
        max_env_steps=args.max_steps,
        libero_checkout=args.libero_checkout,
        viewer_enabled=args.viewer,
        task=args.task,
    )
    task_files = _selected_task_files(task_files=policy["task_files"], task=args.task)
    total = len(task_files) * args.episodes_per_task
    return 0 if len(results) == total else 1


if __name__ == "__main__":
    sys.exit(main())
