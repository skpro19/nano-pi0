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
from nano_pi0.rollout import DEFAULT_LIBERO_CHECKOUT, open_episode, run_episode
from nano_pi0.training.checkpoint import read_checkpoint
from nano_pi0.training.config import dataset_paths
from nano_pi0.training.rollout import _trial_seed


def parse_args(*, argv: list[str] | None = None):
    """Parse command-line arguments for single-episode or multi-task rollout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="path to the trained checkpoint (use best.pt to evaluate the best rollout model)")
    parser.add_argument("--task",
                        help="task name from the checkpoint config (default: the first configured task)")
    parser.add_argument("--demo-file", type=Path,
                        help="override the LIBERO task HDF5 file stored in the checkpoint config")
    parser.add_argument("--episode", default="demo_0", help="HDF5 episode name (default: demo_0)")
    parser.add_argument("--episodes-per-task", type=int,
                        help="run this many held-out episodes for every configured task in randomized task order")
    parser.add_argument("--seed", type=int,
                        help="suite seed for task order and policy noise (default: checkpoint rollout seed)")
    parser.add_argument("--execute-steps", type=int, default=10,
                        help="actions to execute per predicted chunk (default: 10)")
    parser.add_argument("--max-steps", type=int, default=300,
                        help="maximum simulator actions before timeout (default: 300)")
    parser.add_argument("--viewer", action="store_true", help="open a live MuJoCo window")
    parser.add_argument("--libero-checkout", type=Path, default=DEFAULT_LIBERO_CHECKOUT)
    return parser.parse_args(argv)


def build_suite_jobs(*, checkpoint_state, episodes_per_task, seed):
    """Build a randomized multi-task schedule over the checkpoint's held-out episodes."""
    if type(episodes_per_task) is not int or episodes_per_task < 1:
        raise ValueError("episodes_per_task must be a positive integer")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    config = checkpoint_state["config"]
    tasks = config["dataset"]["tasks"]
    episodes_by_task = {}
    for task, episode in checkpoint_state["episode_split"]["validation"]:
        episodes = episodes_by_task.setdefault(task, [])
        if episode not in episodes:
            episodes.append(episode)

    missing = [task for task in tasks if task not in episodes_by_task]
    if missing:
        raise ValueError(f"Tasks without held-out episodes: {', '.join(missing)}")

    demo_files = dataset_paths(config["dataset"])
    jobs = []
    for task in tasks:
        episodes = episodes_by_task[task]
        for trial_index in range(episodes_per_task):
            episode = episodes[trial_index % len(episodes)]
            repeat = trial_index // len(episodes)
            jobs.append({
                "task": task,
                "demo_file": demo_files[task],
                "episode": episode,
                "repeat": repeat,
                "env_seed": _trial_seed(
                    base_seed=seed,
                    task=task,
                    episode=episode,
                    repeat=0,
                    stream="env",
                ),
                "policy_seed": _trial_seed(
                    base_seed=seed,
                    task=task,
                    episode=episode,
                    repeat=repeat,
                    stream="policy",
                ),
            })
    # Shuffle complete trial identities so tasks are selected randomly while staying reproducible.
    random.Random(seed).shuffle(jobs)
    return jobs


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
    execute_action_steps,
    max_env_steps,
    libero_checkout,
    viewer_enabled,
    stream=sys.stdout):
    """Run the randomized held-out episode suite and print live task progress."""
    jobs = build_suite_jobs(
        checkpoint_state=checkpoint_state,
        episodes_per_task=episodes_per_task,
        seed=seed,
    )
    status = SuiteStatus(stream=stream, total_per_task=episodes_per_task)
    results = []
    for job in jobs:
        random.seed(job["env_seed"])
        np.random.seed(job["env_seed"])
        with open_episode(
            demo_file=job["demo_file"],
            episode_name=job["episode"],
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
        for task in checkpoint_state["config"]["dataset"]["tasks"]:
            if task in per_task:
                stats = per_task[task]
                print(f"{task} ==> [{stats['successes']} / {stats['trials']}] successes",
                      file=stream, flush=True)
    if len(results) != len(jobs):
        print("stopped early (viewer closed)", file=stream, flush=True)
    return results


def _run_single(*, args, policy):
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
                execute_action_steps=args.execute_steps,
                max_env_steps=args.max_steps,
                viewer=viewer,
            )
        print(f"exit reason: {exit_reason}, actions: {steps}")
    return 0 if success else 1


def main():
    """Load the selected checkpoint and run one episode or a randomized per-task suite."""
    args = parse_args()

    if not torch.cuda.is_available():
        raise ValueError("CUDA is not available")
    policy = load_policy(ckpt_path=args.checkpoint, device=torch.device("cuda"))
    if args.episodes_per_task is None:
        return _run_single(args=args, policy=policy)

    if args.task is not None or args.demo_file is not None:
        raise ValueError("--task and --demo-file apply only to single-episode mode")
    checkpoint_state = read_checkpoint(args.checkpoint)
    seed = args.seed if args.seed is not None else checkpoint_state["config"]["rollout"]["seed"]
    results = run_suite(
        policy=policy,
        checkpoint_state=checkpoint_state,
        episodes_per_task=args.episodes_per_task,
        seed=seed,
        execute_action_steps=args.execute_steps,
        max_env_steps=args.max_steps,
        libero_checkout=args.libero_checkout,
        viewer_enabled=args.viewer,
    )
    total = len(checkpoint_state["config"]["dataset"]["tasks"]) * args.episodes_per_task
    return 0 if len(results) == total else 1


if __name__ == "__main__":
    sys.exit(main())
