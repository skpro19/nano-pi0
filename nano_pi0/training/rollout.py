"""Closed-loop evaluation on held-out LIBERO initial states."""

from contextlib import contextmanager
from fractions import Fraction
import hashlib
import random

import numpy as np
import torch

from nano_pi0.normalizer import Normalizer


@contextmanager
def _evaluation_mode(model):
    """Keep simulator and policy sampling out of the training random streams."""
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    training = model.training
    with torch.random.fork_rng(), torch.no_grad():
        try:
            model.eval()
            yield
        finally:
            model.train(training)
            random.setstate(python_state)
            np.random.set_state(numpy_state)


def _trial_seed(*, base_seed: int, task: str, episode: str, repeat: int, stream: str):
    """Derive a stable 32-bit seed from task-local trial identity."""
    key = repr((base_seed, task, episode, repeat, stream))
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "big")


def _held_out_episodes(*, dataset, indices):
    """Group distinct held-out demo names by task in configured task order."""
    by_task = {}
    for idx in indices:
        task, episode = dataset.episode_key[idx]
        episodes = by_task.setdefault(task, [])
        if episode not in episodes:
            episodes.append(episode)

    missing = [task for task in dataset.task_files if task not in by_task]
    if missing:
        raise ValueError(f"Tasks without held-out episodes: {', '.join(missing)}")
    return {task: by_task[task] for task in dataset.task_files}


def evaluate_rollouts(*, model, normalizer, device, subset, settings):
    """Run the configured trials per task and return one record per trial."""
    episodes_by_task = _held_out_episodes(dataset=subset.dataset, indices=subset.indices)
    trials = []
    with _evaluation_mode(model):
        from nano_pi0.rollout import open_episode, run_episode

        policy = {
            "model": model,
            "normalizer": Normalizer.from_state_dict(normalizer.state_dict()).to(device),
            "device": device,
        }
        for task, episodes in episodes_by_task.items():
            demo_file = subset.dataset.task_files[task]
            for trial_index in range(settings["trials_per_task"]):
                # Cycle distinct starting states before repeating any of them.
                episode = episodes[trial_index % len(episodes)]
                repeat = trial_index // len(episodes)
                env_seed = _trial_seed(
                    base_seed=settings["seed"],
                    task=task,
                    episode=episode,
                    repeat=0,
                    stream="env",
                )
                policy_seed = _trial_seed(
                    base_seed=settings["seed"],
                    task=task,
                    episode=episode,
                    repeat=repeat,
                    stream="policy",
                )
                # Seed simulator restoration, then vary only policy noise on repeats.
                random.seed(env_seed)
                np.random.seed(env_seed)
                with open_episode(demo_file=demo_file, episode_name=episode) as (env, instruction, obs):
                    torch.manual_seed(policy_seed)
                    success, steps, exit_reason = run_episode(
                        env=env,
                        instruction=instruction,
                        obs=obs,
                        policy=policy,
                        execute_action_steps=settings["execute_action_steps"],
                        max_env_steps=settings["max_env_steps"],
                    )
                trials.append({
                    "task": task,
                    "episode": episode,
                    "repeat": repeat,
                    "env_seed": env_seed,
                    "policy_seed": policy_seed,
                    "success": bool(success),
                    "steps": steps,
                    "exit_reason": exit_reason,
                })
    return trials


def summarize_rollouts(*, trials):
    """Per-task success rates plus their unweighted mean as the overall score."""
    if not trials:
        raise ValueError("summarize_rollouts requires at least one trial")

    per_task = {}
    for trial in trials:
        stats = per_task.setdefault(
            trial["task"],
            {"successes": 0, "trials": 0},
        )
        stats["trials"] += 1
        if trial["success"]:
            stats["successes"] += 1

    summary = {}
    for task, stats in per_task.items():
        summary[task] = {
            "successes": stats["successes"],
            "trials": stats["trials"],
            "success_rate": stats["successes"] / stats["trials"],
        }
    # Exact fractions keep mathematically equal macro averages bit-identical.
    overall_rate = sum(
        Fraction(task["successes"], task["trials"]) for task in summary.values()
    ) / len(summary)
    return {
        "per_task": summary,
        "overall": {
            "successes": sum(task["successes"] for task in summary.values()),
            "trials": len(trials),
            # Macro-average: every task weighs the same regardless of trial count.
            "success_rate": float(overall_rate),
        },
    }
