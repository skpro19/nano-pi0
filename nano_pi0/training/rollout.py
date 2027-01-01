"""Closed-loop evaluation on fixed LIBERO initial states."""

from contextlib import contextmanager
from fractions import Fraction
import hashlib
import random

import numpy as np
import torch

from nano_pi0.normalizer import Normalizer
from nano_pi0.constants import BENCHMARK_STATES
from nano_pi0.rollout_parallel import evaluate_parallel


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


def _rollout_jobs(*, task_files, settings):
    """Build one seeded job per fixed initial-state index in configured task order."""
    count = settings["trials_per_task"]
    if type(count) is not int or not 1 <= count <= BENCHMARK_STATES:
        raise ValueError(f"Expected 1 to {BENCHMARK_STATES} official starts per task")
    jobs = []
    for task, demo_file in task_files.items():
        for state_index in range(count):
            episode = f"init_{state_index}"
            jobs.append({
                "task": task,
                "demo_file": demo_file,
                "state_index": state_index,
                "env_seed": _trial_seed(
                    base_seed=settings["seed"],
                    task=task,
                    episode=episode,
                    repeat=0,
                    stream="env",
                ),
                "policy_seed": _trial_seed(
                    base_seed=settings["seed"],
                    task=task,
                    episode=episode,
                    repeat=0,
                    stream="policy",
                ),
            })
    return jobs


def _policy(*, model, normalizer, device):
    """Build the isolated evaluation policy shared by sequential and parallel paths."""
    return {
        "model": model,
        "normalizer": Normalizer.from_state_dict(normalizer.state_dict()).to(device),
        "device": device,
    }


def _strip_job_fields(*, trials):
    """Keep the public trial schema independent of the simulator job payload."""
    return [
        {key: value for key, value in trial.items() if key != "demo_file"}
        for trial in trials
    ]


def evaluate_rollouts(
    *,
    model,
    normalizer,
    device,
    task_files,
    settings,
    pool=None,
    use_shared_memory: bool = True,
    use_soft_reset: bool = True,
    sticky_task_routing: bool = True):
    """Run the configured trials in parallel simulator workers with batched inference."""
    jobs = _rollout_jobs(task_files=task_files, settings=settings)
    with _evaluation_mode(model):
        trials = evaluate_parallel(
            policy=_policy(model=model, normalizer=normalizer, device=device),
            jobs=jobs,
            settings=settings,
            width=settings["num_envs"],
            batch_size=settings["batch_size"],
            pool=pool,
            use_shared_memory=use_shared_memory,
            use_soft_reset=use_soft_reset,
            sticky_task_routing=sticky_task_routing,
        )
    return _strip_job_fields(trials=trials)


def evaluate_rollouts_sequential(*, model, normalizer, device, task_files, settings):
    """Run the same jobs in-process for the instrumented baseline benchmark."""
    jobs = _rollout_jobs(task_files=task_files, settings=settings)
    trials = []
    with _evaluation_mode(model):
        from nano_pi0.rollout import open_benchmark_episode, run_episode

        policy = _policy(model=model, normalizer=normalizer, device=device)
        for job in jobs:
            # Seed simulator restoration before resetting policy sampling for this start.
            random.seed(job["env_seed"])
            np.random.seed(job["env_seed"])
            with open_benchmark_episode(
                demo_file=job["demo_file"],
                state_index=job["state_index"],
            ) as (env, instruction, obs):
                torch.manual_seed(job["policy_seed"])
                success, steps, exit_reason = run_episode(
                    env=env,
                    instruction=instruction,
                    obs=obs,
                    policy=policy,
                    num_action_steps=settings["num_action_steps"],
                    execute_action_steps=settings["execute_action_steps"],
                    max_env_steps=settings["max_env_steps"],
                )
            trials.append({
                **job,
                "success": bool(success),
                "steps": steps,
                "exit_reason": exit_reason,
            })
    return _strip_job_fields(trials=trials)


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
