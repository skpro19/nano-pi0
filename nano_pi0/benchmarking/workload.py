"""Shared training and rollout workload definitions for benchmarks."""

from contextlib import contextmanager, ExitStack
import copy
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch

from nano_pi0 import inference
from nano_pi0.training.checkpoint import read_checkpoint
from nano_pi0.training.config import dataset_paths
from nano_pi0.training.rollout import _trial_seed
from scripts import train

# Match the baseline benchmark interval while keeping experiment outputs apart.
TRAIN_STEPS = 200
EXPERIMENT_ROOT = "outputs/experiments"
HANDSHAKE_TIMEOUT = 1800


def _train_metrics():
    """Return a fresh JSON-serializable metrics record for one train interval."""
    return {
        "train_start": None,
        "train_end": None,
        "train_s": None,
        "steps": 0,
        "validation": None,
        "validations": [],
    }


def train_interval(*, config, ready, start):
    """Run the production training loop for one isolated 200-step interval."""
    config = copy.deepcopy(config)
    config["num_steps"] = TRAIN_STEPS
    config["rollout"]["enabled"] = False
    config["validation"]["enabled"] = True
    config["validation"]["every_n_steps"] = TRAIN_STEPS
    config["checkpoint"]["enabled"] = True
    config["checkpoint"]["save_dir"] = f"{EXPERIMENT_ROOT}/checkpoints"
    # Keep benchmark logging local regardless of the checkpoint's training backend.
    config["tensorboard"].update(enabled=True, log_dir=f"{EXPERIMENT_ROOT}/tensorboard")
    config["wandb"]["enabled"] = False

    metrics = _train_metrics()
    writer = train.tensorboard_writer
    validate = train.validate
    train_step = train.train_step

    @contextmanager
    def start_loop(**kwargs):
        # Signal readiness after model creation and wait before touching data.
        ready.set()
        if not start.wait(timeout=HANDSHAKE_TIMEOUT):
            raise TimeoutError("Timed out waiting for benchmark start")
        with writer(**kwargs) as active:
            metrics["train_start"] = perf_counter()
            try:
                yield active
            finally:
                metrics["train_end"] = perf_counter()

    def validation(**kwargs):
        value = validate(**kwargs)
        loss = float(value)
        metrics["validation"] = loss
        metrics["validations"].append(loss)
        return value

    def step(*args, **kwargs):
        result = train_step(*args, **kwargs)
        metrics["steps"] += 1
        return result

    with ExitStack() as stack:
        stack.enter_context(patch.object(train, "tensorboard_writer", start_loop))
        stack.enter_context(patch.object(train, "validate", validation))
        stack.enter_context(patch.object(train, "train_step", step))
        train.run_training(config=config, device=torch.device("cuda"))

    if metrics["train_start"] is None or metrics["train_end"] is None:
        raise RuntimeError("Training loop did not start")
    metrics["train_s"] = metrics["train_end"] - metrics["train_start"]
    metrics["train_steps"] = metrics["steps"]
    return metrics


def _workload_jobs(*, config, split):
    """Build rollout jobs in the exact order used by training.rollout."""
    tasks = config["dataset"]["tasks"]
    episodes_by_task = {}
    for task, episode in split["validation"]:
        episodes = episodes_by_task.setdefault(task, [])
        if episode not in episodes:
            episodes.append(episode)

    missing = [task for task in tasks if task not in episodes_by_task]
    if missing:
        raise ValueError(f"Tasks without held-out episodes: {', '.join(missing)}")

    demo_files = dataset_paths(config["dataset"])
    settings = config["rollout"]
    jobs = []
    for task in tasks:
        episodes = episodes_by_task[task]
        demo_file = str(demo_files[task])
        for trial_index in range(settings["trials_per_task"]):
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
            jobs.append({
                "task": task,
                "demo_file": demo_file,
                "episode": episode,
                "env_seed": env_seed,
                "policy_seed": policy_seed,
                "repeat": repeat,
            })
    return jobs


def load_workload(*, checkpoint):
    """Load a checkpoint policy and derive its full held-out rollout schedule."""
    checkpoint_path = Path(checkpoint)
    state = read_checkpoint(checkpoint_path)
    config = state["config"]
    policy = inference.load_policy(ckpt_path=checkpoint_path)
    jobs = _workload_jobs(config=config, split=state["episode_split"])
    return config, policy, jobs
