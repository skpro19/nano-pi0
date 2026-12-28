"""Validate v10 training checkpoints and restore stochastic state after setup."""

from pathlib import Path
import math
import random

import numpy as np
import torch

from nano_pi0.training.checkpoint import read_checkpoint

# Training restoration needs these state entries in addition to the shared payload.
TRAINING_REQUIRED_KEYS = (
    "run_id",
    "global_step",
    "best_val_loss",
    "best_success_rate",
    "best_success_step",
    "rollout_pending",
    "optimizer",
    "rng_state",
    "train_metric",
    "completed",
    "pending_metrics",
    "train_loss",
    "val_loss",
)
RNG_KEYS = ("python", "numpy", "cpu", "cuda")
TRAIN_METRIC_KEYS = ("total", "count")


def _validate_rng_state(*, state):
    """Reject malformed RNG snapshots before a model or optimizer is allocated."""
    if not isinstance(state, dict) or not set(RNG_KEYS) <= state.keys():
        raise ValueError("Invalid checkpoint rng_state")
    python_state = state["python"]
    if not isinstance(python_state, (tuple, list)) or len(python_state) != 3:
        raise ValueError("Invalid checkpoint rng_state.python")
    numpy_state = state["numpy"]
    if not isinstance(numpy_state, (tuple, list)) or len(numpy_state) != 5:
        raise ValueError("Invalid checkpoint rng_state.numpy")
    algorithm, keys, position, has_gauss, cached = numpy_state
    if (
        not isinstance(algorithm, str)
        or not isinstance(keys, torch.Tensor)
        or keys.ndim != 1
        or keys.numel() != 624
        or keys.dtype.is_floating_point
        or keys.dtype.is_complex
        or keys.dtype == torch.bool
    ):
        raise ValueError("Invalid checkpoint rng_state.numpy")
    if (
        type(position) is not int
        or not 0 <= position <= 624
        or type(has_gauss) is not int
        or isinstance(cached, bool)
        or not isinstance(cached, (int, float))
    ):
        raise ValueError("Invalid checkpoint rng_state.numpy")
    cpu = state["cpu"]
    if not isinstance(cpu, torch.Tensor) or cpu.dtype != torch.uint8 or cpu.ndim != 1:
        raise ValueError("Invalid checkpoint rng_state.cpu")
    cuda = state["cuda"]
    if not isinstance(cuda, list) or any(
        not isinstance(value, torch.Tensor) or value.dtype != torch.uint8
        for value in cuda
    ):
        raise ValueError("Invalid checkpoint rng_state.cuda")


def _validate_adam(state):
    """Require the trainer's single Adam group and its per-parameter moments."""
    optimizer = state["optimizer"]
    if not isinstance(optimizer, dict) or not isinstance(optimizer.get("state"), dict):
        raise ValueError("Invalid checkpoint optimizer")
    groups = optimizer.get("param_groups")
    if not isinstance(groups, list) or len(groups) != 1 or not isinstance(groups[0], dict):
        raise ValueError("Invalid checkpoint optimizer groups")
    group = groups[0]
    weights = state["action_expert"]
    if group.get("params") != list(range(len(weights))) or group.get("lr") != state["config"]["learning_rate"]:
        raise ValueError("Incompatible optimizer parameters")
    for index, weight in enumerate(weights.values()):
        moments = optimizer["state"].get(index)
        if not isinstance(moments, dict) or not torch.is_tensor(moments.get("step")):
            raise ValueError("Missing Adam optimizer state")
        if moments["step"].numel() != 1 or moments["step"].item() != state["global_step"]:
            raise ValueError("Inconsistent Adam optimizer step")
        for key in ("exp_avg", "exp_avg_sq"):
            if not torch.is_tensor(moments.get(key)) or moments[key].shape != weight.shape:
                raise ValueError(f"Invalid Adam optimizer {key}")


def _validate_training_state(*, state, config):
    """Check strict config equality and the entries restored by CheckpointRun."""
    if state["config"] != config:
        raise ValueError("Checkpoint config does not match current training config")
    missing = [key for key in TRAINING_REQUIRED_KEYS if key not in state]
    if missing:
        raise ValueError(
            f"Missing required training checkpoint key(s): {', '.join(missing)}"
        )

    run_id = state["run_id"]
    if not isinstance(run_id, str) or not run_id or Path(run_id).name != run_id or run_id in (".", ".."):
        raise ValueError("Invalid checkpoint run_id")
    global_step = state["global_step"]
    if type(global_step) is not int or not 1 <= global_step <= config["num_steps"]:
        raise ValueError("Invalid checkpoint global_step")
    best_val_loss = state["best_val_loss"]
    if (
        isinstance(best_val_loss, bool)
        or not isinstance(best_val_loss, (int, float))
        or math.isnan(best_val_loss)
        or best_val_loss < 0
    ):
        raise ValueError("Invalid checkpoint best_val_loss")
    best_success_rate = state["best_success_rate"]
    if best_success_rate is not None and (
        isinstance(best_success_rate, bool)
        or not isinstance(best_success_rate, (int, float))
        or not math.isfinite(best_success_rate)
        or not 0 <= best_success_rate <= 1
    ):
        raise ValueError("Invalid checkpoint best_success_rate")
    best_success_step = state["best_success_step"]
    if best_success_step is not None and (
        type(best_success_step) is not int
        or best_success_step < 0
        or best_success_step > global_step
    ):
        raise ValueError("Invalid checkpoint best_success_step")
    if type(state["rollout_pending"]) is not bool:
        raise ValueError("Invalid checkpoint rollout_pending")
    if state["completed"] is not (global_step == config["num_steps"]):
        raise ValueError("Invalid checkpoint completed flag")
    rollout = config["rollout"]
    if state["rollout_pending"] and (not rollout["enabled"] or global_step % rollout["every_n_steps"]):
        raise ValueError("Unscheduled pending rollout")
    metrics = state["pending_metrics"]
    if not isinstance(metrics, dict) or (metrics and metrics.get("global_step") != global_step):
        raise ValueError("Invalid pending_metrics")

    _validate_adam(state)
    _validate_rng_state(state=state["rng_state"])
    train_metric = state["train_metric"]
    if (
        not isinstance(train_metric, dict)
        or not set(TRAIN_METRIC_KEYS) <= train_metric.keys()
        or not isinstance(train_metric["total"], torch.Tensor)
        or train_metric["total"].numel() != 1
        or type(train_metric["count"]) is not int
        or train_metric["count"] < 0
    ):
        raise ValueError("Invalid checkpoint train_metric")


def read_training_checkpoint(*, path, config):
    """Load a safe training checkpoint and validate it before model construction."""
    state = read_checkpoint(path)
    _validate_training_state(state=state, config=config)
    if state["completed"] and not state["rollout_pending"]:
        raise ValueError("Cannot resume a completed training run")
    return state


def capture_rng():
    """Snapshot Python, NumPy, CPU and initialized CUDA RNG streams safely."""
    algorithm, keys, position, has_gauss, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (algorithm, torch.from_numpy(keys).clone(), position, has_gauss, cached),
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
    }


def restore_rng(state):
    """Restore the saved streams after model and logger construction."""
    _validate_rng_state(state=state)
    if state["cuda"] and len(state["cuda"]) != torch.cuda.device_count():
        raise ValueError("Incompatible CUDA device count in checkpoint rng_state")
    python_state = state["python"]
    random.setstate((python_state[0], tuple(python_state[1]), python_state[2]))
    algorithm, keys, position, has_gauss, cached = state["numpy"]
    np.random.set_state((
        algorithm,
        keys.to(torch.uint32).contiguous().numpy(),
        position,
        has_gauss,
        cached,
    ))
    torch.set_rng_state(state["cpu"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])
