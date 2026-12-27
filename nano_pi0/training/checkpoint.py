"""Save and resume step-boundary training state without copying frozen VLM weights."""

from datetime import datetime
import math
from pathlib import Path
import random
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from nano_pi0.training.config import PROJECT_ROOT, validate_policy_config
from nano_pi0.training.data import episode_split, loader_generators

# Version 5 stores task-qualified (task, episode) split identifiers.
FORMAT_VERSION = 5


def _capture_generators(generators):
    """Snapshot every loader generator so an epoch's batches can be replayed."""
    return {name: gen.get_state() for name, gen in generators.items()}


def _capture_rng(generators):
    """Keep NumPy's array as a tensor so weights-only loading needs no custom globals."""
    algorithm, keys, position, has_gauss, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (algorithm, torch.from_numpy(keys), position, has_gauss, cached),
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
        "loaders": _capture_generators(generators),
    }


def _restore_rng(*, state, generators):
    """Restore streams after initialization but before creating the next iterator."""
    if state["loaders"].keys() != generators.keys():
        raise ValueError("Incompatible DataLoader generators")
    if state["cuda"] and len(state["cuda"]) != torch.cuda.device_count():
        raise ValueError("Incompatible CUDA device count")
    for name, gen in generators.items():
        gen.set_state(state["loaders"][name])
    random.setstate(state["python"])
    algorithm, keys, position, has_gauss, cached = state["numpy"]
    np.random.set_state((algorithm, keys.numpy(), position, has_gauss, cached))
    torch.set_rng_state(state["cpu"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def _atomic_save(*, state, path: Path):
    """Publish a complete file on the same filesystem or preserve the old one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as file:
        temporary = Path(file.name)
    try:
        torch.save(state, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_checkpoint(path: Path):
    """Reject incompatible files before training or inference allocates the policy."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or state.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"Unsupported checkpoint format_version: expected {FORMAT_VERSION}")
    validate_policy_config(state.get("config"))
    return state


def load_checkpoint(config):
    """Check training invariants before allocating the model or loading episodes."""
    source = config["checkpoint"]["resume_from"]
    if source is None:
        return None
    state = read_checkpoint(PROJECT_ROOT / source)
    run_id = state["run_id"]
    if not run_id or Path(run_id).name != run_id or run_id == "..":
        raise ValueError("Invalid checkpoint run_id")
    if config["num_steps"] <= state["global_step"]:
        raise ValueError("num_steps must exceed the checkpoint's completed step")

    # Logging, save cadence and the total step target may change independently.
    original = state["config"]
    # Allow relocating the same task; the episode fingerprint checks the data itself.
    if original["dataset"]["tasks"] != config["dataset"]["tasks"]:
        raise ValueError("Incompatible checkpoint setting: dataset.tasks")
    if original["model"] != config["model"]:
        raise ValueError("Incompatible checkpoint setting: model")
    for key in ("batch_size", "shuffle", "drop_last", "learning_rate", "seed"):
        if original[key] != config[key]:
            raise ValueError(f"Incompatible checkpoint setting: {key}")
    for key in ("enabled", "fraction"):
        if original["validation"][key] != config["validation"][key]:
            raise ValueError(f"Incompatible checkpoint setting: validation.{key}")
    return state


def _model_identity(model):
    """Check the frozen source and attention layout beyond strict tensor shapes."""
    expert = model.action_expert
    return {
        "vlm_id": model.vlm.model_path,
        "vlm_revision": model.vlm.revision,
        "expert": type(expert).__name__,
        "heads": expert.nhead,
    }


class CheckpointRun:
    """Coordinate one experiment's progress, split, stochastic streams and files."""

    def __init__(
        self,
        *,
        config,
        model,
        optimizer,
        normalizer,
        train_loader,
        val_loader,
        checkpoint):
        """Initialize a fresh run or resume a completed step before iteration."""
        self.config = config
        self.settings = config["checkpoint"]
        self.model = model
        self.optimizer = optimizer
        self.normalizer = normalizer
        self.run_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
        self.global_step = 0
        self.batches_in_epoch = 0
        self.epoch_start_generators = None
        self.generators = None
        self._resume_rng = None
        self._resume_loader_states = None
        self.best_val_loss = math.inf
        self.best_success_rate = None
        if not self.settings["enabled"] and checkpoint is None:
            return

        self.split = episode_split(train_loader=train_loader, val_loader=val_loader)
        self.generators = loader_generators(train_loader=train_loader, val_loader=val_loader)
        self.identity = _model_identity(model)
        if checkpoint is not None:
            self._restore(checkpoint)

    def _restore(self, state):
        """Resume latest in place; fork best to avoid overlapping event histories."""
        if state["episode_split"] != self.split:
            raise ValueError("Incompatible dataset or episode split")
        if state["model_identity"] != self.identity:
            raise ValueError("Incompatible VLM revision or action expert architecture")
        if state["optimizer_type"] != type(self.optimizer).__name__:
            raise ValueError("Incompatible optimizer type")
        self.model.action_expert.load_state_dict(state["action_expert"], strict=True)
        self.optimizer.load_state_dict(state["optimizer"])
        self.global_step = state["global_step"]
        self.batches_in_epoch = state["batches_in_epoch"]
        self.epoch_start_generators = state["epoch_start_generators"]
        self.best_val_loss = state["best_val_loss"]
        self.best_success_rate = state["best_success_rate"]
        if Path(self.settings["resume_from"]).name not in ("best.pt", "best_validation.pt"):
            self.run_id = state["run_id"]
        self._resume_rng = state["rng_state"]
        self._resume_loader_states = state["rng_state"]["loaders"]
        # Start the resumed pass from its pre-iterator state, then replay batches.
        _restore_rng(
            state={**state["rng_state"], "loaders": state["epoch_start_generators"]},
            generators=self.generators,
        )

    def begin_epoch(self):
        """Reset pass progress and snapshot generators before creating its iterator."""
        self.batches_in_epoch = 0
        if self.generators is not None:
            self.epoch_start_generators = _capture_generators(self.generators)

    def record_batch(self):
        """Track how many batches of the current pass have been consumed."""
        self.batches_in_epoch += 1

    def finish_replay(self):
        """Restore saved stochastic state after skipping already-completed batches."""
        if self._resume_rng is None:
            return
        _restore_rng(
            state={**self._resume_rng, "loaders": self._resume_loader_states},
            generators=self.generators,
        )
        self._resume_rng = None
        self._resume_loader_states = None

    def save_step(self, *, step, train_loss, val_loss, success_rate):
        """Track every finite improvement independently from periodic recovery saves."""
        if not self.settings["enabled"]:
            return
        improved = val_loss is not None and math.isfinite(val_loss) and val_loss < self.best_val_loss
        if improved:
            self.best_val_loss = val_loss
        rollout_improved = (
            success_rate is not None
            and 0 <= success_rate <= 1
            and (self.best_success_rate is None or success_rate > self.best_success_rate)
        )
        if rollout_improved:
            self.best_success_rate = success_rate
        save_best = (improved or rollout_improved) and self.settings["save_best"]
        save_latest = step % self.settings["save_every_n_steps"] == 0 or step == self.config["num_steps"]
        if not (save_latest or save_best):
            return

        state = {
            "format_version": FORMAT_VERSION,
            "run_id": self.run_id,
            "global_step": step,
            "batches_in_epoch": self.batches_in_epoch,
            "epoch_start_generators": self.epoch_start_generators,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "best_val_loss": self.best_val_loss,
            "success_rate": success_rate,
            "best_success_rate": self.best_success_rate,
            "config": self.config,
            "episode_split": self.split,
            "model_identity": self.identity,
            "action_expert": self.model.action_expert.state_dict(),
            "optimizer_type": type(self.optimizer).__name__,
            "optimizer": self.optimizer.state_dict(),
            "normalizer": self.normalizer.state_dict(),
            "rng_state": _capture_rng(self.generators),
        }
        directory = PROJECT_ROOT / self.settings["save_dir"] / self.run_id
        if save_best and improved:
            _atomic_save(state=state, path=directory / "best_validation.pt")
        if save_best and rollout_improved:
            _atomic_save(state=state, path=directory / "best.pt")
        if save_latest:
            _atomic_save(state=state, path=directory / "latest.pt")
