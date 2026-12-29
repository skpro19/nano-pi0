"""Save training checkpoints without copying frozen VLM weights."""

from datetime import datetime
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from nano_pi0.training.config import PROJECT_ROOT, validate_policy_config
from nano_pi0.training.data import episode_split

# Version 13 requires the GPU-resident feature-cache setting alongside cached identity.
FORMAT_VERSION = 13
# Inference reads these tensors and identities directly; check before model allocation.
REQUIRED_PAYLOAD_KEYS = (
    "config",
    "episode_split",
    "model_identity",
    "action_expert",
    "normalizer",
    "feature_identity",
)
MODEL_IDENTITY_KEYS = ("vlm_id", "vlm_revision", "expert", "heads")
FEATURE_IDENTITY_KEYS = ("artifact_id", "format_version", "dataset_digest", "model")
NORMALIZER_KEYS = (
    "actions_mean",
    "actions_std",
    "robot_states_mean",
    "robot_states_std",
    "eps",
)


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
    """Reject incompatible files before inference allocates the policy."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or state.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"Unsupported checkpoint format_version: expected {FORMAT_VERSION}")
    validate_policy_config(state.get("config"))
    missing = [key for key in REQUIRED_PAYLOAD_KEYS if key not in state]
    if missing:
        raise ValueError(f"Missing required checkpoint key(s): {', '.join(missing)}")
    _validate_payload(state=state)
    return state


def _validate_payload(*, state):
    """Check saved split, identity and normalizer shapes before inference loads them."""
    split = state["episode_split"]
    if not isinstance(split, dict) or not {"train", "validation", "fingerprint"} <= split.keys():
        raise ValueError("Invalid checkpoint episode_split")
    identity = state["model_identity"]
    if not isinstance(identity, dict) or not set(MODEL_IDENTITY_KEYS) <= identity.keys():
        raise ValueError("Invalid checkpoint model_identity")
    if not isinstance(state["action_expert"], dict) or not state["action_expert"]:
        raise ValueError("Invalid checkpoint action_expert")
    normalizer = state["normalizer"]
    if not isinstance(normalizer, dict) or not set(NORMALIZER_KEYS) <= normalizer.keys():
        raise ValueError("Invalid checkpoint normalizer")
    feature_identity = state["feature_identity"]
    if feature_identity is not None:
        if (
            not isinstance(feature_identity, dict)
            or not set(FEATURE_IDENTITY_KEYS) <= feature_identity.keys()
            or not isinstance(feature_identity["artifact_id"], str)
            or not feature_identity["artifact_id"]
            or not isinstance(feature_identity["dataset_digest"], str)
            or not isinstance(feature_identity["model"], dict)
        ):
            raise ValueError("Invalid checkpoint feature_identity")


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
    """Coordinate one run's progress, split, scores, optimizer and checkpoint files."""

    def __init__(
        self,
        *,
        config,
        model,
        optimizer,
        normalizer,
        train_loader,
        val_loader,
        train_metric,
        feature_identity=None,
        resume_state=None):
        """Start a fresh run or restore a validated checkpoint before iteration."""
        self.config = config
        self.settings = config["checkpoint"]
        self.model = model
        self.optimizer = optimizer
        self.normalizer = normalizer
        self.train_metric = train_metric
        self.run_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
        self.global_step = 0
        self.best_val_loss = math.inf
        self.best_success_rate = None
        self.best_success_step = None
        self.rollout_pending = False
        self.feature_identity = feature_identity
        if not self.settings["enabled"] and resume_state is None:
            return

        self.split = episode_split(train_loader=train_loader, val_loader=val_loader)
        self.identity = _model_identity(model)
        if resume_state is not None:
            self._restore(resume_state)

    def _restore(self, state):
        """Restore validated weights, optimizer, normalizer, scores and progress."""
        if state["episode_split"] != self.split:
            raise ValueError("Incompatible dataset or episode split")
        if state["model_identity"] != self.identity:
            raise ValueError("Incompatible VLM revision or action expert architecture")
        if state["feature_identity"] != self.feature_identity:
            raise ValueError("Incompatible cached feature artifact")
        self.model.action_expert.load_state_dict(state["action_expert"], strict=True)
        self.optimizer.load_state_dict(state["optimizer"])
        # Update the existing normalizer so callers holding the original reference see it.
        for key in NORMALIZER_KEYS:
            setattr(self.normalizer, key, state["normalizer"][key])
        self.run_id = state["run_id"]
        self.global_step = state["global_step"]
        self.best_val_loss = state["best_val_loss"]
        self.best_success_rate = state["best_success_rate"]
        self.best_success_step = state["best_success_step"]
        self.rollout_pending = state["rollout_pending"]
        saved_metric = state["train_metric"]
        total = saved_metric["total"].reshape(()).to(
            device=self.train_metric.total.device,
            dtype=self.train_metric.total.dtype,
        )
        self.train_metric.total.copy_(total)
        self.train_metric.count = saved_metric["count"]

    def save_step(
        self,
        *,
        step,
        train_loss,
        val_loss,
        success_rate,
        pending_metrics,
        rollout_pending=False):
        """Track every finite improvement independently from periodic saves."""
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
            self.best_success_step = step
        self.rollout_pending = bool(rollout_pending)
        save_best = (improved or rollout_improved) and self.settings["save_best"]
        save_latest = step % self.settings["save_every_n_steps"] == 0 or step == self.config["num_steps"]
        if not (save_latest or save_best):
            return

        from nano_pi0.training.resume import capture_rng

        state = {
            "format_version": FORMAT_VERSION,
            "run_id": self.run_id,
            "global_step": step,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "best_val_loss": self.best_val_loss,
            "success_rate": success_rate,
            "best_success_rate": self.best_success_rate,
            "best_success_step": self.best_success_step,
            "rollout_pending": bool(rollout_pending),
            "completed": step == self.config["num_steps"],
            "pending_metrics": dict(pending_metrics),
            "config": self.config,
            "episode_split": self.split,
            "model_identity": self.identity,
            "feature_identity": self.feature_identity,
            "action_expert": self.model.action_expert.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "normalizer": self.normalizer.state_dict(),
            "train_metric": {
                "total": self.train_metric.total.detach().cpu().clone(),
                "count": int(self.train_metric.count),
            },
            "rng_state": capture_rng(),
        }
        directory = PROJECT_ROOT / self.settings["save_dir"] / self.run_id
        if save_best and improved:
            _atomic_save(state=state, path=directory / "best_validation.pt")
        if save_best and rollout_improved:
            _atomic_save(state=state, path=directory / "best.pt")
        if save_latest:
            _atomic_save(state=state, path=directory / "latest.pt")
