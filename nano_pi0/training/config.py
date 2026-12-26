"""Load and validate the complete training YAML configuration."""

import math
from pathlib import Path

import yaml

from nano_pi0.constants import ACTION_CHUNK_SIZE

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "train.yaml"

TOP_LEVEL_KEYS = (
    "batch_size",
    "shuffle",
    "num_workers",
    "pin_memory",
    "drop_last",
    "persistent_workers",
    "num_steps",
    "learning_rate",
    "seed",
    "vlm",
    "validation",
    "rollout",
    "diagnostics",
    "checkpoint",
    "tensorboard",
)
DIAGNOSTIC_KEYS = ("loss_by_tau", "loss_by_action_component", "loss_by_horizon")
CHECKPOINT_KEYS = ("enabled", "save_dir", "save_every_n_steps", "save_best", "resume_from")
VLM_KEYS = ("revision",)
ROLLOUT_KEYS = ("enabled", "every_n_steps", "num_episodes", "max_env_steps", "execute_action_steps", "seed")
VALIDATION_KEYS = ("enabled", "fraction", "every_n_steps")
TENSORBOARD_KEYS = ("enabled", "log_dir", "log_every_n_steps")


def _require_keys(*, mapping, keys, scope):
    """Raise one clear error listing every missing required key."""
    missing = [key for key in keys if key not in mapping]
    if missing:
        raise ValueError(
            f"Missing required {scope} key(s): {', '.join(missing)}"
        )


def load_config(*, path=CONFIG_PATH):
    """Load every required setting directly from YAML without applying defaults."""
    with open(path) as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError("Training configuration must be a YAML mapping")

    _require_keys(mapping=config, keys=TOP_LEVEL_KEYS, scope="training config")
    for section, keys in (
        ("vlm", VLM_KEYS),
        ("validation", VALIDATION_KEYS),
        ("rollout", ROLLOUT_KEYS),
        ("checkpoint", CHECKPOINT_KEYS),
        ("tensorboard", TENSORBOARD_KEYS),
    ):
        if not isinstance(config[section], dict):
            raise ValueError(f"{section} must be a YAML mapping")
        _require_keys(mapping=config[section], keys=keys, scope=section)

    validate_config(config)
    return config


def _validate_conditioning(settings):
    """Require a positive step interval for the optional validation probe."""
    if not isinstance(settings, dict):
        raise ValueError("diagnostics.conditioning must be a YAML mapping")
    if not isinstance(settings.get("enabled"), bool):
        raise ValueError("diagnostics.conditioning.enabled must be a boolean")
    interval = settings.get("every_n_steps")
    if type(interval) is not int or interval < 1:
        raise ValueError("diagnostics.conditioning.every_n_steps must be a positive integer")


def validate_config(config):
    """Check all configured values independently of enabled flags."""
    for key in ("batch_size", "num_steps"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if type(config["num_workers"]) is not int or config["num_workers"] < 0:
        raise ValueError("num_workers must be a non-negative integer")
    for key in ("shuffle", "pin_memory", "drop_last", "persistent_workers"):
        if not isinstance(config[key], bool):
            raise ValueError(f"{key} must be a boolean")
    if config["persistent_workers"] and config["num_workers"] == 0:
        raise ValueError("persistent_workers requires num_workers > 0")

    lr = config["learning_rate"]
    if type(lr) not in (int, float) or not math.isfinite(lr) or lr <= 0:
        raise ValueError("learning_rate must be a positive finite number")
    if type(config["seed"]) is not int:
        raise ValueError("seed must be an integer")

    revision = config["vlm"]["revision"]
    if not isinstance(revision, str) or not revision.strip():
        raise ValueError("vlm.revision must be a non-empty string")

    validation = config["validation"]
    if not isinstance(validation["enabled"], bool):
        raise ValueError("validation.enabled must be a boolean")
    fraction = validation["fraction"]
    if (
        isinstance(fraction, bool)
        or not isinstance(fraction, (int, float))
        or not 0 < fraction < 1
    ):
        raise ValueError("validation.fraction must be between 0 and 1")
    every = validation["every_n_steps"]
    if type(every) is not int or every < 1:
        raise ValueError(
            "validation.every_n_steps must be a positive integer"
        )
    if "seed" in validation:
        raise ValueError("Remove validation.seed and use the top-level seed instead")

    rollout = config["rollout"]
    if not isinstance(rollout["enabled"], bool):
        raise ValueError("rollout.enabled must be a boolean")
    if rollout["enabled"] and not validation["enabled"]:
        raise ValueError("rollout requires validation.enabled for held-out episodes")
    for key in ("every_n_steps", "num_episodes", "max_env_steps", "execute_action_steps"):
        if type(rollout[key]) is not int or rollout[key] < 1:
            raise ValueError(f"rollout.{key} must be a positive integer")
    if rollout["execute_action_steps"] > ACTION_CHUNK_SIZE:
        raise ValueError("rollout.execute_action_steps exceeds the action chunk size")
    if type(rollout["seed"]) is not int:
        raise ValueError("rollout.seed must be an integer")

    checkpoint = config["checkpoint"]
    for key in ("enabled", "save_best"):
        if not isinstance(checkpoint[key], bool):
            raise ValueError(f"checkpoint.{key} must be a boolean")
    if not isinstance(checkpoint["save_dir"], str) or not checkpoint["save_dir"].strip():
        raise ValueError("checkpoint.save_dir must be a non-empty string")
    interval = checkpoint["save_every_n_steps"]
    if type(interval) is not int or interval < 1:
        raise ValueError("checkpoint.save_every_n_steps must be a positive integer")
    resume = checkpoint["resume_from"]
    if resume is not None and (not isinstance(resume, str) or not resume.strip()):
        raise ValueError("checkpoint.resume_from must be a non-empty path or null")

    diagnostics = config["diagnostics"]
    if not isinstance(diagnostics, dict):
        raise ValueError("diagnostics must be a YAML mapping")
    for key, enabled in diagnostics.items():
        if key == "conditioning":
            _validate_conditioning(enabled)
            continue
        if key not in DIAGNOSTIC_KEYS:
            raise ValueError(f"Unknown diagnostics setting: {key}")
        if not isinstance(enabled, bool):
            raise ValueError(f"diagnostics.{key} must be a boolean")

    tensorboard = config["tensorboard"]
    if not isinstance(tensorboard["enabled"], bool):
        raise ValueError("tensorboard.enabled must be a boolean")
    if not isinstance(tensorboard["log_dir"], str) or not tensorboard["log_dir"]:
        raise ValueError("tensorboard.log_dir must be a non-empty string")
    log_interval = tensorboard["log_every_n_steps"]
    if type(log_interval) is not int or log_interval < 1:
        raise ValueError(
            "tensorboard.log_every_n_steps must be a positive integer"
        )
