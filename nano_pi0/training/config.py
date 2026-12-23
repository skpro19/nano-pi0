"""Load and validate the complete training YAML configuration."""

import math
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "train.yaml"

TOP_LEVEL_KEYS = (
    "batch_size",
    "shuffle",
    "num_workers",
    "pin_memory",
    "drop_last",
    "persistent_workers",
    "epochs",
    "learning_rate",
    "seed",
    "validation",
    "tensorboard",
)
VALIDATION_KEYS = ("enabled", "fraction", "every_n_epochs")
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
        ("validation", VALIDATION_KEYS),
        ("tensorboard", TENSORBOARD_KEYS),
    ):
        if not isinstance(config[section], dict):
            raise ValueError(f"{section} must be a YAML mapping")
        _require_keys(mapping=config[section], keys=keys, scope=section)

    validate_config(config)
    return config


def validate_config(config):
    """Check all configured values independently of enabled flags."""
    for key in ("batch_size", "epochs"):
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
    every = validation["every_n_epochs"]
    if type(every) is not int or every < 1:
        raise ValueError(
            "validation.every_n_epochs must be a positive integer"
        )
    if "seed" in validation:
        raise ValueError("Remove validation.seed and use the top-level seed instead")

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
