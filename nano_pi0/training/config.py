"""Load and validate the complete training YAML configuration."""

import math
from pathlib import Path

import yaml

from nano_pi0.constants import BENCHMARK_STATES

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
    "dataset",
    "model",
    "vlm",
    "vlm_feature_cache",
    "validation",
    "rollout",
    "checkpoint",
    "log_every_n_steps",
    "tensorboard",
    "wandb",
)
CHECKPOINT_KEYS = ("enabled", "save_dir", "save_every_n_steps")
DATASET_KEYS = ("root", "tasks")
MODEL_KEYS = ("action_chunk_size", "action_expert")
ACTION_EXPERT_KEYS = ("d_model", "nhead", "num_layers")
VLM_KEYS = ("revision",)
VLM_FEATURE_CACHE_KEYS = ("enabled", "directory", "shard_rows", "gpu_resident")
ROLLOUT_KEYS = (
    "enabled",
    "num_evaluations",
    "reuse_vlm",
    "trials_per_task",
    "num_envs",
    "batch_size",
    "max_env_steps",
    "execute_action_steps",
    "num_action_steps",
    "seed",
)
# These rollout fields define one evaluation protocol; they are supplied explicitly at eval time.
EVALUATION_PROTOCOL_KEYS = (
    "trials_per_task",
    "num_envs",
    "batch_size",
    "max_env_steps",
    "execute_action_steps",
    "num_action_steps",
    "seed",
)
VALIDATION_KEYS = ("enabled", "fraction", "every_n_steps")
TENSORBOARD_KEYS = ("enabled", "log_dir")
WANDB_KEYS = ("enabled", "project", "group")
WANDB_OPTIONAL_KEYS = ("name",)


def _require_keys(*, mapping, keys, scope):
    """Raise one clear error listing every missing required key."""
    if not isinstance(mapping, dict):
        raise ValueError(f"{scope} must be a YAML mapping")
    missing = [key for key in keys if key not in mapping]
    if missing:
        raise ValueError(
            f"Missing required {scope} key(s): {', '.join(missing)}"
        )


def _require_exact_keys(*, mapping, keys, scope):
    """Reject both missing and retired settings so old configs fail loudly."""
    _require_keys(mapping=mapping, keys=keys, scope=scope)
    unknown = [key for key in mapping if key not in keys]
    if unknown:
        raise ValueError(f"Unknown {scope} key(s): {', '.join(unknown)}")


def load_config(*, path=CONFIG_PATH):
    """Load every required setting directly from YAML without applying defaults."""
    with open(path) as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError("Training configuration must be a YAML mapping")

    _require_exact_keys(mapping=config, keys=TOP_LEVEL_KEYS, scope="training config")
    for section, keys in (
        ("vlm", VLM_KEYS),
        ("vlm_feature_cache", VLM_FEATURE_CACHE_KEYS),
        ("validation", VALIDATION_KEYS),
        ("rollout", ROLLOUT_KEYS),
        ("checkpoint", CHECKPOINT_KEYS),
        ("tensorboard", TENSORBOARD_KEYS),
    ):
        _require_exact_keys(mapping=config[section], keys=keys, scope=section)
    _require_keys(mapping=config["wandb"], keys=WANDB_KEYS, scope="wandb")
    unknown_wandb = [key for key in config["wandb"] if key not in WANDB_KEYS + WANDB_OPTIONAL_KEYS]
    if unknown_wandb:
        raise ValueError(f"Unknown wandb key(s): {', '.join(unknown_wandb)}")
    validate_config(config)
    return config


def validate_evaluation_protocol(*, protocol: dict, action_chunk_size: int) -> dict:
    """Validate an explicit rollout evaluation protocol before any policy is loaded."""
    if not isinstance(protocol, dict):
        raise ValueError("Evaluation protocol must be a mapping")
    _require_exact_keys(mapping=protocol, keys=EVALUATION_PROTOCOL_KEYS, scope="evaluation protocol")
    for key in EVALUATION_PROTOCOL_KEYS:
        if key == "seed":
            continue
        if type(protocol[key]) is not int or protocol[key] < 1:
            raise ValueError(f"evaluation protocol {key} must be a positive integer")
    if protocol["trials_per_task"] > BENCHMARK_STATES:
        raise ValueError(f"evaluation protocol trials_per_task must not exceed {BENCHMARK_STATES}")
    if protocol["batch_size"] > protocol["num_envs"]:
        raise ValueError("evaluation protocol batch_size must not exceed num_envs")
    if type(action_chunk_size) is not int or action_chunk_size < 1:
        raise ValueError("model.action_chunk_size must be a positive integer")
    if protocol["execute_action_steps"] > action_chunk_size:
        raise ValueError("evaluation protocol execute_action_steps exceeds model.action_chunk_size")
    if type(protocol["seed"]) is not int:
        raise ValueError("evaluation protocol seed must be an integer")
    return protocol


def evaluation_protocol(*, config: dict) -> dict:
    """Extract the explicit evaluation protocol from a config's rollout section."""
    rollout = config.get("rollout")
    if not isinstance(rollout, dict):
        raise ValueError("Evaluation config is missing rollout settings")
    missing = [key for key in EVALUATION_PROTOCOL_KEYS if key not in rollout]
    if missing:
        raise ValueError(f"Evaluation rollout settings missing key(s): {', '.join(missing)}")
    model = config.get("model")
    if not isinstance(model, dict) or "action_chunk_size" not in model:
        raise ValueError("Evaluation config is missing model.action_chunk_size")
    protocol = {key: rollout[key] for key in EVALUATION_PROTOCOL_KEYS}
    return validate_evaluation_protocol(
        protocol=protocol, action_chunk_size=model["action_chunk_size"])


def dataset_paths(settings) -> dict[str, Path]:
    """Map every configured task to its demo path without requiring local dataset files."""
    root = settings["root"]
    if not isinstance(root, str) or not root.strip():
        raise ValueError("dataset.root must be a non-empty string")
    tasks = settings["tasks"]
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("dataset.tasks must be a non-empty list of task names")
    paths = {}
    for task in tasks:
        if not isinstance(task, str) or not task.strip() or any(char in task for char in "/\\.:"):
            raise ValueError("dataset.tasks must contain non-empty task names without a path or extension")
        if task in paths:
            raise ValueError(f"dataset.tasks contains duplicate task name: {task}")
        paths[task] = PROJECT_ROOT / root / f"{task}_demo.hdf5"
    return paths


def feature_cache_path(settings) -> Path:
    """Resolve the configured feature-cache directory against the project root."""
    directory = Path(settings["directory"])
    return directory if directory.is_absolute() else PROJECT_ROOT / directory


def validate_policy_config(config):
    """Require explicit model and dataset settings in both YAML and checkpoints."""
    _require_keys(mapping=config, keys=("model", "dataset"), scope="policy config")
    _require_exact_keys(mapping=config["dataset"], keys=DATASET_KEYS, scope="dataset")
    dataset_paths(config["dataset"])
    _require_exact_keys(mapping=config["model"], keys=MODEL_KEYS, scope="model")
    chunk_size = config["model"]["action_chunk_size"]
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("model.action_chunk_size must be a positive integer")
    expert = config["model"]["action_expert"]
    _require_exact_keys(mapping=expert, keys=ACTION_EXPERT_KEYS, scope="model.action_expert")
    for key in ACTION_EXPERT_KEYS:
        if type(expert[key]) is not int or expert[key] < 1:
            raise ValueError(f"model.action_expert.{key} must be a positive integer")
    # Sinusoidal embeddings split the width into equal sine and cosine halves.
    if expert["d_model"] % 2:
        raise ValueError("model.action_expert.d_model must be even")
    if expert["d_model"] % expert["nhead"]:
        raise ValueError("model.action_expert.d_model must be divisible by nhead")
    rollout = config.get("rollout")
    if not isinstance(rollout, dict) or "num_action_steps" not in rollout:
        raise ValueError("Missing required policy config key(s): rollout.num_action_steps")
    if type(rollout["num_action_steps"]) is not int or rollout["num_action_steps"] < 1:
        raise ValueError("rollout.num_action_steps must be a positive integer")


def validate_config(config):
    """Check all configured values independently of enabled flags."""
    for key in ("batch_size", "num_steps", "log_every_n_steps"):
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

    validate_policy_config(config)
    chunk_size = config["model"]["action_chunk_size"]

    revision = config["vlm"]["revision"]
    if not isinstance(revision, str) or not revision.strip():
        raise ValueError("vlm.revision must be a non-empty string")

    feature_cache = config["vlm_feature_cache"]
    if not isinstance(feature_cache["enabled"], bool):
        raise ValueError("vlm_feature_cache.enabled must be a boolean")
    if not isinstance(feature_cache["directory"], str) or not feature_cache["directory"].strip():
        raise ValueError("vlm_feature_cache.directory must be a non-empty string")
    if type(feature_cache["shard_rows"]) is not int or feature_cache["shard_rows"] < 1:
        raise ValueError("vlm_feature_cache.shard_rows must be a positive integer")
    if not isinstance(feature_cache["gpu_resident"], bool):
        raise ValueError("vlm_feature_cache.gpu_resident must be a boolean")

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
    if not isinstance(rollout["reuse_vlm"], bool):
        raise ValueError("rollout.reuse_vlm must be a boolean")
    for key in (
        "num_evaluations",
        "trials_per_task",
        "num_envs",
        "batch_size",
        "max_env_steps",
        "execute_action_steps",
        "num_action_steps",
    ):
        if type(rollout[key]) is not int or rollout[key] < 1:
            raise ValueError(f"rollout.{key} must be a positive integer")
    if rollout["enabled"] and rollout["trials_per_task"] > BENCHMARK_STATES:
        raise ValueError(f"rollout.trials_per_task must not exceed {BENCHMARK_STATES}")
    if rollout["batch_size"] > rollout["num_envs"]:
        raise ValueError("rollout.batch_size must not exceed rollout.num_envs")
    if rollout["execute_action_steps"] > chunk_size:
        raise ValueError("rollout.execute_action_steps exceeds model.action_chunk_size")
    if type(rollout["seed"]) is not int:
        raise ValueError("rollout.seed must be an integer")

    checkpoint = config["checkpoint"]
    if not isinstance(checkpoint["enabled"], bool):
        raise ValueError("checkpoint.enabled must be a boolean")
    if rollout["enabled"] and not checkpoint["enabled"]:
        raise ValueError("Post-training rollouts require checkpoint.enabled: true")
    if not isinstance(checkpoint["save_dir"], str) or not checkpoint["save_dir"].strip():
        raise ValueError("checkpoint.save_dir must be a non-empty string")
    interval = checkpoint["save_every_n_steps"]
    if type(interval) is not int or interval < 1:
        raise ValueError("checkpoint.save_every_n_steps must be a positive integer")

    tensorboard = config["tensorboard"]
    if not isinstance(tensorboard["enabled"], bool):
        raise ValueError("tensorboard.enabled must be a boolean")
    if not isinstance(tensorboard["log_dir"], str) or not tensorboard["log_dir"].strip():
        raise ValueError("tensorboard.log_dir must be a non-empty string")

    wandb = config["wandb"]
    if not isinstance(wandb["enabled"], bool):
        raise ValueError("wandb.enabled must be a boolean")
    if not isinstance(wandb["project"], str) or not wandb["project"].strip():
        raise ValueError("wandb.project must be a non-empty string")
    if not isinstance(wandb["group"], str) or not wandb["group"].strip():
        raise ValueError("wandb.group must be a non-empty string")
    if "name" in wandb and wandb["name"] is not None and not isinstance(wandb["name"], str):
        raise ValueError("wandb.name must be a string or null")
