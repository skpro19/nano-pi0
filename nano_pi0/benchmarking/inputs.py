"""Pin checkpoint inputs and verify their provenance before evaluation."""

import hashlib
import json
from pathlib import Path

import torch

from nano_pi0.training.checkpoint import read_checkpoint

MANIFEST_FORMAT = 1
FINGERPRINT_LENGTH = 12
HASH_CHUNK_BYTES = 1 << 20

# Fields that must agree across every checkpoint entering the paired study.
COMPATIBILITY_FIELDS = (
    "run_id",
    "dataset",
    "model_identity",
    "feature_identity",
    "model_config",
    "rollout",
    "validation",
    "split_fingerprint",
    "validation_episodes",
    "normalizer_sha256",
)


def _tensor_bytes(*, tensor):
    """Return raw CPU bytes for a tensor, including dtypes NumPy does not expose."""
    contiguous = tensor.detach().cpu().contiguous()
    try:
        return contiguous.numpy().tobytes()
    except TypeError:
        return contiguous.view(torch.uint8).numpy().tobytes()


def _state_digest(*, mapping):
    """Hash named tensors and scalars deterministically, including names and shapes."""
    digest = hashlib.sha256()
    for key in sorted(mapping):
        value = mapping[key]
        digest.update(key.encode("utf-8"))
        if isinstance(value, torch.Tensor):
            digest.update(str(value.dtype).encode("utf-8"))
            digest.update(str(tuple(value.shape)).encode("utf-8"))
            digest.update(_tensor_bytes(tensor=value))
        else:
            digest.update(json.dumps(value, sort_keys=True).encode("utf-8"))
    return digest.hexdigest()


def action_expert_fingerprint(*, state, length=FINGERPRINT_LENGTH):
    """Hash saved action-expert tensor bytes in dictionary order, not file bytes."""
    expert = state.get("action_expert")
    if not isinstance(expert, dict) or not expert:
        raise ValueError("Checkpoint has no action_expert tensors")
    digest = hashlib.sha256()
    for value in expert.values():
        if not isinstance(value, torch.Tensor):
            raise TypeError("action_expert must contain only tensors")
        digest.update(_tensor_bytes(tensor=value))
    return digest.hexdigest()[:length]


def file_sha256(*, path):
    """Return the file content SHA-256 without loading the whole checkpoint twice."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _json_ready(*, value):
    """Convert checkpoint config values into strict JSON-compatible containers."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return None
        return value
    if isinstance(value, (list, tuple)):
        return [_json_ready(value=item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_ready(value=item) for key, item in value.items()}
    raise TypeError(f"Unsupported checkpoint value type: {type(value).__name__}")


def inspect_checkpoint(*, path):
    """Read one checkpoint through the format gate and record its provenance fields."""
    path = Path(path)
    state = read_checkpoint(path)
    config = state["config"]
    split = state["episode_split"]
    identity = state["model_identity"]
    validation_episodes = [
        [str(task), str(episode)] for task, episode in split["validation"]
    ]
    record = {
        "format_version": state["format_version"],
        "run_id": state.get("run_id"),
        "global_step": state.get("global_step"),
        "val_loss": state.get("val_loss"),
        "success_rate": state.get("success_rate"),
        "best_val_loss": state.get("best_val_loss"),
        "best_success_rate": state.get("best_success_rate"),
        "model_identity": _json_ready(value=identity),
        "feature_identity": _json_ready(value=state["feature_identity"]),
        "model_config": _json_ready(value=config["model"]),
        "vlm_revision": identity.get("vlm_revision"),
        "dataset": _json_ready(value=config["dataset"]),
        "rollout": _json_ready(value=config["rollout"]),
        "validation": _json_ready(value=config["validation"]),
        "config": _json_ready(value=config),
        "split_fingerprint": split["fingerprint"],
        "validation_episodes": validation_episodes,
        "validation_start_count": len({(task, episode) for task, episode in validation_episodes}),
        "normalizer_sha256": _state_digest(mapping=state["normalizer"]),
        "expert_fingerprint": action_expert_fingerprint(state=state),
        "sha256": file_sha256(path=path),
        "bytes": path.stat().st_size,
    }
    return _json_ready(value=record)


def build_manifest(*, entries, run_id=None, code_revision=None):
    """Pin hashes and provenance for each named checkpoint into one manifest."""
    if not isinstance(entries, dict) or not entries:
        raise ValueError("Manifest requires at least one named checkpoint")
    if len(entries) != len(set(entries)):
        raise ValueError("Checkpoint names must be unique")
    objects = []
    filenames = set()
    for name, path in entries.items():
        path = Path(path)
        if path.name in filenames:
            raise ValueError(f"Duplicate checkpoint filename: {path.name}")
        filenames.add(path.name)
        record = inspect_checkpoint(path=path)
        objects.append({"name": name, "filename": path.name, **record})
    run_ids = {item["run_id"] for item in objects}
    if run_id is None:
        if len(run_ids) != 1:
            raise ValueError(f"Checkpoints belong to multiple runs: {sorted(map(str, run_ids))}")
        run_id = next(iter(run_ids))
    for item in objects:
        if item["run_id"] != run_id:
            raise ValueError(
                f"Checkpoint {item['name']} belongs to run {item['run_id']}, expected {run_id}"
            )
    manifest = {
        "manifest_format": MANIFEST_FORMAT,
        "run_id": run_id,
        "code_revision": code_revision,
        "unique_experts": len({item["expert_fingerprint"] for item in objects}) == len(objects),
        "objects": objects,
    }
    notes = []
    for item in objects:
        if item["success_rate"] is None:
            notes.append(
                f"Checkpoint {item['name']} has no recorded success rate; treat it as missing, not zero"
            )
    manifest["notes"] = notes
    return manifest


def compare_checkpoints(*, records):
    """Require identical splits, data, VLM, normalizer and rollout settings across inputs."""
    if not records:
        raise ValueError("No checkpoint records to compare")
    checks = []
    for field in COMPATIBILITY_FIELDS:
        values = {record["name"]: record.get(field) for record in records}
        distinct = {json.dumps(value, sort_keys=True) for value in values.values()}
        checks.append({
            "field": field,
            "consistent": len(distinct) == 1,
            "values": values,
        })
    fingerprints = [record["expert_fingerprint"] for record in records]
    checks.append({
        "field": "distinct_experts",
        "consistent": len(set(fingerprints)) == len(fingerprints),
        "values": {record["name"]: record["expert_fingerprint"] for record in records},
    })
    steps = {record["name"]: record["global_step"] for record in records}
    notes = []
    missing_success = [
        record["name"] for record in records if record["success_rate"] is None
    ]
    if missing_success:
        notes.append(
            "Missing recorded success rate for "
            + ", ".join(missing_success)
            + "; treat as missing, not zero"
        )
    return {
        "compatible": all(check["consistent"] for check in checks),
        "checks": checks,
        "inconsistent_fields": [
            check["field"] for check in checks if not check["consistent"]
        ],
        "provenance": {
            "run_id": records[0].get("run_id"),
            "steps": steps,
            "expert_fingerprints": {
                record["name"]: record["expert_fingerprint"] for record in records
            },
            "recorded_success_rate": {
                record["name"]: record["success_rate"] for record in records
            },
            "split_fingerprint": records[0].get("split_fingerprint"),
            "validation_start_count": records[0].get("validation_start_count"),
        },
        "notes": notes,
    }


def verify_manifest(*, manifest_path, directory, expected_run_id=None):
    """Verify pinned hashes and provenance, then compare compatibility across objects."""
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("manifest_format") != MANIFEST_FORMAT:
        raise ValueError(
            f"Unsupported manifest format: expected {MANIFEST_FORMAT}"
        )
    run_id = manifest.get("run_id")
    if expected_run_id is not None:
        if run_id is not None and run_id != expected_run_id:
            raise ValueError(f"Manifest run {run_id} != expected {expected_run_id}")
        run_id = expected_run_id
    directory = Path(directory)
    verified = []
    for item in manifest.get("objects", []):
        path = directory / item["filename"]
        if not path.is_file():
            raise FileNotFoundError(f"Missing checkpoint file: {path}")
        record = inspect_checkpoint(path=path)
        if record["sha256"] != item.get("sha256"):
            raise ValueError(
                f"Checkpoint {item['name']} sha256 differs from pinned manifest"
            )
        for key, value in record.items():
            if key not in item:
                raise ValueError(f"Manifest for {item['name']} missing field {key}")
            if item[key] != value:
                raise ValueError(
                    f"Checkpoint {item['name']} field {key} differs from pinned manifest"
                )
        if run_id is not None and record["run_id"] != run_id:
            raise ValueError(
                f"Checkpoint {item['name']} belongs to run {record['run_id']}, "
                f"expected {run_id}"
            )
        verified.append({
            "name": item["name"],
            "filename": item["filename"],
            "path": str(path),
            **record,
        })
    if not verified:
        raise ValueError("Manifest contains no checkpoint objects")
    compatibility = compare_checkpoints(records=verified)
    return {
        "manifest_path": str(manifest_path),
        "code_revision": manifest.get("code_revision"),
        "run_id": run_id,
        "objects": verified,
        "compatibility": compatibility,
    }


def require_compatible(*, verification):
    """Stop before model construction when inputs disagree or are unexpected."""
    compatibility = verification["compatibility"]
    if not compatibility["compatible"]:
        fields = ", ".join(compatibility["inconsistent_fields"])
        raise ValueError(f"Incompatible checkpoint inputs: {fields}")
    return compatibility
