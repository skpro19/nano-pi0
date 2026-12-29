"""Extract, validate and consume sharded frozen-VLM feature caches."""

from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from nano_pi0.constants import CAMERA_OBS_KEYS
from nano_pi0.training.data import dataset_digest

FEATURE_FORMAT_VERSION = 1
EXTRACTION_CODE_VERSION = 1
MASK_CONVENTION = "true_is_valid"
FEATURE_DTYPE = "bfloat16"


def model_metadata(*, model) -> dict:
    """Describe the frozen VLM whose outputs are stored in the cache."""
    vlm = model.vlm
    return {
        "vlm_id": vlm.model_path,
        "vlm_revision": vlm.revision,
        "d_vlm": int(vlm.d_vlm),
    }


def dataset_from_loader(loader):
    """Return the full source dataset behind a wrapper or Subset loader."""
    dataset = loader.dataset
    while isinstance(dataset, Subset):
        dataset = dataset.dataset
    return dataset


def batch_sample_keys(batch) -> list[tuple[str, str, int]]:
    """Build ordered per-sample identities from a dataset batch."""
    tasks = list(batch["task"])
    episodes = list(batch["episode"])
    t_values = batch["t"]
    if torch.is_tensor(t_values):
        t_values = t_values.tolist()
    else:
        t_values = list(t_values)
    if not (len(tasks) == len(episodes) == len(t_values)):
        raise ValueError("Batch task, episode and frame metadata lengths differ")
    return [
        (_require_string(value=task, name="task"), _require_string(value=episode, name="episode"), _require_frame(value=t))
        for task, episode, t in zip(tasks, episodes, t_values, strict=True)
    ]


def _require_string(*, value, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _require_frame(*, value) -> int:
    if isinstance(value, bool):
        raise ValueError("frame t must be a non-negative integer")
    if torch.is_tensor(value):
        value = value.item()
    if type(value) is not int or value < 0:
        raise ValueError("frame t must be a non-negative integer")
    return value


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _identity_payload(manifest: dict) -> dict:
    """Canonical fields bound into the artifact identity, excluding timestamps."""
    return {
        key: value
        for key, value in manifest.items()
        if key not in ("artifact_id", "created_at")
    }


def _artifact_id(manifest: dict) -> str:
    payload = json.dumps(
        _identity_payload(manifest),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _atomic_write_json(*, value: dict, path: Path):
    """Publish a complete JSON document without exposing a partial manifest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as file:
        temporary = Path(file.name)
    try:
        temporary.write_text(
            json.dumps(value, allow_nan=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_save_npy(*, array: np.ndarray, path: Path):
    """Write one complete array file atomically and return its size and digest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".npy", delete=False) as file:
        temporary = Path(file.name)
    try:
        with open(temporary, "wb") as handle:
            np.save(handle, array, allow_pickle=False)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return {"path": path.name, "bytes": path.stat().st_size, "sha256": _sha256_file(path)}


def extract_feature_cache(
    *,
    dataset,
    model,
    output_dir: Path,
    batch_size: int,
    shard_rows: int,
    device: torch.device,
    num_workers: int = 0) -> dict:
    """Run the frozen VLM once over the canonical dataset order and save sharded features."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if type(shard_rows) is not int or shard_rows < 1:
        raise ValueError("shard_rows must be a positive integer")
    if type(num_workers) is not int or num_workers < 0:
        raise ValueError("num_workers must be a non-negative integer")
    output_dir = Path(output_dir)
    manifest_path = output_dir / "manifest.json"
    if manifest_path.exists():
        raise FileExistsError(f"Feature cache already exists: {output_dir}")
    if output_dir.exists():
        entries = list(output_dir.iterdir())
        if entries:
            # A failed run may leave only unmanifested shard files; those are unusable and retryable.
            if all(
                entry.is_file() and _is_partial_shard_file(entry)
                for entry in entries
            ):
                for entry in entries:
                    entry.unlink()
            else:
                raise FileExistsError(f"Feature cache directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = model_metadata(model=model)
    digest = dataset_digest(dataset=dataset)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
    )

    keys: list[list] = []
    seen_keys: set[tuple[str, str, int]] = set()
    instructions: list[str] = []
    shards: list[dict] = []
    buffered_features: list[np.ndarray] = []
    buffered_masks: list[np.ndarray] = []
    d_vlm = None

    def flush_shard():
        nonlocal buffered_features, buffered_masks
        if not buffered_features:
            return
        max_tokens = max(feature.shape[0] for feature in buffered_features)
        features = np.zeros((len(buffered_features), max_tokens, d_vlm), dtype=np.uint16)
        masks = np.zeros((len(buffered_features), max_tokens), dtype=np.bool_)
        for row, (feature, mask) in enumerate(zip(buffered_features, buffered_masks, strict=True)):
            tokens = feature.shape[0]
            features[row, :tokens] = feature
            masks[row, :tokens] = mask
        index = len(shards)
        row_start = len(keys) - len(buffered_features)
        row_end = row_start + len(buffered_features)
        feature_meta = _atomic_save_npy(
            array=features,
            path=output_dir / f"shard-{index:06d}.features.npy",
        )
        mask_meta = _atomic_save_npy(
            array=masks,
            path=output_dir / f"shard-{index:06d}.mask.npy",
        )
        shards.append({
            "row_start": row_start,
            "row_end": row_end,
            "num_tokens": int(max_tokens),
            "features": feature_meta,
            "mask": mask_meta,
        })
        buffered_features = []
        buffered_masks = []

    with torch.no_grad():
        for batch in loader:
            batch_keys = batch_sample_keys(batch=batch)
            batch_instructions = list(batch["instructions"])
            if len(batch_instructions) != len(batch_keys):
                raise ValueError("Batch instruction and sample counts differ")
            cameras = tuple(
                batch["cameras"][key].to(device)
                for key in CAMERA_OBS_KEYS
            )
            tokens, attention_mask = model.vlm(
                instructions=batch_instructions,
                images=cameras,
            )
            if tokens.ndim != 3:
                raise ValueError("VLM tokens must have shape [B, T, D]")
            if attention_mask.shape != tokens.shape[:2]:
                raise ValueError("VLM attention mask shape does not match tokens")
            if tokens.shape[0] != len(batch_keys):
                raise ValueError("VLM batch size does not match sample metadata")
            if d_vlm is None:
                d_vlm = int(tokens.shape[2])
                if d_vlm != metadata["d_vlm"]:
                    raise ValueError(
                        f"VLM token width {d_vlm} does not match metadata {metadata['d_vlm']}"
                    )
            elif int(tokens.shape[2]) != d_vlm:
                raise ValueError("VLM token width changed during extraction")

            tokens_bits = (
                tokens.detach()
                .to(device="cpu", dtype=torch.bfloat16)
                .contiguous()
                .view(torch.uint16)
                .numpy()
            )
            visible = (
                attention_mask.detach()
                .to(device="cpu", dtype=torch.bool)
                .numpy()
            )
            for index, (key, instruction) in enumerate(
                zip(batch_keys, batch_instructions, strict=True)
            ):
                if key in seen_keys:
                    raise ValueError(f"Duplicate dataset sample key during extraction: {key}")
                seen_keys.add(key)
                keys.append([key[0], key[1], key[2]])
                instructions.append(str(instruction))
                buffered_features.append(tokens_bits[index].copy())
                buffered_masks.append(visible[index].copy())
                if len(buffered_features) >= shard_rows:
                    flush_shard()
    flush_shard()

    if not keys:
        raise ValueError("Dataset produced no samples for feature extraction")
    manifest = {
        "format_version": FEATURE_FORMAT_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "sample_count": len(keys),
        "dataset": {
            "digest": digest,
            "action_chunk_size": int(getattr(dataset, "H", 0)),
            "rows": len(dataset),
        },
        "model": metadata,
        "processor": {
            "chat_template": "model_default",
            "longest_edge": 512,
            "add_special_tokens": False,
            "padding": True,
        },
        "extraction": {
            "code_version": EXTRACTION_CODE_VERSION,
            "dtype": FEATURE_DTYPE,
            "bytes_per_value": 2,
            "mask_convention": MASK_CONVENTION,
            "camera_obs_keys": list(CAMERA_OBS_KEYS),
            "attention_backend": "flash_attention_2",
            "batch_size": batch_size,
            "shuffle": False,
            "drop_last": False,
            "padding_policy": "processor_padding_per_extraction_batch",
            "device_type": device.type,
        },
        "software_provenance": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "transformers": _package_version("transformers"),
        },
        "hardware_provenance": {
            "device_type": device.type,
            "device_index": device.index,
            "device_name": (
                torch.cuda.get_device_name(device)
                if device.type == "cuda"
                else platform.processor() or "cpu"
            ),
        },
        "keys": keys,
        "instructions": instructions,
        "shards": shards,
    }
    manifest["artifact_id"] = _artifact_id(manifest)
    _atomic_write_json(value=manifest, path=manifest_path)
    return manifest


class FeatureCache:
    """Validated read-only mapping from sample identity to cached VLM tokens."""

    def __init__(
        self,
        *,
        manifest: dict,
        directory: Path,
        features,
        masks,
        index: dict):
        self.manifest = manifest
        self.directory = directory
        self._features = features
        self._masks = masks
        self._index = index
        self.d_vlm = int(manifest["model"]["d_vlm"])
        self.identity = {
            "artifact_id": manifest["artifact_id"],
            "format_version": manifest["format_version"],
            "dataset_digest": manifest["dataset"]["digest"],
            "model": dict(manifest["model"]),
        }

    @classmethod
    def load(
        cls,
        *,
        directory: Path,
        expected_dataset_digest: str | None = None,
        expected_model: dict | None = None) -> "FeatureCache":
        """Reject missing, malformed, stale, tampered or incompatible caches."""
        directory = Path(directory)
        manifest_path = directory / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing feature cache manifest: {manifest_path}")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"Invalid feature cache manifest: {manifest_path}") from error

        _validate_manifest_header(manifest=manifest)
        if expected_dataset_digest is not None:
            if manifest["dataset"]["digest"] != expected_dataset_digest:
                raise ValueError("Cached features were built from a different dataset")
        if expected_model is not None:
            for key in ("vlm_id", "vlm_revision", "d_vlm"):
                if manifest["model"].get(key) != expected_model.get(key):
                    raise ValueError(f"Cached features do not match model setting {key}")
        if _artifact_id(manifest) != manifest["artifact_id"]:
            raise ValueError("Cached feature manifest artifact_id does not match its contents")

        keys = manifest["keys"]
        instructions = manifest["instructions"]
        shards = manifest["shards"]
        sample_count = manifest["sample_count"]
        if len(keys) != sample_count or len(instructions) != sample_count:
            raise ValueError("Feature cache sample count does not match keys or instructions")
        index = {}
        for row, key in enumerate(keys):
            if not isinstance(key, list) or len(key) != 3:
                raise ValueError(f"Malformed feature key at row {row}")
            task = _require_string(value=key[0], name="task")
            episode = _require_string(value=key[1], name="episode")
            frame = _require_frame(value=key[2])
            identity = (task, episode, frame)
            if identity in index:
                raise ValueError(f"Duplicate cached feature key: {identity}")
            index[identity] = row
        if any(not isinstance(instruction, str) for instruction in instructions):
            raise ValueError("Feature cache instructions must be strings")

        features = []
        masks = []
        expected_start = 0
        d_vlm = int(manifest["model"]["d_vlm"])
        for shard_number, shard in enumerate(shards):
            if not isinstance(shard, dict):
                raise ValueError(f"Malformed feature shard {shard_number}")
            if shard.get("row_start") != expected_start:
                raise ValueError("Feature shard row ranges are not contiguous")
            row_end = shard.get("row_end")
            if type(row_end) is not int or row_end <= expected_start:
                raise ValueError("Invalid feature shard row range")
            num_tokens = shard.get("num_tokens")
            if type(num_tokens) is not int or num_tokens < 1:
                raise ValueError("Invalid feature shard token count")
            expected_start = row_end
            feature_path = _validated_shard_path(
                directory=directory,
                metadata=shard.get("features"),
                scope="features",
            )
            mask_path = _validated_shard_path(
                directory=directory,
                metadata=shard.get("mask"),
                scope="mask",
            )
            feature_array = np.load(feature_path, mmap_mode="r", allow_pickle=False)
            mask_array = np.load(mask_path, mmap_mode="r", allow_pickle=False)
            rows = row_end - shard["row_start"]
            if feature_array.dtype != np.uint16:
                raise ValueError("Feature shard must store BF16 bits as uint16")
            if mask_array.dtype != np.bool_:
                raise ValueError("Feature mask shard must store booleans")
            if feature_array.shape != (rows, num_tokens, d_vlm):
                raise ValueError("Feature shard shape does not match manifest")
            if mask_array.shape != (rows, num_tokens):
                raise ValueError("Mask shard shape does not match manifest")
            features.append(feature_array)
            masks.append(mask_array)
        if expected_start != sample_count:
            raise ValueError("Feature shard row totals do not match sample count")

        return cls(
            manifest=manifest,
            directory=directory,
            features=features,
            masks=masks,
            index=index,
        )

    def rows_for_keys(self, *, keys: list[tuple[str, str, int]]) -> list[int]:
        """Map ordered sample identities to canonical cache row numbers."""
        rows = []
        for raw_key in keys:
            key = (
                _require_string(value=raw_key[0], name="task"),
                _require_string(value=raw_key[1], name="episode"),
                _require_frame(value=raw_key[2]),
            )
            if key not in self._index:
                raise KeyError(f"Missing cached features for sample {key}")
            rows.append(self._index[key])
        return rows

    def max_tokens(self) -> int:
        """Return the widest shard token dimension needed for one GPU array."""
        return max(int(shard["num_tokens"]) for shard in self.manifest["shards"])

    def resident_bytes_estimate(self) -> int:
        """Estimate fixed-width BF16 feature and visibility-mask storage bytes."""
        max_tokens = self.max_tokens()
        rows = self.manifest["sample_count"]
        return rows * max_tokens * self.d_vlm * 2 + rows * max_tokens

    def materialize(self, *, device: torch.device):
        """Copy all cached rows into fixed-width token and visibility tensors."""
        max_tokens = self.max_tokens()
        rows = self.manifest["sample_count"]
        features = torch.zeros(
            (rows, max_tokens, self.d_vlm),
            dtype=torch.bfloat16,
            device=device,
        )
        visible = torch.zeros((rows, max_tokens), dtype=torch.bool, device=device)
        for shard_number, shard in enumerate(self.manifest["shards"]):
            row_start = shard["row_start"]
            row_end = shard["row_end"]
            tokens = shard["num_tokens"]
            source_features = self._features[shard_number]
            source_masks = self._masks[shard_number]
            for offset in range(0, row_end - row_start, 256):
                end = min(offset + 256, row_end - row_start)
                feature_block = np.array(source_features[offset:end], copy=True)
                feature_tensor = torch.from_numpy(feature_block).view(torch.bfloat16)
                features[row_start + offset: row_start + end, :tokens].copy_(
                    feature_tensor.to(device=device, dtype=torch.bfloat16)
                )
                mask_block = np.array(source_masks[offset:end], copy=True)
                visible[row_start + offset: row_start + end, :tokens].copy_(
                    torch.from_numpy(mask_block).to(device=device, dtype=torch.bool)
                )
        return features, visible

    def gather(
        self,
        *,
        keys: list[tuple[str, str, int]],
        device: torch.device,
        dtype: torch.dtype):
        """Gather and right-pad cached rows in the requested batch order."""
        if not keys:
            raise ValueError("Cannot gather an empty feature batch")
        selected = []
        max_tokens = 0
        for raw_key in keys:
            key = (
                _require_string(value=raw_key[0], name="task"),
                _require_string(value=raw_key[1], name="episode"),
                _require_frame(value=raw_key[2]),
            )
            if key not in self._index:
                raise KeyError(f"Missing cached features for sample {key}")
            row = self._index[key]
            shard_index, local_index = 0, row
            for shard_number, shard in enumerate(self.manifest["shards"]):
                if shard["row_start"] <= row < shard["row_end"]:
                    shard_index = shard_number
                    local_index = row - shard["row_start"]
                    break
            else:
                raise ValueError(f"Cached row {row} is outside every shard")
            feature_row = self._features[shard_index][local_index]
            mask_row = self._masks[shard_index][local_index]
            selected.append((feature_row, mask_row))
            max_tokens = max(max_tokens, int(feature_row.shape[0]))

        tokens = torch.zeros((len(selected), max_tokens, self.d_vlm), dtype=dtype)
        key_padding_mask = torch.ones((len(selected), max_tokens), dtype=torch.bool)
        for row, (feature_row, mask_row) in enumerate(selected):
            tokens_in_row = int(feature_row.shape[0])
            bits = torch.from_numpy(np.array(feature_row, copy=True))
            visible = torch.from_numpy(np.array(mask_row, copy=True))
            tokens[row, :tokens_in_row] = bits.view(torch.bfloat16).to(dtype=dtype)
            key_padding_mask[row, :tokens_in_row] = ~visible
        return tokens.to(device), key_padding_mask.to(device)


def _validate_manifest_header(*, manifest):
    if not isinstance(manifest, dict):
        raise ValueError("Feature cache manifest must be an object")
    if manifest.get("format_version") != FEATURE_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported feature cache format_version: expected {FEATURE_FORMAT_VERSION}"
        )
    required = (
        "artifact_id",
        "sample_count",
        "dataset",
        "model",
        "processor",
        "extraction",
        "software_provenance",
        "hardware_provenance",
        "keys",
        "instructions",
        "shards",
    )
    missing = [key for key in required if key not in manifest]
    if missing:
        raise ValueError(f"Missing feature manifest key(s): {', '.join(missing)}")
    extraction = manifest["extraction"]
    if not isinstance(extraction, dict):
        raise ValueError("Invalid feature extraction metadata")
    if extraction.get("code_version") != EXTRACTION_CODE_VERSION:
        raise ValueError("Unsupported feature extraction code_version")
    if extraction.get("dtype") != FEATURE_DTYPE or extraction.get("bytes_per_value") != 2:
        raise ValueError("Feature cache must use BF16 storage")
    if extraction.get("mask_convention") != MASK_CONVENTION:
        raise ValueError("Unsupported feature mask convention")
    if extraction.get("camera_obs_keys") != list(CAMERA_OBS_KEYS):
        raise ValueError("Feature cache camera order does not match the dataset")
    if extraction.get("attention_backend") != "flash_attention_2":
        raise ValueError("Unsupported feature attention backend")
    if extraction.get("shuffle") is not False or extraction.get("drop_last") is not False:
        raise ValueError("Feature extraction must use canonical unshuffled order")
    if extraction.get("padding_policy") != "processor_padding_per_extraction_batch":
        raise ValueError("Unsupported feature padding policy")
    processor = manifest["processor"]
    if (
        not isinstance(processor, dict)
        or processor.get("longest_edge") != 512
        or processor.get("add_special_tokens") is not False
        or processor.get("padding") is not True
    ):
        raise ValueError("Feature processor settings do not match the extraction contract")
    if not isinstance(manifest["software_provenance"], dict) or not isinstance(
        manifest["hardware_provenance"], dict
    ):
        raise ValueError("Invalid feature provenance metadata")
    dataset = manifest["dataset"]
    if not isinstance(dataset, dict) or not isinstance(dataset.get("digest"), str):
        raise ValueError("Invalid feature dataset metadata")
    model = manifest["model"]
    if not isinstance(model, dict):
        raise ValueError("Invalid feature model metadata")
    for key in ("vlm_id", "vlm_revision"):
        if not isinstance(model.get(key), str) or not model[key]:
            raise ValueError(f"Invalid feature model metadata: {key}")
    if type(model.get("d_vlm")) is not int or model["d_vlm"] < 1:
        raise ValueError("Invalid feature model metadata: d_vlm")
    if type(manifest["sample_count"]) is not int or manifest["sample_count"] < 1:
        raise ValueError("Invalid feature sample count")
    if not isinstance(manifest["keys"], list) or not isinstance(manifest["instructions"], list):
        raise ValueError("Feature keys and instructions must be lists")
    if not isinstance(manifest["shards"], list) or not manifest["shards"]:
        raise ValueError("Feature cache must contain at least one shard")


def _is_partial_shard_file(path: Path) -> bool:
    name = path.name
    return (
        name.startswith("shard-")
        and (name.endswith(".features.npy") or name.endswith(".mask.npy"))
    )


def _validated_shard_path(*, directory: Path, metadata, scope: str) -> Path:
    if not isinstance(metadata, dict):
        raise ValueError(f"Malformed feature shard {scope} metadata")
    name = metadata.get("path")
    if not isinstance(name, str) or not name or Path(name).name != name:
        raise ValueError(f"Invalid feature shard {scope} filename")
    expected_bytes = metadata.get("bytes")
    expected_digest = metadata.get("sha256")
    if type(expected_bytes) is not int or expected_bytes < 1:
        raise ValueError(f"Invalid feature shard {scope} byte size")
    if (
        not isinstance(expected_digest, str)
        or len(expected_digest) != 64
        or any(char not in "0123456789abcdef" for char in expected_digest)
    ):
        raise ValueError(f"Invalid feature shard {scope} checksum")
    path = directory / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing feature shard file: {path}")
    if path.stat().st_size != expected_bytes:
        raise ValueError(f"Feature shard {scope} byte size mismatch: {name}")
    if _sha256_file(path) != expected_digest:
        raise ValueError(f"Feature shard {scope} checksum mismatch: {name}")
    return path
