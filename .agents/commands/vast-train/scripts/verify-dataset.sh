#!/usr/bin/env bash
# Verify every uploaded dataset file by size and SHA-256, then load the schema.
set -euo pipefail
cd /workspace/nano-pi0
/root/.local/bin/uv run --locked python - <<'PY'
import hashlib
import json
import os
from pathlib import Path

manifest = json.loads(Path(os.environ["DATASET_MANIFEST"]).read_text())
root = Path(os.environ["DATASET_PATH"])
files = manifest["files"]
for relative, expected in sorted(files.items()):
    path = root / relative
    assert path.is_file(), f"Missing dataset file: {relative}"
    assert path.stat().st_size == expected["bytes"], f"Dataset size mismatch: {relative}"
    checksum = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            checksum.update(block)
    assert checksum.hexdigest() == expected["sha256"], f"Dataset SHA-256 mismatch: {relative}"
from nano_pi0.dataset import LiberoSpatialDataset

dataset = LiberoSpatialDataset()
assert len(dataset) > 0
assert len(dataset.cameras) == 2
print(f"Dataset verified: {len(files)} files, {len(dataset)} samples")
PY
