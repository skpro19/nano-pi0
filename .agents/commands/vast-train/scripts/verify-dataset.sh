#!/usr/bin/env bash
# Verify every uploaded dataset file by size and SHA-256, then load the configured schema.
set -euo pipefail
cd /workspace/nano-pi0
: "${DATASET_PATH:?Dataset root is required}"
: "${DATASET_MANIFEST:?Dataset manifest is required}"
/root/.local/bin/uv run --locked python \
  .agents/commands/vast-train/scripts/verify_dataset.py \
  --config .vast-train/train-config.yaml \
  --manifest "$DATASET_MANIFEST" \
  --root "$DATASET_PATH"
