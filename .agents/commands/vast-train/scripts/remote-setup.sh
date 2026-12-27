#!/usr/bin/env bash
# Idempotent remote setup for a fresh nano-pi0 training instance.
# GIT_COMMIT, GIT_BRANCH, REPO_URL, LIBERO_URL, LIBERO_COMMIT come on stdin.
set -euo pipefail
export GIT_TERMINAL_PROMPT=0
export DEBIAN_FRONTEND=noninteractive
PROJECT=/workspace/nano-pi0
: "${GIT_BRANCH:?Selected Git branch is required}"
: "${GIT_COMMIT:?Pinned Git commit is required}"
: "${REPO_URL:?Repository URL is required}"
: "${LIBERO_URL:?LIBERO URL is required}"
: "${LIBERO_COMMIT:?Pinned LIBERO commit is required}"
echo 'Setup: checking out the pinned training repository'
git check-ref-format --branch "$GIT_BRANCH" >/dev/null
if [ ! -d "$PROJECT/.git" ]; then
  test ! -e "$PROJECT" || { echo 'Existing non-clone project directory; refusing replacement' >&2; exit 2; }
  git clone --branch "$GIT_BRANCH" --single-branch "$REPO_URL" "$PROJECT"
fi
if [ -e "$PROJECT/.vast-train/state/run-status" ] || tmux has-session -t =train 2>/dev/null; then
  echo 'Training already launched; setup cannot replace its inputs' >&2
  exit 2
fi
git -C "$PROJECT" fetch --no-tags origin "$GIT_COMMIT"
git -C "$PROJECT" checkout --detach "$GIT_COMMIT"
test "$(git -C "$PROJECT" rev-parse HEAD)" = "$GIT_COMMIT"
mkdir -p "$PROJECT/.vast-train/"{logs,state}
chmod 700 "$PROJECT/.vast-train"
echo 'Setup: installing uv and system dependencies'
if [ ! -x /root/.local/bin/uv ]; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
apt-get update -qq
apt-get install -y -qq awscli tmux build-essential git curl libgl1 libglib2.0-0 libegl1 libgles2 libglfw3
# The locked, non-package uv project does not depend on the LIBERO checkout.
# Join both jobs before imports or credential transfer, even on checkout failure.
cd "$PROJECT"
echo 'Setup: syncing locked Python dependencies and fetching pinned LIBERO in parallel'
/root/.local/bin/uv sync --locked </dev/null &
sync_pid=$!
trap 'kill "$sync_pid" 2>/dev/null || :; wait "$sync_pid" 2>/dev/null || :' EXIT

# Pin the LIBERO checkout required for closed-loop rollout evaluation.
LIBERO="$PROJECT/third_party/LIBERO"
if [ ! -d "$LIBERO/.git" ]; then
  mkdir -p "$PROJECT/third_party"
  git init "$LIBERO"
  git -C "$LIBERO" remote add origin "$LIBERO_URL"
fi
git -C "$LIBERO" fetch --depth 1 origin "$LIBERO_COMMIT"
git -C "$LIBERO" checkout --detach FETCH_HEAD
test "$(git -C "$LIBERO" rev-parse HEAD)" = "$LIBERO_COMMIT"
test -d "$LIBERO/libero/libero/assets"
echo 'Setup: LIBERO assets verified; checking Python dependency sync'
wait "$sync_pid"
trap - EXIT
echo 'Setup: verifying CUDA, imports, EGL rendering and LIBERO'
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl /root/.local/bin/uv run --locked python - <<'PY'
import json
import os
from pathlib import Path
import sys
import tempfile

import mujoco
import robosuite
import torch
import transformers
import yaml

if not torch.cuda.is_available():
    raise RuntimeError("CUDA unavailable")
if "RTX 4090" not in torch.cuda.get_device_name(0):
    raise RuntimeError("GPU is not an RTX 4090")
libero_root = Path("third_party/LIBERO/libero/libero").resolve()
if not (libero_root / "assets").is_dir():
    raise RuntimeError("LIBERO assets missing")
paths = {
    "benchmark_root": str(libero_root),
    "assets": str(libero_root / "assets"),
    "bddl_files": str(libero_root / "bddl_files"),
    "init_states": str(libero_root / "init_files"),
    "datasets": str(Path("datasets").resolve()),
}
with tempfile.TemporaryDirectory(prefix="nano-pi0-setup-") as directory:
    (Path(directory) / "config.yaml").write_text(json.dumps(paths), encoding="utf-8")
    os.environ["LIBERO_CONFIG_PATH"] = directory
    sys.path.insert(0, str(Path("third_party/LIBERO").resolve()))
    from libero.libero.envs import TASK_MAPPING  # noqa: F401
model = mujoco.MjModel.from_xml_string(
    "<mujoco><worldbody><body><geom type='sphere' size='0.1'/></body></worldbody></mujoco>")
data = mujoco.MjData(model)
renderer = mujoco.Renderer(model, height=84, width=84)
renderer.update_scene(data)
frame = renderer.render()
renderer.close()
if frame.shape != (84, 84, 3) or str(frame.dtype) != "uint8":
    raise RuntimeError(f"Unexpected rendered frame shape/dtype: {frame.shape}/{frame.dtype}")
print("CUDA/imports/EGL/LIBERO verified")
PY
