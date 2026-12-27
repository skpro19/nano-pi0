#!/usr/bin/env bash
# Continue a completed baseline on its original device, never provision another.
set -euo pipefail
umask 077
base=/workspace/nano-pi0
state=$base/.vast-train/state
run=$1
commit=$2
gpu=$3
cd "/workspace/comparison-$run"
mkdir results
exec >>results/suite.log 2>&1
trap 'echo "failed at line $LINENO" > results/failed' ERR
printf '%s\n' waiting-for-baseline > results/status
while [[ ! -e $state/completed || ! -e $state/backup-final-succeeded ]]; do
  if [[ -e $state/failed || -e $state/backup-failed || $SECONDS -gt 5400 ]]; then
    echo 'baseline or backup failed' > results/failed
    exit 1
  fi
  sleep 15
done
[[ $(<"$state/run-name") == "$run" ]]
cp "$base/outputs/checkpoints/$run/latest.pt" results/frozen.pt
# Bind the frozen copy to the final checkpoint, not an intermediate periodic save.
.venv/bin/python - "$state/backup-final-proof" "$run" <<'PY'
import hashlib, json, pathlib, sys
proof = json.loads(pathlib.Path(sys.argv[1]).read_text())
if (proof['run_name'] != sys.argv[2] or proof['global_step'] != 800 or
        proof['sha256'] != hashlib.sha256(pathlib.Path('results/frozen.pt').read_bytes()).hexdigest()):
    raise RuntimeError('Invalid baseline proof')
PY
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
set -a
source "$base/.vast-train/hf.env"
set +a
for case_id in E1 E2 E3 E4 E5 E6; do
  [[ $(git rev-parse HEAD) == "$commit" ]]
  [[ $(nvidia-smi --query-gpu=uuid --format=csv,noheader) == "$gpu" ]]
  printf '%s\n' "$case_id" > results/status
  echo "$(date -Is) starting $case_id"
  timeout -k 60 3600 /root/.local/bin/uv run --locked --no-sync python scripts/compare_rollouts.py \
    --case "$case_id" --checkpoint results/frozen.pt --output "results/$case_id.json"
done
printf '%s\n' complete > results/status
