#!/usr/bin/env bash
# Run nano-pi0 training inside a fresh instance and write terminal markers.
set -o pipefail

readonly CONTROL_DIR=/workspace/nano-pi0/.vast-train
readonly PROJECT_DIR=/workspace/nano-pi0
readonly LOG_FILE="$CONTROL_DIR/logs/training.log"
readonly TRAIN_CONFIG="${TRAIN_CONFIG:-$CONTROL_DIR/train-config.yaml}"

write_marker() {
  local path="$1"
  local value="$2"
  printf '%s\n' "$value" > "${path}.tmp"
  mv "${path}.tmp" "$path"
}

terminal_marker_written=false
runner_pid=""

capture_failure_resources() {
  local exit_code="$1"
  {
    printf 'timestamp=%s exit_code=%s\n' "$(date -Iseconds)" "$exit_code"
    df -h /dev/shm
    free -b
    for path in \
      /sys/fs/cgroup/memory.events \
      /sys/fs/cgroup/memory.current \
      /sys/fs/cgroup/memory.peak \
      /sys/fs/cgroup/memory.max \
      /sys/fs/cgroup/memory/memory.failcnt \
      /sys/fs/cgroup/memory/memory.max_usage_in_bytes \
      /sys/fs/cgroup/memory/memory.oom_control \
      /sys/fs/cgroup/memory/memory.limit_in_bytes; do
      if [ -r "$path" ]; then
        printf '%s: ' "$path"
        tr '\n' ' ' < "$path"
        printf '\n'
      fi
    done
  } > "${CONTROL_DIR}/logs/failure-resources.txt" 2>&1
}

mark_failed() {
  local exit_code="${1:-1}"
  if [ -f "${CONTROL_DIR}/state/completed" ]; then
    terminal_marker_written=true
    return
  fi
  if [ "$terminal_marker_written" != true ]; then
    capture_failure_resources "$exit_code"
    write_marker "${CONTROL_DIR}/state/failed" "failed ${exit_code}"
    terminal_marker_written=true
  fi
}

stop_runner() {
  local exit_code="$1"
  if [ -n "$runner_pid" ]; then
    kill -TERM -- "-$runner_pid" 2>/dev/null || true
    wait "$runner_pid" 2>/dev/null || true
  fi
  mark_failed "$exit_code"
  exit "$exit_code"
}

on_exit() {
  local exit_code=$?
  if [ "$terminal_marker_written" != true ]; then
    test "$exit_code" -ne 0 || exit_code=1
    mark_failed "$exit_code"
  fi
}

trap on_exit EXIT
trap 'stop_runner 129' HUP
trap 'stop_runner 130' INT
trap 'stop_runner 143' TERM

test -d "${CONTROL_DIR}/logs" || { echo "ERROR: missing log directory" >&2; exit 1; }
test -d "${CONTROL_DIR}/state" || { echo "ERROR: missing state directory" >&2; exit 1; }
test ! -e "${CONTROL_DIR}/state/completed" || { echo "ERROR: completed marker already exists" >&2; exit 1; }
test ! -e "${CONTROL_DIR}/state/failed" || { echo "ERROR: failed marker already exists" >&2; exit 1; }
test ! -e "${CONTROL_DIR}/state/run-status" || { echo "ERROR: run-status marker already exists" >&2; exit 1; }
test -f "$TRAIN_CONFIG" || { echo "ERROR: missing training config" >&2; exit 1; }

cd "$PROJECT_DIR" || exit 1
touch "$LOG_FILE" || exit 1
if [ -f "$CONTROL_DIR/hf.env" ]; then
  set -a
  # shellcheck disable=SC1091
  source "$CONTROL_DIR/hf.env"
  set +a
fi
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export TRAIN_CONFIG
# The trainer waits for this instance's independent backup service before scoring.
export NANO_PI0_BACKUP_STATE="$CONTROL_DIR/state"

# The uploaded config is renamed; only an exact copy selects a dedicated entrypoint.
entrypoint=scripts/train.py
if [ -n "${EVAL_RUN_ID:-}" ]; then
  entrypoint=scripts/vast_eval.py
else
  for spec in \
    "configs/benchmark-rollouts.yaml:scripts/benchmark_rollouts.py" \
    "configs/benchmark-followup.yaml:scripts/benchmark_followup.py" \
    "configs/benchmark-evaluation.yaml:scripts/benchmark_evaluation.py" \
    "configs/benchmark-dataloader.yaml:scripts/benchmark_dataloader.py"; do
    config_path="${spec%%:*}"
    script_path="${spec#*:}"
    cmp -s "$TRAIN_CONFIG" "$config_path"
    compare_status=$?
    if [ "$compare_status" -eq 0 ]; then
      entrypoint="$script_path"
      break
    fi
    test "$compare_status" -eq 1 || { echo "ERROR: cannot compare training configs" >&2; exit 1; }
  done
fi

setsid bash -c '
  set -o pipefail
  # Consume the private file once, only in the training process group.
  set +x
  unset WANDB_API_KEY
  if [ "${WANDB_ENABLED:-no}" = yes ]; then
    if ! IFS= read -r WANDB_API_KEY < "$3/wandb.key" || [ -z "$WANDB_API_KEY" ]; then
      echo "ERROR: missing WANDB_API_KEY for W&B-enabled training" >&2
      exit 1
    fi
    rm -f "$3/wandb.key" || exit 1
  fi
  train() {
    if [ -n "$WANDB_API_KEY" ]; then
      # Never send a transferred key to an endpoint inherited from the rental.
      export WANDB_API_KEY WANDB_MODE=online WANDB_BASE_URL=https://api.wandb.ai
    fi
    local -a args=("$1" --config "$TRAIN_CONFIG")
    if [ -n "${EVAL_RUN_ID:-}" ]; then
      set -a
      # shellcheck disable=SC1091
      source "$2/s3-env.env"
      set +a
      args+=(--source-run-id "$EVAL_RUN_ID")
      if [ -n "${EVAL_CHECKPOINT_STEP:-}" ]; then
        args+=(--checkpoint-step "$EVAL_CHECKPOINT_STEP")
      fi
      if [ "${PROFILE_ROLLOUTS:-no}" = yes ]; then
        args+=(--profile-rollouts)
      fi
    elif [ "${RESUME_ENABLED:-no}" = yes ]; then
      [ "$1" = scripts/train.py ] && [ -s "$2/resume.pt" ] || exit 1
      args+=(--resume "$2/resume.pt")
    fi
    exec /root/.local/bin/uv run --locked python "${args[@]}"
  }
  # Filter accidental key echoes before they reach tmux or training.log.
  if [ -n "$WANDB_API_KEY" ]; then
    train "$2" "$3" 2>&1 | while IFS= read -r line || [ -n "$line" ]; do
      printf "%s\n" "${line//"$WANDB_API_KEY"/[redacted]}"
    done | tee -a "$1"
  else
    train "$2" "$3" 2>&1 | tee -a "$1"
  fi
' bash "$LOG_FILE" "$entrypoint" "$CONTROL_DIR" &
runner_pid=$!
write_marker "${CONTROL_DIR}/state/runner-pid" "$runner_pid"

# Do not publish readiness until the process group survives initialization.
sleep 2
if ! kill -0 "$runner_pid" 2>/dev/null; then
  wait "$runner_pid"
  exit_code=$?
  test "$exit_code" -ne 0 || exit_code=1
  mark_failed "$exit_code"
  exit "$exit_code"
fi
write_marker "${CONTROL_DIR}/state/run-status" "running"

wait "$runner_pid"
exit_code=$?
if [ "$exit_code" -eq 0 ]; then
  write_marker "${CONTROL_DIR}/state/completed" "succeeded 0"
  terminal_marker_written=true
else
  mark_failed "$exit_code"
fi
exit "$exit_code"
