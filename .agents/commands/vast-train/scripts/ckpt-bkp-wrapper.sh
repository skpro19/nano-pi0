#!/bin/bash
# Periodically sync checkpoints and TensorBoard events to S3 until training is terminal.
set -o pipefail

readonly CONTROL_DIR=/workspace/nano-pi0/.vast-train
readonly PROJECT_DIR=/workspace/nano-pi0
readonly HELPERS=/workspace/nano-pi0/.agents/commands/vast-train/scripts
readonly CONFIG_PATH="${CONFIG_PATH:-$CONTROL_DIR/train-config.yaml}"
readonly BACKUP_LOG="$CONTROL_DIR/logs/backup.log"

write_marker() {
  local path="$1"
  local value="$2"
  printf '%s\n' "$value" > "${path}.tmp"
  mv "${path}.tmp" "$path"
}

fail_backup() {
  local exit_code="${1:-1}"
  printf '{"timestamp":"%s","exit_code":%d}\n' \
    "$(date -Iseconds)" "$exit_code" > "${CONTROL_DIR}/state/backup-failed.tmp"
  mv "${CONTROL_DIR}/state/backup-failed.tmp" "${CONTROL_DIR}/state/backup-failed"
  exit "$exit_code"
}

test -d "${CONTROL_DIR}/state" || { echo "ERROR: missing state directory" >&2; exit 1; }
test -f "${CONTROL_DIR}/s3-env.env" || { echo "ERROR: missing S3 environment file" >&2; fail_backup 1; }
test ! -e "${CONTROL_DIR}/state/backup-failed" || { echo "ERROR: backup failure marker already exists" >&2; exit 1; }
cd "$PROJECT_DIR" || fail_backup 1
set -a
# shellcheck disable=SC1091
source "$CONTROL_DIR/s3-env.env"
set +a

write_marker "${CONTROL_DIR}/state/backup-running" "$(date +%s%N)"

run_name=""
for _ in $(seq 1 360); do
  if run_name=$(/root/.local/bin/uv run --locked python "$HELPERS/backup.py" discover \
      --config "$CONFIG_PATH" 2>/dev/null); then
    break
  fi
  run_name=""
  sleep 5
done
test -n "$run_name" || {
  echo "ERROR: no run-specific training artifact appeared within 1800 seconds" >&2
  fail_backup 1
}
write_marker "${CONTROL_DIR}/state/backup-artifact-ready" "$(date +%s%N)"
write_marker "${CONTROL_DIR}/state/run-name" "$run_name"

# Keep the same command arguments through all timeout attempts.
run_retry_cycle() {
  label="$1"
  quiet_stdout="$2"
  shift 2
  cycle_id=$(date +%s%N)
  write_marker "${CONTROL_DIR}/state/backup-cycle-started" "$cycle_id"

  retry_delay=30
  attempt=0
  exit_code=0
  while [ "$attempt" -lt 3 ]; do
    attempt=$((attempt + 1))
    write_marker "${CONTROL_DIR}/state/backup-heartbeat" \
      "cycle=${cycle_id} attempt=${attempt} timestamp=$(date -Iseconds)"
    if [ "$quiet_stdout" = yes ]; then
      timeout --signal=TERM --kill-after=30s 30m "$@" \
        2>&1 >/dev/null | tee -a "$BACKUP_LOG"
    else
      timeout --signal=TERM --kill-after=30s 30m "$@" \
        2>&1 | tee -a "$BACKUP_LOG"
    fi
    exit_code=${PIPESTATUS[0]}
    if [ "$exit_code" -eq 0 ]; then
      return 0
    fi
    if [ "$attempt" -lt 3 ]; then
      echo "${label} attempt ${attempt} failed (exit=${exit_code}), retrying in ${retry_delay}s"
      sleep "$retry_delay"
      retry_delay=$((retry_delay * 2))
    fi
  done

  printf 'FAILED cycle=%s exit=%d attempts=%d timestamp=%s\n' \
    "$cycle_id" "$exit_code" "$attempt" "$(date -Iseconds)" >> "$BACKUP_LOG"
  printf '{"timestamp":"%s","exit_code":%d,"attempts":%d}\n' \
    "$(date -Iseconds)" "$exit_code" "$attempt" \
    > "${CONTROL_DIR}/state/backup-failed.tmp"
  mv "${CONTROL_DIR}/state/backup-failed.tmp" "${CONTROL_DIR}/state/backup-failed"
  return "$exit_code"
}

# Keep the same sync arguments (including final proof) through all retries.
run_backup_cycle() {
  run_retry_cycle backup no \
    /root/.local/bin/uv run --locked python "$HELPERS/backup.py" sync \
    --config "$CONFIG_PATH" --run-name "$run_name" "$@" || return "$?"
  write_marker "${CONTROL_DIR}/state/backup-last-succeeded" "$cycle_id"
  return 0
}

training_barrier_processed=no

# Sync and verify the final training snapshots before automatic rollouts begin.
process_training_barrier() {
  local completed_id verified_id
  completed_id=$(cat "${CONTROL_DIR}/state/training-completed" 2>/dev/null || true)
  if [ -z "$run_name" ] || [ "$completed_id" != "$run_name" ]; then
    echo "ERROR: training-completed run ID mismatch" >&2
    fail_backup 1
  fi
  if [ -f "${CONTROL_DIR}/state/training-backup-verified" ]; then
    verified_id=$(cat "${CONTROL_DIR}/state/training-backup-verified" 2>/dev/null || true)
    if [ "$verified_id" != "$run_name" ]; then
      echo "ERROR: training-backup-verified run ID mismatch" >&2
      fail_backup 1
    fi
    training_barrier_processed=yes
    return 0
  fi
  echo "Preparing training backup before evaluation for run ${run_name}"
  run_retry_cycle prepare-evaluation yes \
    /root/.local/bin/uv run --locked python "$HELPERS/backup.py" prepare-evaluation \
    --config "$CONFIG_PATH" --run-name "$completed_id" || return "$?"
  write_marker "${CONTROL_DIR}/state/training-backup-verified" "$completed_id" || fail_backup 1
  training_barrier_processed=yes
}

wait_between_cycles() {
  if [ "$training_barrier_processed" = yes ]; then
    sleep 120
    return
  fi
  # Poll cheaply so a training-completed barrier is handled without a 120s stall.
  for _ in $(seq 1 120); do
    if [ -e "${CONTROL_DIR}/state/training-completed" ] \
        || [ -e "${CONTROL_DIR}/state/completed" ] \
        || [ -e "${CONTROL_DIR}/state/failed" ]; then
      return 0
    fi
    sleep 1
  done
}

while true; do
  # Process the pre-evaluation barrier exactly once before any terminal handling.
  if [ "$training_barrier_processed" != yes ] \
      && [ -e "${CONTROL_DIR}/state/training-completed" ]; then
    process_training_barrier || exit "$?"
  fi

  # Only a cycle started after training terminates can publish a final marker.
  if [ -e "${CONTROL_DIR}/state/completed" ] || [ -e "${CONTROL_DIR}/state/failed" ]; then
    if [ -f "${CONTROL_DIR}/logs/training.log" ]; then
      tail -c 2097152 "${CONTROL_DIR}/logs/training.log" \
        > "$CONTROL_DIR/logs/training-log-tail.txt"
    fi
    if [ -e "${CONTROL_DIR}/state/completed" ]; then
      proof="${CONTROL_DIR}/state/backup-final-proof"
      run_backup_cycle --final-proof "$proof" || exit "$?"
      test -s "$proof" || fail_backup 1
    else
      run_backup_cycle || exit "$?"
    fi
    write_marker "${CONTROL_DIR}/state/backup-final-succeeded" "$cycle_id" || fail_backup 1
    exit 0
  fi

  run_backup_cycle || exit "$?"
  if [ ! -e "${CONTROL_DIR}/state/completed" ] && [ ! -e "${CONTROL_DIR}/state/failed" ]; then
    wait_between_cycles
  fi
done
