#!/bin/bash
# Detached local watcher for a vast-train run.
#
# Usage:
#   local-watcher.sh [RUN_DIR]
#
# RUN_DIR is a `.vast-train-local/nano-pi0-<INSTANCE_ID>/` directory containing
# `setup.env`. When omitted it defaults to the directory holding this script, so
# the intended use is to copy this file to `$RUN_DIR/watcher.sh` and launch:
#
#   setsid nohup bash "$RUN_DIR/watcher.sh" >"$RUN_DIR/watcher.out" 2>&1 </dev/null &
#
# The watcher owns the cleanup decision for exactly one instance. It reads the
# remote run state over SSH and may only destroy the instance after a directly
# observed remote `state/completed` / `state/failed` marker. Connectivity
# failures never open the gate; they keep the watcher in its retry loop.
#
# Environment overrides (all optional):
#   REPO, UV, POLL_SECONDS, WATCHER_DRY_RUN, S3_BUCKET,
#   S3_CHECKPOINT_BASE, S3_RUNS_BASE, AWS_PROFILE, AWS_REGION, VAST_API_KEY,
#   DESTROY_ON_BACKUP_FAILURE (default: no)

set -o pipefail

RUN_DIR="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
SETUP_ENV="$RUN_DIR/setup.env"
test -f "$SETUP_ENV" || { echo "ERROR: missing $SETUP_ENV" >&2; exit 1; }
# One watcher owns this instance.
exec 8>"$RUN_DIR/watcher.lock" || exit 1
flock -n 8 || { echo 'Watcher already owns this run' >&2; exit 1; }

# shellcheck disable=SC1090
set -a
source "$SETUP_ENV" || exit 1
set +a

REPO="${REPO:-$(cd "$RUN_DIR/../.." && pwd)}"
UV="${UV:-$(command -v uv || true)}"
command -v "$UV" >/dev/null || { echo "ERROR: uv not found; set UV" >&2; exit 1; }

POLL_SECONDS="${POLL_SECONDS:-30}"
WATCHER_DRY_RUN="${WATCHER_DRY_RUN:-no}"

S3_BUCKET="${S3_BUCKET:-nano-pi0}"
S3_CHECKPOINT_BASE="${S3_CHECKPOINT_BASE:-checkpoints}"
S3_RUNS_BASE="${S3_RUNS_BASE:-runs}"
AWS_PROFILE="${AWS_PROFILE:-toy-pickplace-backup}"
AWS_REGION="${AWS_REGION:-ap-south-1}"

REMOTE_PROJECT="${REMOTE_PROJECT:-/workspace/nano-pi0}"
REMOTE_STATE="${REMOTE_STATE:-$REMOTE_PROJECT/.vast-train/state}"
REMOTE_LOG="${REMOTE_LOG:-$REMOTE_PROJECT/.vast-train/logs/training.log}"
TRAIN_SESSION="${TRAIN_SESSION:-train}"
BENCHMARK_MODE="${BENCHMARK_MODE:-training}"

SSH_SESSION="${SSH_SESSION:-}"
TB_SESSION="${TB_SESSION:-}"
# A reserved port is not a dashboard when training has opted out.
if [ "${TB_ENABLED:-}" = no ]; then
  TB_URL=disabled
fi
case "$SSH_KNOWN_HOSTS" in
  "") KNOWN_HOSTS="$RUN_DIR/known_hosts" ;;
  /*) KNOWN_HOSTS="$SSH_KNOWN_HOSTS" ;;
  *) KNOWN_HOSTS="$REPO/$SSH_KNOWN_HOSTS" ;;
esac

LOG="${WATCHER_LOG:-$RUN_DIR/watcher.log}"
REPORT="${REPORT:-$RUN_DIR/report.txt}"
PID_FILE="${WATCHER_PID:-$RUN_DIR/watcher.pid}"
READY_FILE="$RUN_DIR/watcher.ready"
# Linux process start ticks distinguish this watcher from a reused PID.
PROCESS_START_TICKS=$(awk '{print $22}' "/proc/$$/stat")
OWNER_FILE="${LOCAL_OWNER_FILE:-}"
LOCK_FILE=/tmp/nano-pi0-local-wrapper.lock

S3_CKPT_PREFIX="s3://${S3_BUCKET}/${S3_CHECKPOINT_BASE}"
S3_RUNS_PREFIX="s3://${S3_BUCKET}/${S3_RUNS_BASE}"

BACKUP_FINAL_TIMEOUT_SECONDS="${BACKUP_FINAL_TIMEOUT_SECONDS:-900}"
BACKUP_FINAL_SHORT_SECONDS="${BACKUP_FINAL_SHORT_SECONDS:-300}"
DESTROY_ON_BACKUP_FAILURE="${DESTROY_ON_BACKUP_FAILURE:-no}"
VERIFY_ATTEMPTS="${VERIFY_ATTEMPTS:-3}"

for required in INSTANCE_ID INSTANCE_LABEL SSH_HOST SSH_PORT CHECKPOINT_EVERY STEPS; do
  eval "value=\${$required:-}"
  test -n "$value" || { echo "ERROR: $required missing from $SETUP_ENV" >&2; exit 1; }
done

if [ -z "${VAST_API_KEY:-}" ]; then
  VAST_API_KEY="$(cat "$HOME/.config/vastai/vast_api_key" 2>/dev/null || true)"
fi
if [ -z "${VAST_API_KEY:-}" ] && [ -f "$REPO/.env" ]; then
  VAST_API_KEY="$(bash -c 'source "$1" >/dev/null 2>&1; printf "%s" "${VAST_API_KEY:-}"' watcher-key "$REPO/.env")"
fi
export VAST_API_KEY AWS_PROFILE AWS_REGION

SSH_OPTS=(
  -o "UserKnownHostsFile=$KNOWN_HOSTS"
  -o StrictHostKeyChecking=yes
  -o ConnectTimeout=15
  -o ServerAliveInterval=30
  -o ServerAliveCountMax=3
)

OUTCOME=unknown
FAILURE_REASON=""
RUN_NAME="${RUN_NAME:-}"
S3_VERIFY=not_checked
TB_VERIFY=not_checked
SUCCESS_BACKUP_VERIFIED=no
CLEANUP_STATUS=not_run
FINISHED=no
# A driver records launch intent before contacting the instance. On recovery,
# training may already have started even if this watcher has not observed it.
RUN_STARTED="${WATCHER_ASSUME_STARTED:-no}"
TRAINING_BACKUP=not_requested
PARTIAL_SYNC_FAILED=no
RUN_OBSERVED=no
TERMINAL_CONFIRMED=no
START_EPOCH=$(date +%s)

log() {
  printf '[%s] %s\n' "$(date -Is)" "$*" >>"$LOG"
}

ssh_remote() {
  timeout --signal=TERM --kill-after=5s 45s \
    ssh "${SSH_OPTS[@]}" -p "$SSH_PORT" "root@$SSH_HOST" "$@"
}

# Require an unambiguous ID and label. Inventory alone never authorizes cleanup.
instance_status() {
  local raw rc
  raw=$(timeout --signal=TERM --kill-after=5s 45s vastai show instances --raw 2>/dev/null)
  rc=$?
  if [ "$rc" -ne 0 ] || [ -z "$raw" ]; then
    echo unknown
    return
  fi
  printf '%s' "$raw" | jq -er --argjson id "$INSTANCE_ID" --arg label "$INSTANCE_LABEL" '
    if type != "array" or any(.[]; (.id | type) != "number") then "unknown"
    else map(select(.id == $id or .label == $label)) |
      if length == 0 then "absent"
      elif length == 1 and .[0].id == $id and .[0].label == $label then "exists"
      else "unknown" end
    end' 2>/dev/null || echo unknown
}

probe() {
  ssh_remote "cd $REMOTE_STATE 2>/dev/null || exit 3
    if tmux has-session -t =$TRAIN_SESSION 2>/dev/null; then echo TRAIN_SESSION=yes; else echo TRAIN_SESSION=no; fi
    if [ -e completed ]; then echo COMPLETED=yes; else echo COMPLETED=no; fi
    if [ -e failed ]; then echo FAILED=yes; else echo FAILED=no; fi
    if [ -e training-completed ]; then
      if [ -s run-name ] && cmp -s run-name training-completed && cmp -s run-name training-backup-verified; then
        echo TRAINING_BACKUP=verified
      else
        echo TRAINING_BACKUP=pending
      fi
    fi
    if [ -e run-status ]; then printf 'RUN_STATUS=%s\n' \"\$(cat run-status)\"; fi
    if [ -e run-name ]; then printf 'RUN_NAME=%s\n' \"\$(cat run-name)\"; fi
    line=\$(tr '\r' '\n' < $REMOTE_LOG 2>/dev/null | grep -v '^$' | tail -n 1)
    printf 'LAST_LOG=%s\n' \"\$line\"" 2>/dev/null
}

# If the driver died between durable intent and SSH dispatch, serialize with any
# delayed launcher. A runner request or any run evidence forbids a failure marker.
reconcile_unstarted_launch() (
  [ -n "${ITERATION_DIR:-}" ] && [ -f "$ITERATION_DIR/driver.lock" ] || return 1
  exec 9<"$ITERATION_DIR/driver.lock" || return 1
  flock -n 9 || return 1
  jq -e --argjson id "$INSTANCE_ID" --arg label "$INSTANCE_LABEL" '
    .training_launch_requested == true and .instance_id == $id and
    .run.instance_id == $id and .run.label == $label and .status == "awaiting_handoff"
  ' "$ITERATION_DIR/state.json" >/dev/null || return 1
  ssh_remote "cd $REMOTE_STATE && exec 9>launch.lock && flock -w 20 9 &&
    test ! -e runner-requested && test ! -e run-status && test ! -e train-pane &&
    test ! -e runner-pid && test ! -e completed && test ! -e failed &&
    printf 'failed launch driver\\n' > failed.tmp && mv failed.tmp failed"
)

wait_for_backup_final() {
  # Bound both the SSH subprocess and sleep by the remaining elapsed-time budget.
  local deadline=$((SECONDS + $1)) remaining limit
  while (( (remaining = deadline - SECONDS) > 0 )); do
    limit=$((remaining < 45 ? remaining : 45))
    if timeout --signal=KILL "${limit}s" ssh "${SSH_OPTS[@]}" -p "$SSH_PORT" "root@$SSH_HOST" \
        "test -e $REMOTE_STATE/backup-final-succeeded" 2>/dev/null; then
      return 0
    fi
    remaining=$((deadline - SECONDS))
    (( remaining > 0 )) || break
    sleep "$((remaining < 15 ? remaining : 15))"
  done
  return 1
}

verify_run() {
  local run="$1"
  local output rc proof
  proof=$(ssh_remote "cat $REMOTE_STATE/backup-final-proof" 2>>"$LOG") || {
    S3_VERIFY='failed: final proof unavailable'
    return 1
  }
  log "verifying required S3 artifacts for $run via backup.py verify"
  output=$(cd "$REPO" && S3_BUCKET="$S3_BUCKET" AWS_REGION="$AWS_REGION" \
    AWS_PROFILE="$AWS_PROFILE" "$UV" run --locked python \
    .agents/commands/vast-train/scripts/backup.py verify --run-name "$run" \
    --proof "$proof" --expected-step "$STEPS" 2>>"$LOG")
  rc=$?
  if [ "$rc" -eq 0 ]; then
    S3_VERIFY=$(printf '%s' "$output" | jq -r '.checkpoints // "verified"' 2>/dev/null || echo verified)
    TB_VERIFY=$(printf '%s' "$output" | jq -r '.tensorboard // "verified"' 2>/dev/null || echo verified)
    log "verification passed: s3=$S3_VERIFY tb=$TB_VERIFY"
    return 0
  fi
  S3_VERIFY=$(printf '%s' "$output" | jq -r '.checkpoints // empty' 2>/dev/null || true)
  TB_VERIFY=$(printf '%s' "$output" | jq -r '.tensorboard // empty' 2>/dev/null || true)
  S3_VERIFY="${S3_VERIFY:-failed: backup verification failed}"
  TB_VERIFY="${TB_VERIFY:-failed: backup verification failed}"
  log "verification failed: s3=$S3_VERIFY tb=$TB_VERIFY"
  return 1
}

cleanup() {
  if [ "$TERMINAL_CONFIRMED" = yes ]; then
    # A failed pre-evaluation backup is not a failed optimizer run. Protect its snapshots.
    if { [ "$OUTCOME" = success ] || [ "$TRAINING_BACKUP" = pending ] || [ "$PARTIAL_SYNC_FAILED" = yes ]; } \
        && [ "$SUCCESS_BACKUP_VERIFIED" != yes ] && [ "$DESTROY_ON_BACKUP_FAILURE" != yes ]; then
      log "cleanup refused: success backup/S3 verification incomplete; leaving instance untouched (set DESTROY_ON_BACKUP_FAILURE=yes to override)"
      CLEANUP_STATUS=refused_verification_failed
      return 0
    fi
    log "cleanup gate open: terminal marker confirmed; destroying"
  else
    log "cleanup refused: no remote terminal marker; leaving instance untouched"
    CLEANUP_STATUS=refused_gate_closed
    return 0
  fi

  if [ "$WATCHER_DRY_RUN" = yes ]; then
    log "cleanup dry run: would destroy instance $INSTANCE_ID ($INSTANCE_LABEL)"
    CLEANUP_STATUS=dry_run
    return 0
  fi

  if [ "$(instance_status)" != exists ]; then
    log 'cleanup refused: could not confirm exact instance ID and label'
    CLEANUP_STATUS=refused_identity_unverified
    return 0
  fi
  log "cleanup: destroying instance $INSTANCE_ID ($INSTANCE_LABEL)"
  if timeout --signal=TERM --kill-after=5s 60s vastai destroy instance "$INSTANCE_ID" -y >>"$LOG" 2>&1; then
    log "destroy command accepted"
  else
    log "destroy command returned non-zero"
  fi

  local status gone=no i
  for i in $(seq 1 24); do
    status=$(instance_status)
    if [ "$status" = absent ]; then
      gone=yes
      break
    fi
    if [ "$status" = unknown ]; then
      log "cleanup: instance query unknown (attempt $i)"
    fi
    sleep 5
  done
  if [ "$gone" = yes ]; then
    CLEANUP_STATUS="destroyed_and_verified"
  else
    CLEANUP_STATUS="destroy_unverified"
  fi

  # After reboot /tmp leases can be reallocated to newer instances. Never kill
  # or release their forwarding resources using this run's historical index.
  if [ -n "$OWNER_FILE" ]; then
    (
      exec 9>"$LOCK_FILE" && flock 9 || exit 1
      if [ -f "$OWNER_FILE" ] && [ "$(<"$OWNER_FILE")" = "nano-pi0-$INSTANCE_ID" ]; then
        [ -n "$SSH_SESSION" ] && tmux kill-session -t "=$SSH_SESSION" 2>/dev/null || true
        [ -n "$TB_SESSION" ] && tmux kill-session -t "=$TB_SESSION" 2>/dev/null || true
        rm -f "$OWNER_FILE"
      else
        log 'local lease missing or owned by another run; forwarding resources left untouched'
      fi
    )
  fi
  log "cleanup result: $CLEANUP_STATUS"
}

write_report() {
  local elapsed=$(( $(date +%s) - START_EPOCH ))
  {
    echo "nano-pi0 vast-train report"
    echo "generated: $(date -Is)"
    echo "instance_id: $INSTANCE_ID"
    echo "instance_label: $INSTANCE_LABEL"
    echo "outcome: $OUTCOME"
    echo "pre_evaluation_training_backup: $TRAINING_BACKUP"
    echo "failure_reason: ${FAILURE_REASON:-none}"
    echo "run_name: ${RUN_NAME:-unknown}"
    if [ "$BENCHMARK_MODE" = dataloader ]; then
      echo "s3_uri: $S3_RUNS_PREFIX/${RUN_NAME:-unknown}/dataloader/"
    elif [ "$BENCHMARK_MODE" = rollout_eval ]; then
      echo "s3_uri: $S3_RUNS_PREFIX/${RUN_NAME:-unknown}/vast-eval/"
    else
      echo "s3_uri: $S3_CKPT_PREFIX/${RUN_NAME:-unknown}/"
    fi
    echo "s3_runs_uri: $S3_RUNS_PREFIX/${RUN_NAME:-unknown}/"
    echo "elapsed_seconds: $elapsed"
    echo "offer_price_usd_per_hour: ${OFFER_DPH_TOTAL:-unknown}"
    echo "actual_dph_usd_per_hour: ${ACTUAL_DPH_TOTAL:-unknown}"
    echo "pinned_commit: ${GIT_COMMIT:-unknown}"
    echo "tensorboard_url: ${TB_URL:-unknown}"
    echo "s3_verification: $S3_VERIFY"
    echo "tensorboard_verification: $TB_VERIFY"
    echo "destroy_on_backup_failure: $DESTROY_ON_BACKUP_FAILURE"
    echo "final_cleanup_status: $CLEANUP_STATUS"
  } >"$REPORT"
}

on_exit() {
  local code=$?
  if [ "$FINISHED" = yes ]; then
    exit "$code"
  fi
  FINISHED=yes

  if [ "$OUTCOME" = success ]; then
    local remote_rn
    if wait_for_backup_final "$BACKUP_FINAL_TIMEOUT_SECONDS"; then
      log "observed backup-final-succeeded"
      # Fast training can terminate before backup discovery publishes its name.
      remote_rn=$(ssh_remote "cat $REMOTE_STATE/run-name 2>/dev/null" 2>/dev/null)
      if [ -n "$remote_rn" ]; then
        RUN_NAME="$remote_rn"
      fi
      if [ -n "$RUN_NAME" ]; then
        local attempt=0
        while [ "$attempt" -lt "$VERIFY_ATTEMPTS" ]; do
          attempt=$((attempt + 1))
          if verify_run "$RUN_NAME"; then
            SUCCESS_BACKUP_VERIFIED=yes
            break
          fi
          if [ "$attempt" -lt "$VERIFY_ATTEMPTS" ]; then
            log "verification attempt ${attempt}/${VERIFY_ATTEMPTS} failed; retrying in 15s"
            sleep 15
          fi
        done
      else
        S3_VERIFY="skipped_no_run_name"
        TB_VERIFY="skipped_no_run_name"
      fi
    else
      log "backup-final-succeeded not observed within timeout"
      S3_VERIFY="not_verified_backup_final_timeout"
      TB_VERIFY="not_verified_backup_final_timeout"
    fi
  elif [ "$OUTCOME" = failure ]; then
    # Preserve the full terminal traceback even when the final S3 sync fails.
    if ssh_remote "tail -c 2097152 $REMOTE_LOG" \
        > "$RUN_DIR/training-log-tail.txt" 2>>"$LOG"; then
      log "saved terminal training log to $RUN_DIR/training-log-tail.txt"
    else
      rm -f "$RUN_DIR/training-log-tail.txt"
      log "could not retrieve terminal training log"
    fi
    if ssh_remote "cat $REMOTE_PROJECT/.vast-train/logs/failure-resources.txt" \
        > "$RUN_DIR/failure-resources.txt" 2>>"$LOG"; then
      log "saved failure resource snapshot to $RUN_DIR/failure-resources.txt"
    else
      rm -f "$RUN_DIR/failure-resources.txt"
    fi
    if wait_for_backup_final "$BACKUP_FINAL_SHORT_SECONDS"; then
      log "observed best-effort backup-final-succeeded"
    else
      log "best-effort final sync not observed"
      if [ "$TRAINING_BACKUP" = verified ]; then
        PARTIAL_SYNC_FAILED=yes
      fi
    fi
  fi

  cleanup
  write_report
  log "finished outcome=$OUTCOME cleanup=$CLEANUP_STATUS backup_verified=$SUCCESS_BACKUP_VERIFIED s3=$S3_VERIFY tb=$TB_VERIFY report=$REPORT"
  exit "$code"
}

# Initialization failures belong to the driver, not the terminal cleanup trap.
rm -f "$READY_FILE" || exit 1
printf '%s\n' "$$" >"$PID_FILE.tmp.$$" && mv -f "$PID_FILE.tmp.$$" "$PID_FILE" || exit 1

if [ -z "$VAST_API_KEY" ]; then
  log "FATAL: VAST_API_KEY is empty; cannot own cleanup"
  OUTCOME=failure
  FAILURE_REASON="VAST_API_KEY missing"
  exit 1
fi

log "watcher start pid=$$ instance=$INSTANCE_ID label=$INSTANCE_LABEL host=$SSH_HOST port=$SSH_PORT commit=${GIT_COMMIT:-unknown}"
log "config steps=$STEPS checkpoint_every=$CHECKPOINT_EVERY tb=${TB_URL:-unknown} run_dir=$RUN_DIR"

trap on_exit EXIT
trap 'exit 130' INT TERM HUP
# Distinct from watcher.ready, which requires observed remote training.
[[ $PROCESS_START_TICKS =~ ^[0-9]+$ ]] || exit 1
printf '%s %s\n' "$$" "$INSTANCE_ID" >"$RUN_DIR/watcher.initialized.tmp.$$" &&
  mv -f "$RUN_DIR/watcher.initialized.tmp.$$" "$RUN_DIR/watcher.initialized" || exit 1

PREV_LOG=""
while true; do
  OUTPUT=$(probe)
  PROBE_RC=$?
  if [ "$PROBE_RC" -ne 0 ]; then
    log "ssh probe failed (rc=$PROBE_RC); retrying in ${POLL_SECONDS}s"
    if [ "$RUN_STARTED" != yes ]; then
      status=$(instance_status)
      if [ "$status" = absent ]; then
        OUTCOME=failure
        FAILURE_REASON="instance absent during setup"
        break
      fi
      if [ "$status" = unknown ]; then
        log "instance query unknown during setup; continuing"
      fi
    fi
    sleep "$POLL_SECONDS"
    continue
  fi

  TRAIN_SESSION_STATE=$(printf '%s\n' "$OUTPUT" | sed -n 's/^TRAIN_SESSION=//p')
  COMPLETED=$(printf '%s\n' "$OUTPUT" | sed -n 's/^COMPLETED=//p')
  FAILED=$(printf '%s\n' "$OUTPUT" | sed -n 's/^FAILED=//p')
  RUN_STATUS=$(printf '%s\n' "$OUTPUT" | sed -n 's/^RUN_STATUS=//p')
  RN=$(printf '%s\n' "$OUTPUT" | sed -n 's/^RUN_NAME=//p')
  LAST=$(printf '%s\n' "$OUTPUT" | sed -n 's/^LAST_LOG=//p')

  if [ -n "$RN" ]; then
    RUN_NAME="$RN"
  fi
  if [ -n "$LAST" ] && [ "$LAST" != "$PREV_LOG" ]; then
    log "progress: $LAST"
    PREV_LOG="$LAST"
  fi

  # The runner stays live across checkpoint verification and post-training evaluation.
  PHASE=$(printf '%s\n' "$OUTPUT" | sed -n 's/^TRAINING_BACKUP=//p')
  if [ -n "$PHASE" ] && [ "$PHASE" != "$TRAINING_BACKUP" ]; then
    TRAINING_BACKUP="$PHASE"
    log "optimizer complete; pre-evaluation training backup: $TRAINING_BACKUP"
  fi

  # A conflicting failure marker must never bypass final checkpoint verification.
  if [ "$COMPLETED" = yes ]; then
    TERMINAL_CONFIRMED=yes
    OUTCOME=success
    break
  fi
  if [ "$FAILED" = yes ]; then
    TERMINAL_CONFIRMED=yes
    OUTCOME=failure
    case "$TRAINING_BACKUP" in
      verified) FAILURE_REASON="post-training evaluation or finalization failed; training snapshots verified" ;;
      pending) FAILURE_REASON="training complete but checkpoint backup not verified" ;;
      *) FAILURE_REASON="state/failed marker present" ;;
    esac
    break
  fi

  if [ "$RUN_OBSERVED" != yes ] && [ "$RUN_STATUS" = running ]; then
    RUN_STARTED=yes
    RUN_OBSERVED=yes
    log "run-status=running observed; cleanup gate armed (requires terminal marker)"
  fi
  if [ "$RUN_OBSERVED" = yes ] && [ ! -f "$READY_FILE" ]; then
    # Publish only after the cleanup gate is armed. A failed write must not
    # exit the watcher or change its ownership; retry on the next probe.
    if {
      printf 'instance_id=%s\npid=%s\nprocess_start_ticks=%s\nobserved_at=%s\n' \
        "$INSTANCE_ID" "$$" "$PROCESS_START_TICKS" "$(date +%s)" \
        >"$READY_FILE.tmp.$$" && mv -f "$READY_FILE.tmp.$$" "$READY_FILE"
    }; then
      log "published handoff acknowledgement: $READY_FILE"
    else
      log "could not publish handoff acknowledgement; will retry"
      rm -f "$READY_FILE.tmp.$$"
    fi
  fi
  if [ "$RUN_OBSERVED" != yes ] && [ -z "$RUN_STATUS" ] && [ "$TRAIN_SESSION_STATE" = no ] &&
      [ "$COMPLETED" = no ] && [ "$FAILED" = no ] && reconcile_unstarted_launch; then
    log 'driver gone before runner request; re-probing for terminal marker'
    continue
  fi
  if [ "$RUN_STARTED" = yes ] && [ "$TRAIN_SESSION_STATE" != yes ]; then
    log "inconsistency: train session missing without terminal marker; continuing to poll"
  fi

  sleep "$POLL_SECONDS"
done

log "training loop ended outcome=$OUTCOME reason=${FAILURE_REASON:-none} run=$RUN_NAME"
if [ "$OUTCOME" = success ]; then
  exit 0
fi
exit 1
