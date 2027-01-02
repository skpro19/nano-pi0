#!/usr/bin/env bash
# Idempotent launch of TensorBoard, training, and backup sessions.
set -euo pipefail
cd /workspace/nano-pi0
CONTROL=/workspace/nano-pi0/.vast-train
HELPERS=/workspace/nano-pi0/.agents/commands/vast-train/scripts
# Serialize launch with the driver's fallback marker after an ambiguous SSH exit.
exec 9>"$CONTROL/state/launch.lock"
flock -w 20 9
launch_complete=no
runner_launch_intent=no

write_marker() {
  local path="$1"
  local value="$2"
  printf '%s\n' "$value" > "${path}.tmp"
  mv "${path}.tmp" "$path"
}

mark_launch_failed() {
  local code=$?
  if [ "$launch_complete" = yes ] || [ "$runner_launch_intent" = yes ]; then
    return 0
  fi
  if [ -e "$CONTROL/state/completed" ] || [ -e "$CONTROL/state/failed" ] || [ -e "$CONTROL/state/run-status" ]; then
    return 0
  fi
  # A lost tmux reply is not proof that the runner failed to launch.
  if tmux has-session -t =train 2>/dev/null; then
    return 0
  fi
  write_marker "$CONTROL/state/failed" "failed launch ${code}" || true
}

trap mark_launch_failed EXIT

evaluation_only=no
dataloader_suite=no
if cmp -s "$CONTROL/train-config.yaml" configs/benchmark-evaluation.yaml; then
  evaluation_only=yes
fi
if [ -n "${EVAL_RUN_ID:-}" ]; then
  evaluation_only=yes
fi
if cmp -s "$CONTROL/train-config.yaml" configs/benchmark-dataloader.yaml; then
  dataloader_suite=yes
fi
if [ ! -e "$CONTROL/state/completed" ] && [ ! -e "$CONTROL/state/failed" ]; then
  if [ "$evaluation_only" != yes ] && [ "$TB_ENABLED" = yes ]; then
    if [ "$dataloader_suite" = yes ]; then
      TB_LOG_DIR=$(/root/.local/bin/uv run --locked python -c \
        "import yaml; print(yaml.safe_load(open('$CONTROL/train-config.yaml'))['tensorboard_log_dir'])")
    else
      TB_LOG_DIR=$(/root/.local/bin/uv run --locked python -c \
        "import yaml; print(yaml.safe_load(open('$CONTROL/train-config.yaml'))['tensorboard']['log_dir'])")
    fi
    if ! tmux has-session -t =tensorboard 2>/dev/null; then
      # Pass argv directly; a configured path is data, never shell source.
      tmux new-session -d -s tensorboard -- /root/.local/bin/uv run --locked python \
        -m tensorboard.main --logdir "$TB_LOG_DIR" --host 127.0.0.1 --port 6006
    fi
    ready=no
    for _ in $(seq 1 12); do
      if curl --silent --fail --max-time 3 --output /dev/null http://127.0.0.1:6006/; then ready=yes; break; fi
      tmux has-session -t =tensorboard
      sleep 5
    done
    test "$ready" = yes
  fi
  if tmux has-session -t =train 2>/dev/null; then
    touch "$CONTROL/state/runner-requested"
    runner_launch_intent=yes
  else
    test ! -e "$CONTROL/state/run-status" || { echo 'Missing train session without terminal marker; refusing restart' >&2; exit 2; }
    touch "$CONTROL/state/runner-requested"
    # Bind later stop requests to the original pane and its direct runner process.
    pane=$(tmux new-session -d -s train -P -F '#{session_name} #{session_id} #{pane_id} #{pane_pid}' \
      -e TRAIN_CONFIG="$CONTROL/train-config.yaml" -e MUJOCO_GL=egl \
      -e WANDB_ENABLED="$WANDB_ENABLED" -e RESUME_ENABLED="$RESUME_ENABLED" \
      -e EVAL_RUN_ID="${EVAL_RUN_ID:-}" \
      -e EVAL_CHECKPOINT_STEP="${EVAL_CHECKPOINT_STEP:-}" \
      -e PROFILE_ROLLOUTS="${PROFILE_ROLLOUTS:-no}" \
      -- bash "$HELPERS/runner.sh")
    write_marker "$CONTROL/state/train-pane" "$pane"
    # tmux can return success even if the runner exits before installing its traps.
    for _ in $(seq 1 5); do
      if [ -e "$CONTROL/state/run-status" ] || [ -e "$CONTROL/state/completed" ] || [ -e "$CONTROL/state/failed" ]; then
        break
      fi
      tmux has-session -t =train
      sleep 1
    done
    runner_launch_intent=yes
  fi
fi
if [ ! -e "$CONTROL/state/backup-final-succeeded" ] && ! tmux has-session -t =ckpt-bkp 2>/dev/null; then
  test ! -e "$CONTROL/state/backup-running" || { echo 'Backup exited; refusing silent restart' >&2; exit 2; }
  tmux new-session -d -s ckpt-bkp -e CONFIG_PATH="$CONTROL/train-config.yaml" \
    -e BENCHMARK_MODE="${BENCHMARK_MODE:-}" -e EVAL_RUN_ID="${EVAL_RUN_ID:-}" \
    "bash $HELPERS/ckpt-bkp-wrapper.sh"
fi
launch_complete=yes
