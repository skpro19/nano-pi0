#!/usr/bin/env bash
# Attach to a held benchmark watcher. No create, destroy or replacement path.
set -euo pipefail
umask 077
mode=$1
run_dir=$(realpath "$2")
run=$3
baseline=$4
commit=$5
gpu=$6
pid=$7
ticks=$8
root=$(git rev-parse --show-toplevel)
cd "$root"
[[ $mode == stage || $mode == monitor ]]
[[ $run =~ ^[0-9_-]+$ && $baseline =~ ^[a-f0-9]{40}$ && $commit =~ ^[a-f0-9]{40}$ ]]
[[ $gpu =~ ^GPU-[a-f0-9-]+$ && $pid =~ ^[0-9]+$ && $ticks =~ ^[0-9]+$ ]]
[[ $(dirname "$run_dir") == "$root/.vast-train-local" && $(basename "$run_dir") =~ ^nano-pi0-[0-9]+$ ]]
source "$run_dir/setup.env"
[[ $run_dir == "$root/.vast-train-local/nano-pi0-$INSTANCE_ID" ]]
[[ $CONFIG_SLUG == 000-benchmark-rollouts ]]
# Check identity, process lifetime and hold both before staging and before release.
held() {
  [[ $(<"$run_dir/watcher.pid") == "$pid" && $(awk '{print $3,$22}' "/proc/$pid/stat") == "T $ticks" ]] &&
    [[ $(tr '\0' ' ' <"/proc/$pid/cmdline") == "bash $run_dir/watcher.sh $run_dir " ]]
}
held
remote() {
  timeout 120 ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=15 \
    -o "UserKnownHostsFile=$run_dir/known_hosts" -p "$SSH_PORT" "root@$SSH_HOST" "$@"
}
work=/workspace/comparison-$run
if [[ $mode == stage ]]; then
  bash .agents/commands/vast-train/scripts/git-preflight.sh --branch benchmark/rollout-baseline --expected-commit "$commit"
  remote bash -s -- "$run" "$baseline" "$commit" "$gpu" <<'REMOTE'
set -euo pipefail
run=$1; baseline=$2; commit=$3; gpu=$4
base=/workspace/nano-pi0
work=/workspace/comparison-$run
cd "$base"
[[ $(git rev-parse HEAD) == "$baseline" && $(<.vast-train/state/run-name) == "$run" ]]
[[ $(nvidia-smi --query-gpu=uuid --format=csv,noheader) == "$gpu" ]]
[[ ! -e $work ]]
git fetch --no-tags origin "$commit"
git merge-base --is-ancestor "$baseline" "$commit"
git diff --exit-code "$baseline" "$commit" -- uv.lock pyproject.toml configs/benchmark-rollouts.yaml
git worktree add --detach "$work" "$commit"
cd "$work"
ln -s "$base/.venv" .venv
ln -s "$base/datasets" datasets
mkdir -p third_party
ln -s "$base/third_party/LIBERO" third_party/LIBERO
/root/.local/bin/uv run --locked --no-sync python scripts/compare_rollouts.py --help
tmux new-session -d -s rollout-suite -c "$work" -- bash .agents/commands/vast-benchmark/suite.sh "$run" "$commit" "$gpu"
REMOTE
  exit 0
fi
out=$run_dir/comparison
mkdir -p "$out"
exec 7>"$out/lock"
flock -n 7
# Never infer terminal success from a lost SSH connection or a dead suite.
alert() {
  echo "$(date -Is) ATTENTION: comparison incomplete; rental held and billable" | tee "$out/ALERT"
  tmux display-message "Benchmark $INSTANCE_ID still billable: check $out/ALERT" || true
}
misses=0
trap alert ERR
while true; do
  if (( SECONDS > 28800 )); then alert; exit 1; fi
  held
  if ! status=$(remote "cd '$work/results' && if test -s failed; then echo failed; else cat status; fi"); then
    echo "$(date -Is) status unavailable; retrying"
    if (( ++misses >= 10 )); then alert; exit 1; fi
    sleep 30
    continue
  fi
  misses=0
  echo "$(date -Is) $status"
  if [[ $status == failed ]]; then
    alert
    echo 'Suite failed; hold remains active. Inspect remote results/suite.log.'
    exit 1
  fi
  if [[ $status == complete ]]; then
    for name in E1 E2 E3 E4 E5 E6; do
      remote "cat '$work/results/$name.json'" > "$out/$name.tmp"
      mv "$out/$name.tmp" "$out/$name.json"
    done
    remote 'cat /workspace/nano-pi0/.vast-train/state/backup-final-proof' > "$out/proof.json"
    AWS_PROFILE=toy-pickplace-backup AWS_REGION=ap-south-1 S3_BUCKET=nano-pi0 \
      uv run --locked python .agents/commands/vast-benchmark/verify.py --directory "$out" \
      --run "$run" --commit "$commit" --gpu "$gpu" --instance "$INSTANCE_ID"
    held
    kill -CONT "$pid"
    echo "$(date -Is) released original watcher after verification"
    exit 0
  fi
  sleep 30
done
