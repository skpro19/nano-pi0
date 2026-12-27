---
description: Profile synchronous rollouts on a fresh, supervised Vast RTX 4090
---

Follow `.agents/commands/vast-train.md` in full, including its preflight,
provisioning, interruption, handoff and cleanup rules. Use only the dedicated
`configs/benchmark-rollouts.yaml` on the explicitly approved synchronized
branch and commit. Do not reuse an existing instance. Use the same driver:

```bash
uv run --locked python .agents/commands/vast-train/scripts/workflow.py --config configs/benchmark-rollouts.yaml --branch "$BRANCH" --expected-commit "$COMMIT"
```

Before launch, confirm this config is unmodified and differs from the production
workload only in `num_steps`. Its exact bytes select `scripts/benchmark_rollouts.py`.
The first 200-step interval warms up; the next three sample different checkpoints.
Report the expected `s3://nano-pi0/runs/<run>/tensorboard/baseline.json` path at
handoff. The watcher must verify its SHA-256 in addition to the normal checks.
Do not report results or cleanup as verified at handoff.

## Same-instance continuation

For an explicitly authorized continuation on an already held benchmark, never
run the rental driver again. Use `vast-benchmark/continue.sh` with `stage` once,
then `monitor` in a dedicated local tmux session. Both modes take the exact
watcher directory, run name, baseline and comparison commit SHAs, GPU UUID,
held watcher PID and Linux process start ticks, in that order. Keep the local
checkout and host available. Monitor `comparison/monitor.log` and check for
`comparison/ALERT` in the watcher directory. A hold is billable; failure requires
operator attention. Do not release the watcher while the suite is running.

The remote suite waits for the baseline's final backup. It uses a detached
worktree and the frozen step-800 checkpoint for E1 sequential, E2 four workers,
E3 four workers with batched inference, E4 sequential overlapping training,
E5 batched overlapping training and E6 sequential drift check. Each pairs the
same 40 trials with one fresh 200-step training interval. Wall time includes
parallel worker startup, teardown and the slower workload's tail. This is a
single-interval scheduling test, not a sustained checkpoint-queue measurement.
The monitor releases the original watcher only after verifying the complete
comparison backup. The original watcher retains responsibility for baseline
verification and destruction.
