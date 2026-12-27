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
