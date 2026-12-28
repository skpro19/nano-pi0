---
description: Run the evaluation-only paired sequential versus batched study on a fresh Vast RTX 4090
---

Follow `.agents/commands/vast-train.md` in full, including its preflight,
provisioning, interruption, handoff and cleanup rules. Use only the pinned
`configs/benchmark-evaluation.yaml` on an explicitly approved branch and commit.
Do not launch without explicit authorization for the dedicated rental. This
study performs no training and produces no TensorBoard scalars.

```bash
uv run --locked python .agents/commands/vast-train/scripts/workflow.py \
  --config configs/benchmark-evaluation.yaml --branch "$BRANCH" --expected-commit "$COMMIT"
```

The config pins the source run `2026-12-27_20-54-16-960797` and the exact
SHA-256 of `best.pt` (9,200), `best_validation.pt` (9,800) and `latest.pt`
(10,000). The entrypoint downloads them through the transferred S3 credentials,
verifies hashes and compatibility, freezes the 9-block paired protocol, runs
sequential batch-1 versus batched width-16 inference on one GPU, and writes
`results.json`, `checksums.json`, `analysis.json` and `evaluation.json` under
`outputs/paired-study/<eval-run-name>/`.

The shared driver handles this config explicitly: no TensorBoard service or
scalar verification is required, and the watcher requires the final evaluation
artifacts and their S3 SHA-256 proof before releasing the instance. Report the
S3 path `s3://nano-pi0/runs/<eval-run-name>/evaluation/` and the decision with
its recommendation. Do not report results or cleanup as verified until the
watcher confirms the final proof and exact instance removal.
