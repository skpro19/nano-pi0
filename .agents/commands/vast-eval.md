---
description: Evaluate or profile P0/P1/P2 rollouts for existing S3 checkpoints on a fresh Vast.ai RTX 4090 without training
argument-hint: "<config-path> --eval-run <run_id> [--checkpoint-step <step>] [--profile-rollouts] [--plan] [--branch <name>] [--expected-commit <sha>]"
---

Evaluate LIBERO rollouts for checkpoints already stored in S3 on one fresh
Vast.ai RTX 4090 without running VLM feature extraction or optimizer training.
User arguments: `$ARGUMENTS`.
Follow all provisioning, safety, compute-probe, handoff, watcher, and cleanup
rules in `.agents/commands/vast-train.md`. Use the driver below, never ad hoc
Vast/AWS commands.

## Invocation

Require an explicit YAML training config path and `--eval-run <run_id>`. If
either is missing, ask the user before proceeding (use `questionnaire` for the
config path when available). Never fabricate defaults or fall back to a
different run ID. Accept only the optional flags in the argument hint; pass each
only when explicitly supplied. Quote all values. The default branch is `main`.

The selected config's `rollout` block is the explicit evaluation protocol
(`trials_per_task`, `num_envs`, `batch_size`, `max_env_steps`,
`execute_action_steps`, `num_action_steps`, `seed`). Checkpoints retain their
training config only as provenance; it must not override the evaluation config.
Pass `--checkpoint-step <step>` to evaluate only that exact
`step_XXXXXXXX.pt` snapshot instead of the configured snapshot budget.

```bash
uv run --locked python .agents/commands/vast-train/scripts/workflow.py \
  --config "$CONFIG_PATH" --eval-run "$RUN_ID"
```

Add `--checkpoint-step <step>` only when the user requests one exact snapshot.

Add `--profile-rollouts` when the user wants to benchmark P0 (baseline), P1
(`persistent_workers`, `use_shared_memory`, `reuse_vlm`), P2 (`use_soft_reset`,
`sticky_task_routing`), and P1+P2 individually and together in isolated
subprocesses (including reversed-order repeats) on that single RTX 4090.

Add `--plan` to validate git, config, and arguments without Vast/AWS calls.

## Behavior and proof contract

- Before renting, the driver verifies `s3://nano-pi0/checkpoints/<run_id>/`
  contains at least one `step_XXXXXXXX.pt` snapshot, or the exact requested
  `--checkpoint-step` snapshot when supplied.
- Remote setup skips VLM feature-cache extraction completely and disables
  TensorBoard; W&B logging is enabled for standard `/vast-eval` when
  `wandb.enabled: true` in the config (and disabled for `--profile-rollouts`).
  Setup still verifies the pinned repository commit, dataset, LIBERO
  `.pruned_init` states, and pinned `SmolVLM2` snapshot.
- The remote runner executes `scripts/vast_eval.py`, which downloads either the
  requested single snapshot or the `rollout.num_evaluations` snapshots selected
  by the same eligibility/budget API as training auto-evaluation (including
  excluding the early step-1 safety save), validates every checkpoint against
  `FORMAT_VERSION` and against the evaluation config's dataset/model/VLM identity
  before model allocation, and writes `protocol.json`, `results.json`, and
  `SHA256SUMS` under `outputs/vast-eval/<eval_run_name>/`.
- The backup service syncs results (excluding re-downloaded checkpoints) to
  `s3://nano-pi0/runs/<eval_run_name>/vast-eval/` and publishes a `rollout_eval`
  final proof. The local watcher verifies all SHA-256 digests before destroying
  the instance.

## Response

Report config, source `--eval-run` ID, whether `--checkpoint-step` and
`--profile-rollouts` were set, instance ID, offer/actual price, pinned commit,
`s3://nano-pi0/runs/<eval_run_name>/vast-eval/`, and local log paths. Never
print secrets, credentials, `instance.json`, `known_hosts`, or setup env values.
