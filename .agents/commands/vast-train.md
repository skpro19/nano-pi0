---
description: Train or resume Nano Pi 0 on a fresh Vast.ai RTX 4090 with supervised provisioning and S3 backups
argument-hint: "<config-path> [--resume <run_id>] [--plan] [--branch <name>] [--expected-commit <sha>]"
---

Train Nano Pi 0 on one fresh RTX 4090. User arguments: `$ARGUMENTS`.
The agent owns invocation and reporting only. Use the driver below, never ad hoc
Vast/AWS commands. Do not edit Git, substitute revisions, relax gates, add
`gpu_frac=1`, start a sweep, or rerun an interrupted invocation.

## Invocation

Require an explicit YAML config path. If missing, use the `questionnaire` harness
tool with one question listing the available `configs/*.yaml` files and allowing
a custom path. Use the selection, never a default. If unavailable, ask in text.
Accept only the optional flags in the argument hint; pass each only when
explicitly supplied. Quote all values. The default branch is `main`.

```bash
uv run --locked python .agents/commands/vast-train/scripts/workflow.py --config "$CONFIG_PATH"
```

Add `--resume <run_id>` only when the operator explicitly requests resuming an
existing S3 run. Before any rental, the driver validates the safe run ID,
downloads `s3://nano-pi0/checkpoints/<run_id>/latest.pt` into a private local
iteration directory, validates it with the current training config, and refuses
mismatched run/config or already completed checkpoints unless a rollout is
pending. It also refuses a run with a concurrent or unresolved live writer,
verifies any required `best.pt`/`best_validation.pt` objects exist without
changing them, and uploads the validated checkpoint to
`/workspace/nano-pi0/.vast-train/resume.pt` with SHA-256 verification before
launch. The runner auto-detects that file. Resume is not available for
evaluation or dataloader configs.

`--plan` validates and snapshots without Vast/AWS calls (including resume
downloads). Otherwise run in the foreground with a bounded setup timeout (allow
3 hours for slow data transfers).
Do not suppress stdout/stderr. Report stage and attempt progress when available.
A named heartbeat is a wait, not a failure. Never launch a second driver to check
on a slow one.

## Safety contract

- Require a clean synchronized branch on anonymous `https://github.com/skpro19/nano-pi0.git`,
  pinned commit verified remotely, `uv lock --check`, and a full lowercase
  40-character `vlm.revision`. The driver resolves Vast and HF credentials,
  verifies AWS profile `toy-pickplace-backup` in `ap-south-1`, existing bucket
  `nano-pi0`, and local `datasets/libero_spatial/`.
- One full ~24 GiB RTX 4090, offer ≤$0.80/h, 120 GB disk, pinned PyTorch image.
  Preserve all CPU/RAM, workspace, power, thermal, PCIe Gen4 x16, measured H2D,
  connectivity, reliability, verification, display and S3 gates. The policy and
  probe scripts enforce thresholds; machine history never substitutes for tests.
- After hardware checks and before S3, require the remote 8192×8192 BF16 compute
  probe on every candidate: 5s warm-up, 20s sustained load, telemetry every 500ms
  (at least 35 samples). Require median ≥120 BF16 TFLOPS, ≥2,200 MHz SM clock,
  ≥95% utilization, peak ≤85°C, and no thermal slowdown or hardware power brake.
  Save `compute-<instance>.json` and `.log` alongside the hardware report. A measured
  failure uses hardware cooldown and verified removal before replacement; missing
  or malformed evidence blocks provisioning.
- At most three machines. `scripts/policy.py` under this command defines deadlines
  and cooldowns, including 24h GPU-start quarantine. Unknown states fail closed.
  Require the detached local supervisor before renting, an exact creation receipt,
  and verified removal before replacement. The driver lock protects slow live
  operations. Keep the local host running for supervision and forwarding.
- Require pinned CUDA/EGL/LIBERO setup, private credential transfer, dataset
  size/SHA-256 verification via `s3://nano-pi0/datasets/libero_spatial/`, and
  verified pinned SmolVLM2 prefetch before launch. For enabled training
  rollouts, also verify every configured task's official LIBERO `.pruned_init`
  initial states (50 starts) on the remote checkout before launch.
- W&B-enabled training requires `WANDB_API_KEY` in the local environment or `.env`.
  Never print the key or put it in a training config.
- After durable launch intent **only the training watcher** may destroy, and only
  after a remote terminal marker. Handoff requires live training, local TensorBoard
  when enabled, fresh backup heartbeat and sync (≤300s), and live watcher observation.
  The watcher owns `report.txt`, final sync (≤900s), run/step, S3 SHA-256 checks
  (including the native W&B transaction when enabled) and any TensorBoard scalar checks.
  Failed success verification retains the rental unless the operator explicitly
  set `DESTROY_ON_BACKUP_FAILURE=yes`.

Training rollouts use the official LIBERO starts, execute 10 open-gripper settle
steps, and run no final evaluation after training. When offline validation is
disabled, no validation-loss checkpoint or metric is required.

## Response and interruptions

Exit 0 means planned or handed off, **not training success**. For a plan, report
snapshot and commit. For handoff, report config, run identity, instance ID,
offer/actual price, pinned commit, TensorBoard URL if enabled, `s3://nano-pi0/checkpoints/<run>/`,
`s3://nano-pi0/runs/<run>/`, and local log paths. Return without polling training.

On blocked (1), invalid CLI (2), interruption (130), or harness abort, report the
stage, known rental/cleanup status, and saved iteration directory
`.vast-train-local/runs/<config-stem>/<iteration-id>/`. Diagnostics include
`driver.log`, `events.jsonl`, `supervisor.log`, `summary.txt` and
`combos/0000/attempt-*/`. For a resume iteration, report the resumed run ID and
source S3 URI; the manifest and `setup.env` record the resume identity. Do not
claim removal without verification. Use `/vast-status` for local evidence;
`/vast-recover` and `/vast-stop` require explicit operator requests and the exact
iteration directory.

Never print secrets, credentials, `instance.json`, `known_hosts`, setup env
values, or presigned URLs. Never commit `.vast-train-local/`.
