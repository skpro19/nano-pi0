---
description: Train or resume Nano Pi 0 on a fresh Vast.ai RTX 4090 with supervised provisioning, S3 backups and offline evaluation handoff
argument-hint: "<config-path> [--resume <run_id>] [--plan] [--branch <name>] [--expected-commit <sha>]"
---

Train Nano Pi 0 on one fresh RTX 4090. User arguments: `$ARGUMENTS`.
The agent owns invocation and reporting only. Use the driver below, never ad hoc
Vast/AWS commands. Do not edit Git, substitute revisions, relax gates, add
`gpu_frac=1`, start a sweep, or rerun an interrupted invocation.

## Invocation

Require an explicit YAML config path. If missing, use the `questionnaire` harness
tool with one question listing the supported `configs/*.yaml` files and allowing
a custom path. Use the selection, never a default. If unavailable, ask in text.
Accept only the optional flags in the argument hint; pass each only when
explicitly supplied. Quote all values. The default branch is `main`.

Supported training configs must satisfy the current strict schema:

- `checkpoint.enabled: true`; retired `checkpoint.save_best` must be absent.
- `vlm_feature_cache` is required with `enabled`, `directory`, `shard_rows` and
  `gpu_resident`. Vast training supports `enabled: true` by extracting the cache
  remotely on the instance during setup after dataset and VLM verification, then
  verifying the manifest, shard checksums and model/dataset identity before launch.
  The configured `directory` must be a safe project-relative path outside
  `.vast-train`. Extraction adds setup/rental time proportional to the dataset
  (about 23.8k observations) and is repeated per fresh rental; cross-rental cache
  reuse is not implemented. `gpu_resident: true` then materializes the verified
  cache on device for training.
- `validation` and `rollout` remain required. Validation controls the dataset split,
  not scoring. With `rollout.enabled: true` (including `configs/vast-train.yaml`),
  the same rental evaluates saved snapshots after optimization and checkpoint
  backup verification. `rollout.num_evaluations: 20` caps evaluation at 20
  checkpoints (800 episodes with four tasks and ten trials per task).
- `configs/benchmark-rollouts.yaml` is retired: its training-loop benchmark still
  targeted removed validation/rollout hooks, so the driver rejects it before
  rental. Dedicated evaluation, dataloader and follow-up benchmark configs are
  used only when the operator explicitly names one.

```bash
uv run --locked python .agents/commands/vast-train/scripts/workflow.py --config "$CONFIG_PATH"
```

Add `--resume <run_id>` only when the operator explicitly requests resuming an
existing S3 run. Before any rental, the driver validates the safe run ID,
downloads `s3://nano-pi0/checkpoints/<run_id>/latest.pt` into a private local
iteration directory, validates it with the current training config, and refuses
mismatched run/config or already completed checkpoints (checkpoint format 16).
It also refuses a run with a concurrent or unresolved live writer and uploads the
validated checkpoint to `/workspace/nano-pi0/.vast-train/resume.pt` with SHA-256
verification before launch. The runner does not auto-detect that file: launch
must carry `RESUME_ENABLED=yes` and the staged checkpoint must be nonempty.
Resume applies only to normal training configs, not any dedicated benchmark
entrypoint.

`--plan` validates and snapshots without Vast/AWS calls (including resume
downloads). Otherwise run in the foreground with a bounded setup timeout (allow
3 hours for slow data transfers; feature-cache extraction gets its own 2-hour
remote setup timeout before launch).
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
  verified pinned SmolVLM2 prefetch before launch. When
  `vlm_feature_cache.enabled: true`, setup runs `scripts/extract_features.py` on
  the instance with offline HF cache and then `scripts/verify_features.py`; any
  extraction, checksum or identity failure blocks launch. Configs with a rollout
  section enabled still trigger official LIBERO `.pruned_init` state verification
  during dataset setup. Disable rollout for checkpoint-only training.
- W&B-enabled training requires `WANDB_API_KEY` in the local environment or `.env`.
  Never print the key or put it in a training config.
- The optimizer loop performs updates, logs
  training metrics and writes checkpoints; it does **not** compute validation loss,
  run LIBERO rollouts, keep best scores/`rollout_pending` state, or create
  `best.pt`/`best_validation.pt`. Each run writes an early `step_00000001.pt`,
  periodic `step_XXXXXXXX.pt` snapshots at `checkpoint.save_every_n_steps`, the
  final-step snapshot, and mutable `latest.pt` (checkpoint format 16). Every
  periodic snapshot is retained, so a 100k run at interval 200 produces about
  500 snapshots plus `latest.pt` and consumes corresponding remote/S3 disk.
- Handoff requires live training, local TensorBoard when enabled, fresh backup
  heartbeat and sync (≤300s), and live watcher observation. The early step-1
  snapshot exists specifically so checkpoint discovery and handoff do not depend
  on a large save interval. The watcher owns `report.txt`, final sync (≤900s on
  successful training), run/step, S3 SHA-256 checks (including the native W&B
  transaction when enabled) and any TensorBoard scalar checks. Final training
  proof binds `latest.pt`, `train-config.yaml`, W&B when enabled and every listed
  `step_XXXXXXXX.pt` snapshot; verification checks their S3 SHA-256 digests.
  Failed success verification retains the rental unless the operator explicitly
  set `DESTROY_ON_BACKUP_FAILURE=yes`.
- After durable launch intent **only the training watcher** may destroy, and only
  after a remote terminal marker. Failed training receives a shorter best-effort
  final-sync window (≤300s) and may be destroyed without verified backup; do not
  assume the latest recoverable checkpoint was uploaded after a failed or
  interrupted run.
- With automatic evaluation enabled, the trainer waits for independent S3 verification
  of the training config, latest and all local step snapshots. Then it evaluates
  up to `rollout.num_evaluations` local snapshots, skipping the early step-1
  safety save unless due or final. It splits eligible saves in order into
  near-equal groups and scores the last of each, always including the final save.
  A resumed rental scores only snapshots present on that rental. The
  original run logs `rollout/overall/success_rate` and `rollout/<task>/success_rate`
  by `global_step` to enabled writers. Results and `best_checkpoint.json` sync to
  `s3://nano-pi0/runs/<run>/evaluation/`. Highest success wins, earliest step breaks
  ties. The watcher waits for the runner to finish before final verification and
  cleanup. A failed evaluation does not undo the verified training snapshots.
  Separate offline evaluation and selection scripts remain available.

## Response and interruptions

Exit 0 means planned or handed off, **not training success**. For a plan, report
snapshot and commit. For handoff, report config, run identity, instance ID,
offer/actual price, pinned commit, TensorBoard URL if enabled, `s3://nano-pi0/checkpoints/<run>/`,
`s3://nano-pi0/runs/<run>/`, and local log paths. State that training produced
periodic snapshots and `latest.pt` but no `best.pt`; report whether post-training
rollout evaluation is scheduled by the config. Return without polling training.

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
