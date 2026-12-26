---
description: Train Nano Pi 0 on a fresh Vast.ai RTX 4090 with durable logging and S3 backups
argument-hint: "<config-path> [--plan] [--branch <name>] [--expected-commit <sha>]"
---

Train Nano Pi 0 on one fresh Vast.ai RTX 4090 using
`.agents/commands/vast-train/scripts/workflow.py`. This script owns provisioning,
setup, launching, backups, the detached watcher, and handoff; do not replace it
with ad hoc Vast/AWS commands. The agent owns invocation and reporting only.

## Inputs and invocation

User arguments: `$ARGUMENTS`.

Require an explicit YAML config path (for example `configs/train.yaml`). Without
one, invoke the `questionnaire` harness tool with a single question to select
the config: list the available YAML configs (for example from `configs/*.yaml`)
as options, let the user enter a custom path, and use their selection; do not
pick a default config. If the tool is unavailable (for example noninteractive
mode), ask for the path in plain text instead. Accept only optional
`--plan`, `--branch <name>`, and `--expected-commit <sha>`. This workflow starts
fresh runs only; there is no resume or sweep mode. Quote paths when constructing
commands.

```bash
uv run --locked python .agents/commands/vast-train/scripts/workflow.py \
  --config "$CONFIG_PATH"
```

Add `--plan` to validate and snapshot the config without any Vast/AWS operations.
Add `--branch` only when explicitly supplied; fresh runs default to `main`. Add
`--expected-commit` only when supplied by a caller.

The driver runs `uv lock --check`. It looks up `VAST_API_KEY` in the environment,
then `~/.config/vastai/vast_api_key`, then the repository `.env`. It requires
`HF_TOKEN_TRANSFER` (environment or repository `.env`), AWS profile
`toy-pickplace-backup`, region `ap-south-1`, existing bucket `nano-pi0`, and local
`datasets/libero_spatial/`. Never print or commit secrets.

## Fixed policy

| Setting | Requirement |
|---|---|
| Git | Clean selected branch synchronized with anonymous `https://github.com/skpro19/nano-pi0.git`; commit pinned and verified remotely |
| GPU / price | One full RTX 4090 (~24 GiB); offer at most $0.80/hour; record actual price |
| Image / disk | `pytorch/pytorch:2.6.0-cuda12.6-cudnn9-runtime`; 120 GB allocated; ≥100 GB free at `/workspace` |
| Hardware gates | ≥24 physical cores in supported families, CPU/RAM consistency, ≥64 GB RAM, GPU power ≥400 W, negotiated PCIe Gen4 x16 with measured pinned host-to-GPU throughput ≥20 GB/s, no hardware or software thermal/power slowdown |
| Offer connectivity | Download ≥500 Mbps, upload ≥200 Mbps, reliability ≥0.99, verified/rentable, no active display; S3 latency/upload gate must pass |
| Retry | At most three machines per run; GPU-start failures quarantine machine ID for 24 hours |
| Data | Upload/verify `datasets/libero_spatial` to `s3://nano-pi0/datasets/libero_spatial/`, then download and verify size/SHA-256 locally on the instance |
| Model token | Transfer `HF_TOKEN_TRANSFER` as mode-600 `HF_TOKEN` on the instance; require a full lowercase 40-character commit SHA for `vlm.revision` before renting; prefetch/verify SmolVLM2 before launch |
| Artifacts | `s3://nano-pi0/checkpoints/<run>/` and `s3://nano-pi0/runs/<run>/` (TensorBoard + config + at most the last 2 MiB of the training log + failure resources when available) |

Never weaken gates, add `gpu_frac=1`, substitute another revision, or automatically
repair Git. Unknown API/network states fail closed.

## Stages owned by the helper

1. Git preflight, config snapshot, and config validation under the local iteration
   directory `.vast-train-local/runs/<config-stem>/<iteration-id>/`.
2. Local command/AWS/S3 preflight and dataset source check.
3. Offer search/ranking, exact-label create with durable receipt, hardware and
   network gates. Before training launch intent, only the exact provisional
   rental may be destroyed and retried within the three-attempt cap.
4. Remote clone/pin, `uv sync --locked`, CUDA/imports/EGL/LIBERO checks, config and
   secrets transfer, dataset sync/verification, pinned VLM snapshot download.
5. Start the detached local watcher. Require initialization, a live process and
   the watcher lock before recording launch intent.
6. Launch TensorBoard, training (`scripts/train.py --config ...`), and periodic
   S3 backup in remote tmux sessions. After launch intent only the watcher may
   destroy the instance, and only after observing a remote terminal marker.
7. Handoff requires live training, working local TensorBoard forwarding, a backup
   heartbeat and successful sync each ≤300 seconds old, and a live watcher that
   observed training. The watcher owns instance destruction and `report.txt`.
   On success it waits up to 900 seconds for final sync, checks the run ID and
   final step, streams the S3 checkpoint and config to compare SHA-256 digests
   with the remote originals, and verifies TensorBoard scalars. Verification
   failure leaves the rental running for recovery unless the operator explicitly
   set `DESTROY_ON_BACKUP_FAILURE=yes`.

Run the foreground driver with a bounded timeout appropriate to setup. Do not
suppress stdout/stderr. Exit 0 means planned or handed off, not training success;
1 blocked, 2 invalid CLI, 130 interrupted. If interrupted, report the saved
iteration directory and diagnostics; do not start a duplicate rental.

## Response

After successful handoff, report: config path and run identity, instance ID,
offer/actual price, pinned commit, TensorBoard URL, S3 prefixes, and local log
paths. Then return without polling training. On failure, report the blocked
stage and local diagnostic/log paths. Never print secrets, credentials,
`instance.json`, `known_hosts`, setup env values, or presigned URLs. Do not commit
generated state under `.vast-train-local/`.
