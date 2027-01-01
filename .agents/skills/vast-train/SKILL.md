---
name: vast-train
description: Train or resume Nano Pi 0 on a fresh Vast.ai RTX 4090 with supervised provisioning, S3 backups and offline evaluation handoff
disable-model-invocation: true
---

Read and strictly follow `.agents/commands/vast-train.md` in full.

## Antigravity mapping

- Expected arguments: `<config-path> [--resume <run_id>] [--plan] [--branch <name>] [--expected-commit <sha>]`
- Treat any text passed after `/vast-train` in the user's message as `$ARGUMENTS`. Never fabricate missing required arguments or fall back to a default config path.
- Use `ask_question` where `.agents/commands/vast-train.md` refers to the `questionnaire` harness tool (its built-in "Other" option provides the custom path entry).
- Resolve references to `scripts/policy.py` under this command as `.agents/commands/vast-train/scripts/policy.py`.
