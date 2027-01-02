---
name: vast-eval
description: Evaluate or profile P0/P1/P2 rollouts for existing S3 checkpoints on a fresh Vast.ai RTX 4090 without training
disable-model-invocation: true
---

Read and strictly follow `.agents/commands/vast-eval.md` in full.

## Antigravity mapping

- Expected arguments: `<config-path> --eval-run <run_id> [--checkpoint-step <step>] [--profile-rollouts] [--plan] [--branch <name>] [--expected-commit <sha>]`
- Treat any text passed after `/vast-eval` in the user's message as `$ARGUMENTS`. Never fabricate missing required arguments or fall back to a default config path or run ID.
- Use `ask_question` where `.agents/commands/vast-eval.md` refers to the `questionnaire` harness tool (its built-in "Other" option provides the custom path entry).
- Resolve driver script paths under `.agents/commands/vast-train/scripts/`.
