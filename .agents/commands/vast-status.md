---
description: Inspect the saved local state of one Vast training iteration
argument-hint: "<iteration-directory>"
---

Require one explicit iteration directory from `$ARGUMENTS`; ask if missing. Quote it as a single path. Never infer a target or run ad hoc cloud commands.

```bash
uv run --locked python .agents/commands/vast-train/scripts/control.py status "$ITERATION_DIR"
```

Report local evidence only. Distinguish saved state from live watcher evidence; this does not query the provider. Do not print secrets or private setup files.
