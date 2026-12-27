---
description: Request a controlled stop of one exact Vast training iteration
argument-hint: "<iteration-directory>"
---

Require one explicit iteration directory from `$ARGUMENTS`; ask if missing. Never infer a target. Quote the path and use only:

```bash
uv run --locked python .agents/commands/vast-train/scripts/control.py stop "$ITERATION_DIR"
```

This removes a verified abandoned provisional rental or signals the verified training runner. A training interruption is a failed run; only the watcher may perform terminal cleanup. Report acknowledgement separately from confirmed removal. Never bypass a blocker, issue ad hoc cloud commands or print private files or credentials.
