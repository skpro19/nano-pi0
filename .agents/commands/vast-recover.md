---
description: Reconcile an interrupted provisional rental or restore a missing training watcher
argument-hint: "<iteration-directory>"
---

Require one explicit iteration directory from `$ARGUMENTS`; ask if missing. Never infer a target. Recovery removes a verified pre-launch provisional rental, or restores the watcher after launch without restarting training. Quote the path and use only:

```bash
uv run --locked python .agents/commands/vast-train/scripts/control.py recover "$ITERATION_DIR"
```

Report the confirmed outcome or blocker. Never bypass locks, start a replacement rental, use ad hoc cloud commands or print private files or credentials.
