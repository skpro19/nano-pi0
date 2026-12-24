---
description: List the parameters of a Python function/class signature in a table with defaults and usage notes
argument-hint: "<module.function-or-class> [more targets...]"
---

List all important parameters of the requested Python callable(s):

$ARGUMENTS

If no targets were supplied, ask for them. Treat the arguments as fully qualified names, not shell commands. Confirm ambiguous names before proceeding.

1. Inspect the real signature in the project environment rather than guessing:

   ```bash
   uv run python -c "import importlib, inspect; mod, _, name = '$TARGET'.rpartition('.'); obj = getattr(importlib.import_module(mod), name); print(inspect.signature(obj))"
   ```

2. Report a concise Markdown table with one row per parameter, in this exact shape:

   | Parameter | Default | What it does / when to set it |
   |---|---|---|
   | `name` | `default` or `—` (required) | One-line reason to change it, plus notable behavior. |

3. Rules:
   - Show the full signature in a fenced `python` block above the table.
   - Include `*args`, `**kwargs` and keyword-only params; note when `**kwargs` are forwarded elsewhere.
   - For parameters whose default is version-dependent (e.g. `torch.load`'s `weights_only`), state the resolved default for the installed version.
   - Keep each row to one line; flag gotchas as a short bullet list after the table.
   - Add a typical-usage code block when it clarifies the common call.
