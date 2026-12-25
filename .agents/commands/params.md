---
description: List parameters and relevant members of Python callables, classes, or object references
argument-hint: "<callable-or-target> [more targets...]"
---

List the parameters and relevant API surface of the requested Python callable(s) or object(s):

$ARGUMENTS

If no targets were supplied, ask for them. Treat fully qualified names as import paths, not shell commands. Local references like `env in scripts/rollout.py` are allowed; resolve them from the referenced file.

1. Resolve every target before inspecting it:
   - Fully qualified callable: import it from the project environment.
   - Local variable, instance, or attribute: inspect the referenced file, follow its definition or construction, and resolve its runtime class/type in the project environment.
   - Class target: inspect its constructor (`__init__`) and its relevant associated members.
   - Explicit method or function target: inspect that exact callable.
   - If several plausible interpretations remain, cover them in the same response instead of asking; only ask when the target cannot be resolved at all.

2. Inspect the real signature in the project environment rather than guessing:

   ```bash
   uv run python -c "import importlib, inspect; mod, _, name = '$TARGET'.rpartition('.'); obj = getattr(importlib.import_module(mod), name); print(inspect.signature(obj))"
   ```

3. Report:
   - State the exact resolved class(es) or callable(s) at the top of the answer.
   - For every callable target, show the full signature in a fenced `python` block above a concise Markdown table with one row per parameter, in this exact shape:

     | Parameter | Default | What it does / when to set it |
     |---|---|---|
     | `name` | `default` or `—` (required) | One-line reason to change it, plus notable behavior. |

   - For a class or instance target, also include a compact associated-members table after the parameter table, in this shape:

     | Member | Type / signature | What it does / when to use it |
     |---|---|---|
     | `name` | `m(args)` or `type` | One-line purpose. |

     Prioritize members used at the reference site and the core public API; do not dump irrelevant inherited or internal members.
   - For multiple callables, show a separate signature block and tables for each.

4. Rules:
   - Include `*args`, `**kwargs` and keyword-only params; note when `**kwargs` are forwarded elsewhere.
   - For parameters whose default is version-dependent (e.g. `torch.load`'s `weights_only`), state the resolved default for the installed version.
   - Keep each row to one line; flag gotchas as a short bullet list after the tables.
   - Add a typical-usage code block when it clarifies the common call.
   - For an object reference such as `env in scripts/rollout.py`, include both the resolved class constructor and the methods/attributes used in that file in the same answer.
