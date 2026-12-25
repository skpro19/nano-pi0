---
description: Quickly look up Python signatures, parameter types, defaults, call-site values, and key members
argument-hint: "<target> [in path/to/file.py[:line]] [more targets...]"
---

Give a compact Python API reference for:

$ARGUMENTS

If no targets were supplied, ask for them. Treat targets as Python names or source references, never as shell commands or executable expressions.

## Resolve and verify

- For a dotted name, import the longest importable module prefix in the project environment (`uv run python`), then traverse the remaining attributes. Support nested targets such as `torch.nn.Module.forward`.
- For a reference such as `env in scripts/rollout.py` or `layer in model.py:42`, read the file. Follow imports, aliases, assignments, factories, and registry lookups to identify the callable or class. Use the specified line to disambiguate calls.
- Inspect the exact function or method requested. For a class or instance, inspect the class's public construction signature and relevant members, not the instance's `__call__` unless requested.
- Use `inspect.signature` on the resolved callable. Verify types, behavior, and effective defaults against installed source, stubs, or version-matched documentation. Use `inspect.getsourcefile` and `inspect.getsourcelines` for source locations when available.
- Avoid running application code, starting a simulator, or constructing expensive objects just to inspect them. If importing is unsafe or introspection fails, use source or stubs and label the fallback.
- If resolution depends on runtime data, identify the verified common API or briefly distinguish plausible candidates. Don't guess a concrete type, value, or signature. Ask for clarification only if there's no useful match; still answer any resolved targets.

## Output

Start directly with the fully qualified target name and a source link (`path/to/file.py:line`) when available. For multiple targets, repeat the following layout per target.

### Signature and parameters

Show the full user-facing signature in a fenced `python` block. Preserve annotations, defaults, positional-only `/`, keyword-only `*`, `*args`, and `**kwargs`. Omit implicit receivers for bound methods and constructors.

Follow with one row per parameter in signature order:

| Parameter | Type | Default | Passed value | Description |
|---|---|---|---|---|
| `in_features` | `int` | Required | `config.hidden_size` | Size of the last input dimension. |
| `bias` | `bool` | `True` | — | Enables a learned additive bias. |

- **Omit the entire `Passed value` column when no call site is available.** Otherwise, identify the call site and map positional and keyword arguments to parameters. Show the original expression, not a guessed runtime value. For instances, use the construction site.
- Use `—` for omitted arguments, distinct from explicit `None`. Expand `*args` or `**kwargs` only when statically known; otherwise show the unpacking expression and flag uncertain bindings. If calls differ, label them by line rather than merging their values.
- Use `Required` for required parameters and `—` for variadic defaults. Note where variadic arguments are forwarded. If the installed version's effective default differs from the signature, briefly explain the distinction.
- Keep descriptions to one line. Include relevant, verified shapes, dtypes, devices, units, or coordinate frames. Use `Unknown` for unverifiable types. Escape `|` in table cells.

### Key members

For classes and instances only, list methods and attributes used at the reference site first, including private ones if used, then key public members. Skip unrelated inherited and internal members.

| Member | Type / signature | Description |
|---|---|---|
| `weight` | `Parameter` | Learned weights of shape `(out_features, in_features)`. |

### Example and gotchas

Add a short, practical Python snippet when it clarifies typical usage. Prefer a relevant call from the referenced code. Include only important, non-obvious gotchas as brief bullets. Omit empty sections, implementation walkthroughs, and unsolicited recommendations.
