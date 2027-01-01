# Project instructions

## Working scope

- Do not implement anything unless explicitly asked by the user.
- Do not update `README.md` unless explicitly asked by the user.
- Put customizations and new rules under this repo's `.agents/` folder (e.g., `.agents/rules/*.md`); do not write to `~/.gemini/config/` or edit `AGENTS.md` for new rules unless explicitly asked.
- Do not preserve backward compatibility unless explicitly requested. Update callers and tests instead of adding legacy defaults, aliases, or migrations.
- Bump `FORMAT_VERSION` when the checkpoint schema or required settings change. Reject older checkpoints in both training and inference before constructing the model.

## Subagents

- Proactively delegate work when a subagent can save time or provide an independent check. Handle small, straightforward tasks directly.
- Use `scout-deepseek` to explore unfamiliar code, `planner-deepseek` to break down complex changes, `worker-deepseek` for well-defined implementation and testing tasks, and `reviewer` for an independent review of significant changes. Use `reviewer-astra` for the corresponding role with GPT-6.3 Astra at medium reasoning.
- Run independent tasks in parallel. Give each subagent the relevant context, a clear goal, and a non-overlapping edit scope. Review and verify the combined result before reporting back.

## Readability and Python style

- Prioritize readable code over brevity. Keep modules small and cohesive; put standalone utilities in `scripts/` and tests in `tests/`.
- Pass named (keyword-only) parameters when that is not overkill; use a bare `*` in the signature to enforce it.

  ```python
  def project(*, hidden_states: torch.Tensor, d_model: int) -> torch.Tensor:
      ...
  ```

  Call it as `project(hidden_states=hidden, d_model=128)`, not `project(hidden, 128)`. Skip the `*` for trivial single-parameter helpers where it adds only noise (`def relu(x)`).
- Wrap a signature only when it does not fit on one line. When wrapped, put exactly one parameter per line and keep the closing `)` on the line of the last parameter — never on its own line, and never pack several parameters onto one line.

  ```python
  # Correct
  def sinusoidal_embed(
      *,
      values: torch.Tensor,
      d_model: int,
      base: float = 1e-3):
      ...

  # Also correct: short enough to fit on one line
  def relu(x):
      ...

  # Wrong: closing parenthesis on its own line
  def sinusoidal_embed(
      *,
      values: torch.Tensor,
      d_model: int,
  ):
      ...

  # Wrong: several parameters share a line
  def sinusoidal_embed(
      *, values: torch.Tensor, d_model: int, base: float = 1e-3):
      ...
  ```
- Do not use `@dataclass` or Ruff.
- Put command-line parsing in a dedicated `parse_args()` function instead of inline in `main()`, with an optional keyword-only `argv` parameter for testing.
- Add a short one-line comment or docstring for every important/core function and non-obvious logic block that you add or change.

## Environment and simulator

- Use `uv` with the project-local Python 3.12 `.venv`. Use `uv add` for dependencies, `uv sync --locked` for setup, and `uv run` for scripts and tests.
- Before changing simulator code, inspect the pinned LIBERO source in `third_party/LIBERO/` and the installed robosuite or MuJoCo source as relevant. Use Context7 if available, otherwise consult official upstream docs. Do not change simulator dependency pins without checking replay compatibility.
- Keep `.venv/`, `datasets/`, `third_party/LIBERO/`, and `outputs/` out of Git. Do not depend on a sibling project for local data or code.
- Preserve replay's isolated `LIBERO_CONFIG_PATH`; do not overwrite the user's `~/.libero` configuration.

## Design and verification

- Implement the policy and action expert here; reuse pretrained VLM weights, not an existing π₀ policy checkpoint or LeRobot training pipeline.
- Keep automated tests dependency-light and noninteractive. For simulator changes, verify `uv run --locked scripts/replay_libero_demo.py` succeeds. Open the viewer only when explicitly requested.

## Git

- When asked to commit, use a single-line Conventional Commit without a scope, such as `fix: restore initial state before replaying actions`. Do not add a body unless requested or rewrite published history without permission.
