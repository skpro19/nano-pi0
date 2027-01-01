---
name: edit-statusline
description: >-
  Edit, style, and test the Antigravity CLI custom statusline script
  (`~/.gemini/antigravity-cli/statusline.sh`). Use when the user asks to modify,
  re-layout, recolor, add fields to, or debug the CLI statusline.
---

# Edit Antigravity CLI Statusline

Modify and verify the custom `statusLine` script used by the Antigravity CLI.

## Locations & Boundary

- Config: `~/.gemini/antigravity-cli/settings.json` (`statusLine.command`)
- Live script: `~/.gemini/antigravity-cli/statusline.sh`
- Staged copy (editable from this workspace): `/tmp/statusline.sh`

Direct reads/writes to `~/.gemini/antigravity-cli/` are blocked by the system
protection boundary. Do **not** try to bypass that boundary via shell commands.
Instead:

1. If `/tmp/statusline.sh` does not exist or may be out of date, instruct the
   user to run this short single-line command directly in chat with the `!`
   prefix:
   ```bash
   !cp ~/.gemini/antigravity-cli/statusline.sh /tmp/
   ```
2. Edit `/tmp/statusline.sh`.
3. Validate and test `/tmp/statusline.sh` locally (see **Verification** below).
4. Instruct the user to run this short single-line command directly in chat
   with the `!` prefix (keep it short so the `!` prompt does not wrap it onto
   two lines):
   ```bash
   !cp /tmp/statusline.sh ~/.gemini/antigravity-cli/
   ```
   No reload is needed — the CLI re-runs `statusline.sh` on each status update.
   For an immediate refresh, the user can run `/statusline off` then
   `/statusline on`.

## Current Layout & Styling Conventions

- **Line 1:** `model | effort` (bold pink, `\033[1;95m`, including the `|`) on
  the left, `*branch` (or `*branch*` when dirty, bold italic yellow
  `\033[1;3;33m`) flush to the right corner using `terminal_width` (default
  `80`, minimum padding `1`).
- **Separator:** dim horizontal line (`─`, `\033[2m`) spanning 10% of
  `terminal_width` (minimum `1` char), generated with `printf -v` + parameter
  expansion (never `tr`, which breaks multi-byte UTF-8).
- **Line 2:** `ctx <pct>% | cache hit <pct>% | <reset_label> <pct>%`
  - `ctx`: `<60` green, `60-84.9` yellow, `>=85` red
  - `cache hit`: `>=80` green, `50-79.9` yellow, `<50` red, `--` bold
  - `5h` remaining: `>40` green, `15.1-40` yellow, `<=15` red, `--` bold
  - Reset label: `>=1h` rounded to nearest hour (`3h`, `4h`, `5h`); `<1h`
    rounded to nearest minute (`45m`, `<1m`, `59m50s` → `1h`); falls back to
    `5h` when missing/null/≤0.
- No `[]` brackets around line 1 or line 2 sections.

## Relevant JSON Payload Fields (`stdin`)

- `.model.display_name`, `.model.id`, `.model.effort`, `.model.quota_bucket`
- `.context_window.used_percentage`, `.context_window.current_usage`
  (`input_tokens`, `cache_read_input_tokens`, `cache_creation_input_tokens`)
- `.quota[bucket]`: `remaining_fraction`, `reset_in_seconds`, `reset_time`,
  `disabled` (prefer `reset_in_seconds`, fallback to `try (fromdateiso8601 -
  now | floor) catch -1`)
- `.workspace.git_worktree`, `.vcs.branch`, `.workspace.current_dir`,
  `.workspace.cwd`
- `.terminal_width`

## Verification

Before asking the user to install `/tmp/statusline.sh`:

1. Check syntax: `bash -n /tmp/statusline.sh`
2. Pipe sample JSON payloads into `/tmp/statusline.sh` covering:
   - With and without a git branch
   - Multiple `terminal_width` values (e.g. `60`, `100`, and narrow `20`)
   - Quota edge cases (`reset_in_seconds` ≥ 1h rounding, < 1h, `<1m`, missing)
3. When verifying ANSI colors, pipe through `cat -v`.
