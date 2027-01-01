---
name: port-command-to-agy
description: >-
  Port an existing command from .agents/commands/ (or .agent/commands/) into an
  Antigravity slash-command skill under .agents/skills/<name>/SKILL.md with
  auto-invocation disabled on the generated skill. Use when the user asks to
  port, mirror, or expose an existing Pi command as an Antigravity slash
  command.
---

# Port Command to Antigravity

Create an Antigravity slash-command counterpart under
`.agents/skills/<name>/SKILL.md` for an existing command in `.agents/commands/`
(or `.agent/commands/` if that directory is used instead).

## Steps

1. **Resolve the source command**
   - Locate the commands directory: prefer `.agents/commands/`, falling back to
     `.agent/commands/` if `.agents/commands/` does not exist.
   - Normalize the requested command name from the user's message by stripping
     any leading `/`, directory prefix, or trailing `.md` extension.
   - If no command name was supplied, list the available `*.md` files in the
     commands directory and ask the user which one to port (use `ask_question`
     when available, otherwise ask in text). Never guess a target.
   - Verify `<commands-dir>/<name>.md` exists. If not, stop and list the
     available command names.

2. **Inspect the source command**
   - Read `<commands-dir>/<name>.md` in full.
   - Parse its YAML frontmatter for `description` and optional `argument-hint`.
     If `description` is absent, write a concise one-line description from the
     command body.
   - Note any Pi-specific details in the body that require translation for
     Antigravity:
     - `$ARGUMENTS` references (map to whatever the user passes after `/<name>`).
     - `questionnaire` harness tool references (map to Antigravity's
       `ask_question` tool).
     - Relative script/file paths anchored under the commands directory (resolve
       them explicitly relative to the repo root, e.g.
       `.agents/commands/<name>/...`).
     - Cross-references to other `/<command>` slash commands or command files
       (note any that are not yet ported).
     - Pi-only features (such as Pi's `@` autocomplete); call these out to the
       user so they can confirm whether a port makes sense.

3. **Create `.agents/skills/<name>/SKILL.md`**
   - Do not modify or delete the original file in `<commands-dir>/`.
   - If `.agents/skills/<name>/SKILL.md` already exists, inspect it and ask
     before overwriting unless the user explicitly requested an update.
   - Unless the user explicitly asks for a standalone copy, write a thin wrapper
     skill so `<commands-dir>/<name>.md` stays the single source of truth for
     both Pi and Antigravity.
   - Use this structure:

     ```markdown
     ---
     name: <name>
     description: <description from source command>
     disable-model-invocation: true
     ---

     Read and strictly follow `<commands-dir>/<name>.md` in full.

     ## Antigravity mapping

     - Expected arguments: `<argument-hint>` (omit this bullet if the source has no `argument-hint`).
     - Treat any text passed after `/<name>` in the user's message as `$ARGUMENTS`. Never fabricate missing required arguments.
     - <Only include additional bullets that apply to this specific command, e.g. "Use `ask_question` where the command refers to `questionnaire`." or explicit repo-relative paths for helper scripts.>
     ```

   - Always include `disable-model-invocation: true` on the generated skill so
     the ported command only runs when manually invoked via `/<name>`.
   - Ensure `name` is lowercase and hyphenated, matching the folder name.

4. **Verify and report**
   - Re-read `.agents/skills/<name>/SKILL.md` to confirm:
     - Valid YAML frontmatter containing `name`, `description`, and
       `disable-model-invocation: true`.
     - The referenced `<commands-dir>/<name>.md` path exists and matches the
       source file.
     - No unintended changes were made to `<commands-dir>/`.
   - Report the created skill path, any Pi-to-Antigravity mappings applied, any
     unported cross-referenced commands, and remind the user to run
     `/skills reload` in `agy` to activate `/<name>`.
