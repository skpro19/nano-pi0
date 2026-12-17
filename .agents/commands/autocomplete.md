---
description: Make Git-ignored files appear in Pi's @ autocomplete without changing Git tracking
argument-hint: "<path-or-glob> [more paths...]"
---

Make the following project-relative paths or glob patterns discoverable in Pi's normal @ file search:

$ARGUMENTS

If no paths were supplied, ask for them. Treat the arguments as paths, not shell commands. Accept an optional leading @. Confirm ambiguous paths before editing.

1. Inspect the project's `.fdignore` and use `git check-ignore -v` to identify ignored paths. Do not change Git ignore rules, the index, or the requested files.
2. Edit only the project-root `.fdignore`, creating it if needed. Use root-anchored `!` exceptions. When a parent directory is ignored, allow traversal but keep its other children excluded before allowing the requested entries. Preserve existing exceptions, avoid duplicates, and do not expose unrelated files. For example, to expose only `notes/plan.md` in an ignored `notes/` directory, use these rules in order:

   ```text
   !/notes/
   /notes/*
   !/notes/plan.md
   ```

3. Verify from the project root with `fd --hidden --exclude .git --type f` (without `--no-ignore` or an explicit search directory) that the requested files appear and unrelated ignored files remain hidden. Confirm previously ignored files still pass `git check-ignore`. Report the result and an example @ query.
