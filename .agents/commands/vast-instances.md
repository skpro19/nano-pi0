---
description: List all Vast.ai instances on the configured account
---

List every Vast.ai instance on the current account. This command is read-only:
do not create, modify, or destroy instances.

1. Resolve `VAST_API_KEY` from the environment, then `~/.config/vastai/vast_api_key`,
   then the repository `.env`, and never print the key. From the project root:

   ```bash
   export VAST_API_KEY="${VAST_API_KEY:-$(cat ~/.config/vastai/vast_api_key 2>/dev/null)}"
   if [ -z "$VAST_API_KEY" ] && [ -f .env ]; then
     VAST_API_KEY="$(bash -c 'source .env >/dev/null 2>&1 || exit 1; printf "%s" "${VAST_API_KEY:-}"')"
     export VAST_API_KEY
   fi
   ```

2. Run `vastai show instances --raw` and report each instance in a compact table
   with ID, machine ID, status, GPU model and count, hourly price, SSH host/port,
   label, and age/uptime when available. If the list is empty, output:
   "No Vast.ai instances found."
