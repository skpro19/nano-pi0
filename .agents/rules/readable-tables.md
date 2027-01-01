---
trigger: always_on
description: Format Markdown tables with clean spacing between rows for terminal CLI readability.
---

# Readable Tables

- In Markdown tables, insert an empty spacer row (e.g., `|   |   |` matching the column count) between every data row so rows have clean vertical space between them when rendered in the CLI.
- Keep column headers and cells concise and single-line where possible.
- If a table would be too wide or rows would wrap heavily across multiple lines, use clean bulleted or key-value blocks separated by blank lines instead.
- Do not use raw HTML (`<br>`, `&nbsp;`) inside table cells.
