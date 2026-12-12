#!/bin/bash
# PostToolUse hook (Edit|Write): lint-fix and format the one .py file Claude just changed.

file=$(jq -r '.tool_input.file_path // empty')

# Only .py files inside this project.
case "$file" in
  "$CLAUDE_PROJECT_DIR"/*.py) ;;
  *) exit 0 ;;
esac
[ -f "$file" ] || exit 0

# Use the project's own ruff, so it works whether or not .venv is activated.
ruff="$CLAUDE_PROJECT_DIR/.venv/bin/ruff"
if [ ! -x "$ruff" ]; then
  echo "auto-format skipped: ruff not found at $ruff" >&2
  exit 1 # non-blocking: shown to the user, Claude carries on
fi

# F401 (unused import) is not auto-fixed: Claude may add the code that uses it in its next edit.
# Problems ruff can't fix are left for run-unit-tests.sh to report when Claude finishes.
"$ruff" check --fix --unfixable F401 --quiet "$file" >/dev/null 2>&1
"$ruff" format --quiet "$file" >/dev/null 2>&1
exit 0
