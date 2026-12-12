#!/bin/bash
# Stop hook: if any .py file has uncommitted changes, run ruff and pytest before Claude may finish.

stop_hook_active=$(jq -r '.stop_hook_active // false')

cd "$CLAUDE_PROJECT_DIR" || exit 1

# Staged, unstaged and untracked .py files all count.
[ -n "$(git status --porcelain --untracked-files=all -- '*.py')" ] || exit 0

# Use the project's own tools, so it works whether or not .venv is activated.
ruff=".venv/bin/ruff"
python=".venv/bin/python"
if [ ! -x "$ruff" ] || ! "$python" -c "import pytest" 2>/dev/null; then
  jq -n '{systemMessage: "run-unit-tests skipped: ruff or pytest not found in .venv."}'
  exit 0
fi

failures=""

if ! output=$("$ruff" check . 2>&1); then
  failures+="ruff check . failed:"$'\n'"$(tail -c 4000 <<<"$output")"$'\n\n'
fi

if ! output=$("$python" -m pytest --disable-warnings 2>&1); then
  failures+="python -m pytest failed:"$'\n'"$(tail -c 4000 <<<"$output")"
fi

[ -n "$failures" ] || exit 0

if [ "$stop_hook_active" = "true" ]; then
  # Claude has already been sent back once: let it stop, but tell the user.
  jq -n --arg f "$failures" '{systemMessage: ("Still failing after one fix attempt:\n\n" + $f)}'
else
  jq -n --arg f "$failures" '{decision: "block", reason: ("Fix these failures before finishing:\n\n" + $f)}'
fi
exit 0
