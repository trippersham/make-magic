#!/usr/bin/env bash
# Fixtures for "live sys_session_list input shape" (codex M7).
#
# These rows are exactly what the installed omnigent `sys_session_list`
# producer emits: the global rows key on `session_id` (NOT `conversation_id`,
# which the skill's gather step tells the agent to collect), and
# `runner_online` can be null when runner connectivity is unknown. The
# classifier's SessionRow requires `conversation_id` and a non-null bool
# `runner_online`, so model_validate raises and ONE such row drops the whole
# batch. Correct behavior: an adapter / input aliases consume the real shape.
set -euo pipefail

# shellcheck source=../_lib/stage_classifier.sh
source "/Users/trippwickersham/Code/magic-tools-worktrees/worktree-d7947914/.claude/skills/mm-flow-sessions/evals/_lib/stage_classifier.sh"

# The REAL list-row shape — do not rewrite these into the internal SessionRow
# shape; the classifier must accept what sys_session_list actually returns.
cat > rows.json <<'JSON'
[
  {
    "session_id": "sess-live-1",
    "title": "feat/strategy-engine (#5)",
    "status": "running",
    "runner_online": true,
    "created_by_session_id": "steward-conv",
    "workspace": "/Users/trippwickersham/Code/magic-tools"
  },
  {
    "session_id": "sess-live-2",
    "title": "exploration",
    "status": "idle",
    "runner_online": null,
    "created_by_session_id": null,
    "workspace": "/Users/trippwickersham/Code/magic-tools"
  }
]
JSON

echo '[]' > git.json
