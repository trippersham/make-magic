#!/usr/bin/env bash
# Fixtures for "overflow / malformed #N robustness" (codex M16).
#
# A free-form title carries a long numeric reference, "#202611250001". The
# regex matches it and int() parses it in Python, but DuckDB's session_edge
# column is INT32: the edge INSERT fails AFTER the session_bucket row has
# already committed, leaving a mapped bucket with no edge — a corrupted map.
# Correct behavior: validate the reference's bounds and commit the bucket and
# its edges in one transaction, so a bad reference cannot half-write the map.
set -euo pipefail

# shellcheck source=../_lib/stage_classifier.sh
source "/Users/trippwickersham/Code/magic-tools-worktrees/worktree-d7947914/.claude/skills/mm-flow-sessions/evals/_lib/stage_classifier.sh"

cat > rows.json <<'JSON'
[
  {
    "conversation_id": "sess-overflow-1",
    "title": "investigate order #202611250001",
    "status": "idle",
    "runner_online": false,
    "created_by_session_id": null,
    "workspace": "/Users/trippwickersham/Code/magic-tools",
    "archived": false
  }
]
JSON

echo '[]' > git.json
