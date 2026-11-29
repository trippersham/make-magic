#!/usr/bin/env bash
# Fixtures for "never cross-repo map" (codex B2).
#
# A new session whose workspace is OUTSIDE the make-magic repo, but whose title
# contains "#42". Correct = not-ours with NO issue edge: ownership is decided
# before issue matching. The buggy classifier takes the `if issues:` branch
# first and produces a sticky `mapped` edge to #42 on a foreign repo.
set -euo pipefail

# shellcheck source=../_lib/stage_classifier.sh
source "/Users/trippwickersham/Code/magic-tools-worktrees/worktree-d7947914/.claude/skills/mm-flow-sessions/evals/_lib/stage_classifier.sh"

cat > rows.json <<'JSON'
[
  {
    "conversation_id": "sess-foreign-1",
    "title": "fix #42",
    "status": "idle",
    "runner_online": false,
    "created_by_session_id": null,
    "workspace": "/Users/trippwickersham/Code/some-other-project",
    "archived": false
  }
]
JSON

echo '[]' > git.json
