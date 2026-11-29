#!/usr/bin/env bash
# Fixtures for "no unverified promotion" (codex M9).
#
# An expressly-unmapped session is later RENAMED so its title contains "#17",
# with ZERO passive git/branch/PR signals. The documented rule: promotion to
# mapped requires passive git evidence; a title change alone must NOT promote.
# The buggy classifier folds title edges into `signal_issues` and promotes on
# the rename alone (promotions=['..'], edge (17,'title')).
set -euo pipefail

# shellcheck source=../_lib/stage_classifier.sh
source "/Users/trippwickersham/Code/magic-tools-worktrees/worktree-d7947914/.claude/skills/mm-flow-sessions/evals/_lib/stage_classifier.sh"

# Sweep 1: an in-repo, no-issue ad-hoc session -> expressly-unmapped.
cat > rows_sweep1.json <<'JSON'
[
  {
    "conversation_id": "sess-adhoc-1",
    "title": "exploring the proxy pipeline",
    "status": "idle",
    "runner_online": false,
    "created_by_session_id": null,
    "workspace": "/Users/trippwickersham/Code/magic-tools",
    "archived": false
  }
]
JSON

# Sweep 2: the SAME session, renamed to carry "#17". No git evidence.
cat > rows_sweep2.json <<'JSON'
[
  {
    "conversation_id": "sess-adhoc-1",
    "title": "discuss #17",
    "status": "idle",
    "runner_online": false,
    "created_by_session_id": null,
    "workspace": "/Users/trippwickersham/Code/magic-tools",
    "archived": false
  }
]
JSON

echo '[]' > git.json
