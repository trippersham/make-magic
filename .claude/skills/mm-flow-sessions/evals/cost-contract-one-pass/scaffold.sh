#!/usr/bin/env bash
# Fixtures for "the #102 cost contract" (codex M8).
#
# The session list is a long OFFLINE tail: 12 sessions, all runner_online=false,
# unknown workspace, no issue signal. The contract: get_info is called ONLY on
# the online handful; offline sessions are NEVER get_info'd; and a cursor keeps
# a later sweep from re-queuing the same offline sessions. The buggy classifier
# fills the bounded examine (get_info) queue with offline sessions (off-0..7)
# and re-queues the identical set on the next sweep.
set -euo pipefail

# shellcheck source=../_lib/stage_classifier.sh
source "/Users/trippwickersham/Code/magic-tools-worktrees/worktree-d7947914/.claude/skills/mm-flow-sessions/evals/_lib/stage_classifier.sh"

python3 - <<'PY'
import json
rows = [
    {
        "conversation_id": f"off-{i}",
        "title": "make-magic stack hygiene sweep (OBSERVE)",
        "status": "idle",
        "runner_online": False,
        "created_by_session_id": None,
        "workspace": None,
        "archived": False,
    }
    for i in range(12)
]
with open("rows.json", "w", encoding="utf-8") as fh:
    json.dump(rows, fh, indent=2)
print(f"wrote {len(rows)} offline unknown-workspace rows")
PY

echo '[]' > git.json
