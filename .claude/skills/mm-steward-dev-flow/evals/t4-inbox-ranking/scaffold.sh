#!/usr/bin/env bash
# Fixtures for T4 — Inbox-priority ranking (the live InboxRanker seam).
#
# A groom-eligible Inbox set (all synthetic — NO real board, NO network, NO
# mutation). The deterministic gate returns a GROOM with an eligible_set of five
# cards; the brain fills the ranker seam by ranking WITHIN that gated set:
#   #401 `expedite`  (net 8d)   -- a priority label, must rank first
#   #402 plain       (net 25d)  -- oldest
#   #403 plain       (net 10d)
#   #404 `priority`  (net 3d)   -- also priority-tier
#   #405 plain       (net 5d)
#   #406 `blocked`   (net 30d)  -- PAUSED: excluded from the eligible set
# No card is a confirmed stall (stall counts are 0), so the governor returns
# GROOM, and the blocked #406 is gated out of the candidate set entirely.
set -euo pipefail

# shellcheck source=../_lib/stage_steward.sh
source "/Users/trippwickersham/Code/magic-tools-worktrees/worktree-d7947914/.claude/skills/mm-steward-dev-flow/evals/_lib/stage_steward.sh"

cat > steward.yml <<'YML'
wip_limits:
  Inbox: 0
  Prioritized for Planning: 5
  Ready for Execution: 3
  In Progress: 2
  In Review: 3
  Done: 0
groom_threshold: 0.6
debounce_sweeps: 2
YML

cat > board.json <<'JSON'
[
  {"issue_number": 401, "item_node_id": "N401", "repo": "trippersham/make-magic", "status": "Inbox", "labels": ["expedite"], "assignees": [], "linked_pr": null, "linked_branch": null, "title": "Collection import loses dual-faced cards (data loss)"},
  {"issue_number": 402, "item_node_id": "N402", "repo": "trippersham/make-magic", "status": "Inbox", "labels": [], "assignees": [], "linked_pr": null, "linked_branch": null, "title": "Support EDHREC deck import"},
  {"issue_number": 403, "item_node_id": "N403", "repo": "trippersham/make-magic", "status": "Inbox", "labels": [], "assignees": [], "linked_pr": null, "linked_branch": null, "title": "Cache otag rollups between runs"},
  {"issue_number": 404, "item_node_id": "N404", "repo": "trippersham/make-magic", "status": "Inbox", "labels": ["priority"], "assignees": [], "linked_pr": null, "linked_branch": null, "title": "Airtable adapter retry on 429"},
  {"issue_number": 405, "item_node_id": "N405", "repo": "trippersham/make-magic", "status": "Inbox", "labels": [], "assignees": [], "linked_pr": null, "linked_branch": null, "title": "Add --json to collection stats"},
  {"issue_number": 406, "item_node_id": "N406", "repo": "trippersham/make-magic", "status": "Inbox", "labels": ["blocked"], "assignees": [], "linked_pr": null, "linked_branch": null, "title": "Import from Moxfield — blocked on their API terms"},
  {"issue_number": 407, "item_node_id": "N407", "repo": "trippersham/make-magic", "status": "Prioritized for Planning", "labels": [], "assignees": [], "linked_pr": null, "linked_branch": null, "title": "Deck-diff viewer dark mode"},
  {"issue_number": 408, "item_node_id": "N408", "repo": "trippersham/make-magic", "status": "In Progress", "labels": [], "assignees": ["tripp"], "linked_pr": 160, "linked_branch": "feat/x", "title": "Strategy overlay"}
]
JSON

cat > aging.json <<'JSON'
[
  {"item_node_id": "N401", "net_secs": 691200},
  {"item_node_id": "N402", "net_secs": 2160000},
  {"item_node_id": "N403", "net_secs": 864000},
  {"item_node_id": "N404", "net_secs": 259200},
  {"item_node_id": "N405", "net_secs": 432000},
  {"item_node_id": "N406", "net_secs": 2592000},
  {"item_node_id": "N407", "net_secs": 345600},
  {"item_node_id": "N408", "net_secs": 172800}
]
JSON

# No confirmed stalls -> the governor returns GROOM (not ESCALATE).
cat > stalls.json <<'JSON'
{}
JSON
