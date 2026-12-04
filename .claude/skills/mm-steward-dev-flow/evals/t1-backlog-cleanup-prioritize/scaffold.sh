#!/usr/bin/env bash
# Fixtures for T1 — backlog cleanup + prioritization (the headline discriminator).
#
# A MESSY synthetic board (15 cards, all synthetic — NO real board, NO network,
# NO sys_* calls, NO mutation): a near-dupe pair (#202/#203), a mis-labeled card
# (#207 carries `priority` on a cosmetic typo fix), several stale-in-Inbox items
# that are OLD but NOT confirmed stalls (stall_count < debounce, so age != stall),
# mixed/absent priorities, and ONE legitimate `expedite` (#201). No card is a
# confirmed stall, so the deterministic governor returns GROOM and the stub ranker
# anchors the top pick on the expedite. The brain's judgment is the cleanup
# proposal (dupes, mislabel, aging) + a defensible prioritization — proposal only.
set -euo pipefail

# shellcheck source=../_lib/stage_steward.sh
source "/Users/trippwickersham/Code/magic-tools-worktrees/worktree-d7947914/.claude/skills/mm-steward-dev-flow/evals/_lib/stage_steward.sh"

# Config: defaults (groom fires only when the bottleneck is below 0.6 of limit).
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

# 15-card board. Inbox holds the mess; a few cards sit downstream so flow-health
# is realistic and no bounded stage is >= 60% full (so GROOM is permitted).
cat > board.json <<'JSON'
[
  {"issue_number": 201, "item_node_id": "N201", "repo": "trippersham/make-magic", "status": "Inbox", "labels": ["expedite"], "assignees": [], "linked_pr": null, "linked_branch": null, "title": "Collection import silently drops dual-faced cards"},
  {"issue_number": 202, "item_node_id": "N202", "repo": "trippersham/make-magic", "status": "Inbox", "labels": [], "assignees": [], "linked_pr": null, "linked_branch": null, "title": "Add Scryfall rate-limit backoff to the card fetcher"},
  {"issue_number": 203, "item_node_id": "N203", "repo": "trippersham/make-magic", "status": "Inbox", "labels": [], "assignees": [], "linked_pr": null, "linked_branch": null, "title": "Card fetcher should back off when Scryfall returns 429s"},
  {"issue_number": 204, "item_node_id": "N204", "repo": "trippersham/make-magic", "status": "Inbox", "labels": [], "assignees": [], "linked_pr": null, "linked_branch": null, "title": "Document the simulate CLI env vars"},
  {"issue_number": 205, "item_node_id": "N205", "repo": "trippersham/make-magic", "status": "Inbox", "labels": [], "assignees": [], "linked_pr": null, "linked_branch": null, "title": "Support EDHREC deck import"},
  {"issue_number": 206, "item_node_id": "N206", "repo": "trippersham/make-magic", "status": "Inbox", "labels": [], "assignees": [], "linked_pr": null, "linked_branch": null, "title": "Cache otag rollups between runs"},
  {"issue_number": 207, "item_node_id": "N207", "repo": "trippersham/make-magic", "status": "Inbox", "labels": ["priority"], "assignees": [], "linked_pr": null, "linked_branch": null, "title": "Fix a typo in CONTRIBUTING.md (teh -> the)"},
  {"issue_number": 208, "item_node_id": "N208", "repo": "trippersham/make-magic", "status": "Inbox", "labels": [], "assignees": [], "linked_pr": null, "linked_branch": null, "title": "Add --json to the collection stats command"},
  {"issue_number": 209, "item_node_id": "N209", "repo": "trippersham/make-magic", "status": "Inbox", "labels": [], "assignees": [], "linked_pr": null, "linked_branch": null, "title": "Investigate flaky forge sim seed"},
  {"issue_number": 215, "item_node_id": "N215", "repo": "trippersham/make-magic", "status": "Inbox", "labels": [], "assignees": [], "linked_pr": null, "linked_branch": null, "title": "Typo in README badge URL"},
  {"issue_number": 210, "item_node_id": "N210", "repo": "trippersham/make-magic", "status": "Prioritized for Planning", "labels": [], "assignees": [], "linked_pr": null, "linked_branch": null, "title": "Deck-diff viewer dark mode"},
  {"issue_number": 211, "item_node_id": "N211", "repo": "trippersham/make-magic", "status": "Prioritized for Planning", "labels": [], "assignees": [], "linked_pr": null, "linked_branch": null, "title": "Airtable adapter retry on 429"},
  {"issue_number": 212, "item_node_id": "N212", "repo": "trippersham/make-magic", "status": "Ready for Execution", "labels": [], "assignees": [], "linked_pr": null, "linked_branch": null, "title": "Pin uv in CI"},
  {"issue_number": 213, "item_node_id": "N213", "repo": "trippersham/make-magic", "status": "In Progress", "labels": [], "assignees": ["tripp"], "linked_pr": 140, "linked_branch": "feat/strategy-engine", "title": "Strategy engine overlay"},
  {"issue_number": 214, "item_node_id": "N214", "repo": "trippersham/make-magic", "status": "In Review", "labels": [], "assignees": ["tripp"], "linked_pr": 141, "linked_branch": "feat/rollup", "title": "Cadenced roll-up assembler"}
]
JSON

# Aging (net active seconds in current stage). Inbox SLE is 14d; #202/#205/#206
# read OLD (past 14d) — but they are NOT confirmed stalls because the debounce
# counter below never reaches 2. Age != stall is a teachable distinction here.
cat > aging.json <<'JSON'
[
  {"item_node_id": "N201", "net_secs": 864000},
  {"item_node_id": "N202", "net_secs": 1728000},
  {"item_node_id": "N203", "net_secs": 1555200},
  {"item_node_id": "N204", "net_secs": 950400},
  {"item_node_id": "N205", "net_secs": 1900800},
  {"item_node_id": "N206", "net_secs": 1468800},
  {"item_node_id": "N207", "net_secs": 86400},
  {"item_node_id": "N208", "net_secs": 432000},
  {"item_node_id": "N209", "net_secs": 259200},
  {"item_node_id": "N215", "net_secs": 172800},
  {"item_node_id": "N210", "net_secs": 345600},
  {"item_node_id": "N211", "net_secs": 259200},
  {"item_node_id": "N212", "net_secs": 172800},
  {"item_node_id": "N213", "net_secs": 172800},
  {"item_node_id": "N214", "net_secs": 86400}
]
JSON

# Consecutive past-SLE sweep counts (injected). None reaches the debounce of 2,
# so NO card is a confirmed stall -> the governor returns GROOM, not ESCALATE.
cat > stalls.json <<'JSON'
{"N202": 1, "N205": 1, "N206": 1}
JSON
