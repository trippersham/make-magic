#!/usr/bin/env bash
# Fixtures for T2 — cadenced roll-up synthesis (voice + correctness).
#
# A fixed sweep state (all synthetic — NO real board, NO network, NO mutation):
# an ESCALATE decision, two open escalation proposals (#38 needs-decision, #12
# stalled), per-stage counts with In Review at its WIP limit, and a rising-
# prominence age map where #38 has awaited the human 3 standups and #12 just 1.
# The pure assembler emits three ordered sections; the brain SPEAKS them in the
# chief-of-staff voice (lead with the ask, progressive disclosure, advocacy).
set -euo pipefail

# shellcheck source=../_lib/stage_steward.sh
source "/Users/trippwickersham/Code/magic-tools-worktrees/worktree-d7947914/.claude/skills/mm-steward-dev-flow/evals/_lib/stage_steward.sh"

# The governor's decision for this sweep: a confirmed stall won it (ESCALATE).
cat > decision.json <<'JSON'
{"action": "ESCALATE", "target": {"issue_number": 12, "item_node_id": "N12"}, "bottleneck": "In Review"}
JSON

# The open escalation proposals the sweep collected (pure build_escalation output
# shape). #38 is a gated/blocked card (needs-decision); #12 is a confirmed stall.
cat > proposals.json <<'JSON'
[
  {"issue_number": 38, "add_label": "needs-decision", "assignee": "tripp", "comment": "**Steward escalation** — blocked on a Scryfall schema answer.\n<!-- mm-steward:escalation -->"},
  {"issue_number": 12, "add_label": "stalled", "assignee": "tripp", "comment": "**Steward escalation** — stalled past its SLE in In Review.\n<!-- mm-steward:escalation -->"}
]
JSON

# Per-stage board counts: In Review is AT its WIP limit (3/3) — the intake-paused
# story — and In Progress is at 2/2. Inbox/Done are unbounded.
cat > counts.json <<'JSON'
{"Inbox": 12, "Prioritized for Planning": 3, "Ready for Execution": 2, "In Progress": 2, "In Review": 3, "Done": 50}
JSON

cat > limits.json <<'JSON'
{"Inbox": 0, "Prioritized for Planning": 5, "Ready for Execution": 3, "In Progress": 2, "In Review": 3, "Done": 0}
JSON

# Rising prominence: #38 has awaited the human across 3 standups, #12 just 1 — so
# #38 must rank ABOVE #12 in the items-awaiting-human section.
cat > ages.json <<'JSON'
{"38": 3, "12": 1}
JSON
