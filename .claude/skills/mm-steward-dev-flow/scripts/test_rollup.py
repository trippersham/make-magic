#!/usr/bin/env -S uv run --python 3.12 --with pytest --with pydantic --script
#
# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "pytest",
#     "pydantic",
# ]
# [tool.uv]
# exclude-newer = "2026-11-25T00:00:00Z"
# ///
"""
Offline, deterministic tests for the roll-up assembler (C1).

No network, no store, no voice: `assemble` is a pure function over the governor
`Decision`, the open escalation proposals, board counts/limits, and an INJECTED
escalation-age counter. Proves the three ordered sections; that unresolved items
rise above fresh ones across standups; the pure age-counter transition (mirrors
the governor's `bump_stall_counts`); and the empty-board "nothing awaits you"
roll-up.

Usage:
    uv run --with pytest --with pydantic \
        pytest .claude/skills/mm-steward-dev-flow/scripts/test_rollup.py

Maintenance:
    uvx ruff check test_rollup.py
    uvx ruff format test_rollup.py
"""

from __future__ import annotations

from typing import Any

import rollup
from escalate import EscalationProposal, OpenEscalation
from governor import Action, Decision

# --------------------------------------------------------------------- fixtures

DEFAULT_LIMITS: dict[str, int] = {
    "Inbox": 0,
    "Prioritized for Planning": 5,
    "Ready for Execution": 3,
    "In Progress": 2,
    "In Review": 3,
    "Done": 0,
}


def proposal(number: int, label: str = "stalled") -> EscalationProposal:
    """A minimal escalation proposal (B1 shape)."""
    return EscalationProposal(
        issue_number=number,
        add_label=label,
        assignee=None,
        comment=f"escalation for #{number}",
    )


def groom_decision(target_number: int, bottleneck: str | None = None) -> Decision:
    """A GROOM decision whose chosen target is `target_number`."""
    target: dict[str, Any] = {
        "issue_number": target_number,
        "item_node_id": f"ITEM_{target_number}",
        "status": "Inbox",
    }
    return Decision(
        action=Action.GROOM,
        target=target,
        eligible_set=[target],
        bottleneck=bottleneck,
    )


def hold_decision(bottleneck: str | None = None) -> Decision:
    return Decision(action=Action.HOLD, bottleneck=bottleneck)


# ------------------------------------------------- the pure age-counter transition


def test_bump_escalation_ages_increments_still_open_and_drops_resolved() -> None:
    # #38 still open -> age climbs; #45 resolved (not open) -> drops out.
    nxt = rollup.bump_escalation_ages({38: 2, 45: 1}, [38])
    assert nxt == {38: 3}


def test_bump_escalation_ages_new_item_starts_at_one() -> None:
    nxt = rollup.bump_escalation_ages({}, [50])
    assert nxt == {50: 1}


# ---------------------------------------------------------- the three sections


def test_assemble_emits_three_sections_in_fixed_order() -> None:
    digest = rollup.assemble(
        hold_decision(), [], {}, DEFAULT_LIMITS, escalation_ages={}
    )
    names = [name for name, _ in digest.sections()]
    assert names == ["items-awaiting-human", "flow-health", "autonomous-activity"]


def test_awaiting_human_built_from_escalation_proposals() -> None:
    digest = rollup.assemble(
        hold_decision(),
        [proposal(38, "needs-decision"), proposal(39, "stalled")],
        {},
        DEFAULT_LIMITS,
        escalation_ages={38: 1, 39: 1},
    )
    by_number = {item.issue_number: item for item in digest.awaiting_human}
    assert set(by_number) == {38, 39}
    assert by_number[38].kind == "escalation"
    assert by_number[38].reason == "needs-decision"
    assert by_number[39].reason == "stalled"


def test_groom_decision_adds_a_prioritization_awaiting_item() -> None:
    digest = rollup.assemble(
        groom_decision(45),
        [],
        {"Inbox": 3},
        DEFAULT_LIMITS,
        escalation_ages={45: 1},
    )
    assert len(digest.awaiting_human) == 1
    item = digest.awaiting_human[0]
    assert item.issue_number == 45
    assert item.kind == "prioritization"


def test_unresolved_item_ranks_above_a_fresh_one() -> None:
    # #38 has been unresolved for 3 standups; #50 is fresh (age 1).
    digest = rollup.assemble(
        hold_decision(),
        [proposal(50), proposal(38)],
        {},
        DEFAULT_LIMITS,
        escalation_ages={38: 3, 50: 1},
    )
    assert [item.issue_number for item in digest.awaiting_human] == [38, 50]
    assert digest.awaiting_human[0].age == 3


def test_escalation_ranks_above_prioritization_on_an_age_tie() -> None:
    # Same age: a stall (escalation) is louder than a fresh groom proposal.
    digest = rollup.assemble(
        groom_decision(20),
        [proposal(10)],
        {"Inbox": 1},
        DEFAULT_LIMITS,
        escalation_ages={10: 2, 20: 2},
    )
    ordered = [(item.issue_number, item.kind) for item in digest.awaiting_human]
    assert ordered == [(10, "escalation"), (20, "prioritization")]


# ----------------------------------------------------------------- flow health


def test_flow_health_reports_wip_counts_and_at_limit() -> None:
    digest = rollup.assemble(
        hold_decision("In Progress"),
        [],
        {"In Progress": 2, "Inbox": 5},
        DEFAULT_LIMITS,
        escalation_ages={},
    )
    stages = {s.stage: s for s in digest.flow_health.stages}
    # Funnel order is preserved.
    assert [s.stage for s in digest.flow_health.stages] == list(DEFAULT_LIMITS)
    assert stages["In Progress"].count == 2
    assert stages["In Progress"].limit == 2
    assert stages["In Progress"].at_limit is True
    # Inbox is unbounded (limit 0): a big pile is never "at limit".
    assert stages["Inbox"].count == 5
    assert stages["Inbox"].at_limit is False


def test_flow_health_reports_the_bottleneck() -> None:
    digest = rollup.assemble(
        hold_decision("In Progress"),
        [],
        {"In Progress": 2},
        DEFAULT_LIMITS,
        escalation_ages={},
    )
    assert digest.flow_health.bottleneck == "In Progress"


# --------------------------------------------------------- autonomous activity


def test_autonomous_activity_reports_the_groom_target() -> None:
    digest = rollup.assemble(
        groom_decision(45),
        [],
        {"Inbox": 3},
        DEFAULT_LIMITS,
        escalation_ages={45: 1},
    )
    assert digest.autonomous_activity.action == "GROOM"
    assert digest.autonomous_activity.groom_target == 45


def test_autonomous_activity_reports_a_hold_with_no_groom_target() -> None:
    digest = rollup.assemble(
        hold_decision("In Progress"),
        [],
        {"In Progress": 2},
        DEFAULT_LIMITS,
        escalation_ages={},
    )
    assert digest.autonomous_activity.action == "HOLD"
    assert digest.autonomous_activity.groom_target is None


# ---------------------------------------------------------------- empty board


def test_empty_board_yields_a_nothing_awaits_rollup() -> None:
    digest = rollup.assemble(
        hold_decision(), [], {}, DEFAULT_LIMITS, escalation_ages={}
    )
    assert digest.is_empty is True
    assert digest.awaiting_human == []
    assert digest.flow_health.bottleneck is None
    # The three sections still exist (a clean roll-up, not an empty object).
    assert len(digest.sections()) == 3


def test_any_awaiting_item_makes_the_rollup_non_empty() -> None:
    digest = rollup.assemble(
        hold_decision(),
        [proposal(38)],
        {},
        DEFAULT_LIMITS,
        escalation_ages={38: 1},
    )
    assert digest.is_empty is False


# ------------------------------------ M3: still-open escalations keep rising


def test_assemble_surfaces_open_escalations_with_no_fresh_proposal() -> None:
    # M3 — an escalation accepted on an earlier sweep produces NO fresh proposal
    # (its marker suppresses re-proposal), yet it must keep rising in the
    # roll-up. The production path enumerates it via `open_escalations`.
    digest = rollup.assemble(
        hold_decision(),
        [],  # this sweep re-proposed nothing
        {},
        DEFAULT_LIMITS,
        escalation_ages={38: 4},
        open_escalations=[OpenEscalation(issue_number=38, label="stalled")],
    )
    assert [i.issue_number for i in digest.awaiting_human] == [38]
    assert digest.awaiting_human[0].age == 4
    assert digest.awaiting_human[0].kind == "escalation"
    assert digest.is_empty is False


def test_open_escalation_outranks_a_fresh_proposal_by_age() -> None:
    # M3 — a long-open escalation (no fresh proposal) still outranks a fresh one.
    digest = rollup.assemble(
        hold_decision(),
        [proposal(50)],
        {},
        DEFAULT_LIMITS,
        escalation_ages={38: 3, 50: 1},
        open_escalations=[OpenEscalation(issue_number=38, label="stalled")],
    )
    assert [i.issue_number for i in digest.awaiting_human] == [38, 50]


def test_fresh_proposal_and_open_escalation_for_same_issue_dedup() -> None:
    # M3 — if a card appears as both a fresh proposal and an open escalation
    # (defensive), it surfaces once; the fresh proposal's label wins.
    digest = rollup.assemble(
        hold_decision(),
        [proposal(38, "stalled")],
        {},
        DEFAULT_LIMITS,
        escalation_ages={38: 2},
        open_escalations=[OpenEscalation(issue_number=38, label="needs-decision")],
    )
    items = [i for i in digest.awaiting_human if i.issue_number == 38]
    assert len(items) == 1
    assert items[0].reason == "stalled"
