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
Offline, deterministic tests for the governor core (A2-A5).

No network, no Forge, no metrics store: every function is pure over fixtures
(board rows, aging rows, config, injected stall counts). Proves pull-capacity
at/under limit; the debounced + blocked-paused stall predicate; bottleneck pick
and tie-break; the ordered selector decision table; the deterministic ranker
stub; and the two ranker invariants (selector calls it ONLY on GROOM and ONLY
over the eligible_set).

Usage:
    uv run --with pytest --with pydantic \
        pytest .claude/skills/mm-steward-dev-flow/scripts/test_governor.py

Maintenance:
    uvx ruff check test_governor.py
    uvx ruff format test_governor.py
"""

from __future__ import annotations

from typing import Any

import pytest

import governor as gov
from steward_config import StewardConfig

# --------------------------------------------------------------------- fixtures


def card(
    number: int,
    status: str,
    *,
    labels: list[str] | None = None,
    node: str | None = None,
) -> dict[str, Any]:
    """A minimal board row in `board_read.normalize_board` shape."""
    return {
        "issue_number": number,
        "item_node_id": node or f"ITEM_{number}",
        "status": status,
        "labels": labels or [],
        "assignees": [],
        "linked_pr": None,
        "linked_branch": None,
    }


def aging(node: str, state: str, net_secs: float) -> dict[str, Any]:
    """A minimal `aging_wip` row (net_secs is active age, already minus-blocked)."""
    return {
        "item_node_id": node,
        "card_id": node,
        "state": state,
        "state_start": "2026-11-20T00:00:00",
        "gross_secs": net_secs,
        "net_secs": net_secs,
    }


DAY = 24 * 3600


def base_config(**overrides: Any) -> StewardConfig:
    data: dict[str, Any] = {
        "wip_limits": {
            "Inbox": 0,
            "Prioritized for Planning": 5,
            "Ready for Execution": 3,
            "In Progress": 2,
            "In Review": 3,
            "Done": 0,
        },
        "sle_seconds": {
            "Inbox": 14 * DAY,
            "Prioritized for Planning": 7 * DAY,
            "Ready for Execution": 5 * DAY,
            "In Progress": 3 * DAY,
            "In Review": 2 * DAY,
            "Done": 0,
        },
        "debounce_sweeps": 2,
        "groom_threshold": 0.6,
    }
    data.update(overrides)
    return StewardConfig.model_validate(data)


# ----------------------------------------------------------------- A2: WIP math


def test_counts_by_stage_tallies_statuses() -> None:
    rows = [
        card(1, "Inbox"),
        card(2, "Inbox"),
        card(3, "In Progress"),
    ]
    counts = gov.counts_by_stage(rows)
    assert counts["Inbox"] == 2
    assert counts["In Progress"] == 1


def test_pull_capacity_under_limit_has_capacity() -> None:
    counts = {"In Progress": 1}
    limits = {"In Progress": 2}
    assert gov.has_pull_capacity("In Progress", counts, limits) is True


def test_pull_capacity_at_limit_has_no_capacity() -> None:
    counts = {"In Progress": 2}
    limits = {"In Progress": 2}
    assert gov.has_pull_capacity("In Progress", counts, limits) is False


def test_pull_capacity_zero_limit_is_unbounded() -> None:
    # 0 == no pull-limit enforced (Inbox/Done); never blocks a pull.
    counts = {"Inbox": 50}
    limits = {"Inbox": 0}
    assert gov.has_pull_capacity("Inbox", counts, limits) is True


# ------------------------------------------------- A3: debounced stall predicate


def test_past_sle_once_is_not_stalled() -> None:
    c = card(1, "In Progress", node="N1")
    rows = [aging("N1", "In Progress", 4 * DAY)]  # > 3d SLE
    assert (
        gov.is_stalled(c, rows, {"In Progress": 3 * DAY}, {"N1": 1}, debounce=2)
        is False
    )


def test_past_sle_twice_is_stalled() -> None:
    c = card(1, "In Progress", node="N1")
    rows = [aging("N1", "In Progress", 4 * DAY)]
    assert (
        gov.is_stalled(c, rows, {"In Progress": 3 * DAY}, {"N1": 2}, debounce=2) is True
    )


def test_blocked_card_never_stalls() -> None:
    c = card(1, "In Progress", labels=["blocked"], node="N1")
    rows = [aging("N1", "In Progress", 99 * DAY)]
    assert (
        gov.is_stalled(c, rows, {"In Progress": 3 * DAY}, {"N1": 9}, debounce=2)
        is False
    )


def test_needs_info_card_never_stalls() -> None:
    c = card(1, "In Progress", labels=["needs-info"], node="N1")
    rows = [aging("N1", "In Progress", 99 * DAY)]
    assert (
        gov.is_stalled(c, rows, {"In Progress": 3 * DAY}, {"N1": 9}, debounce=2)
        is False
    )


def test_under_sle_is_not_stalled_even_with_high_count() -> None:
    c = card(1, "In Progress", node="N1")
    rows = [aging("N1", "In Progress", 1 * DAY)]  # < 3d SLE
    assert (
        gov.is_stalled(c, rows, {"In Progress": 3 * DAY}, {"N1": 9}, debounce=2)
        is False
    )


def test_bump_stall_counts_increments_then_resets() -> None:
    prev = {"N1": 1, "N2": 3}
    nxt = gov.bump_stall_counts(prev, {"N1": True, "N2": False, "N3": True})
    assert nxt == {"N1": 2, "N2": 0, "N3": 1}


# -------------------------------------------------------------- A4: bottleneck


def test_bottleneck_picks_fullest_relative_to_limit() -> None:
    counts = {"Prioritized for Planning": 1, "Ready for Execution": 3, "In Progress": 1}
    limits = {"Prioritized for Planning": 5, "Ready for Execution": 3, "In Progress": 2}
    # Ready is 3/3 = 1.0, fullest.
    assert gov.bottleneck(counts, limits) == "Ready for Execution"


def test_bottleneck_skips_unbounded_stages() -> None:
    counts = {"Inbox": 100, "In Progress": 1}
    limits = {"Inbox": 0, "In Progress": 2}
    # Inbox is unbounded (limit 0) so it is never the constraint.
    assert gov.bottleneck(counts, limits) == "In Progress"


def test_bottleneck_tie_break_slowest_draining() -> None:
    counts = {"Ready for Execution": 3, "In Review": 3}
    limits = {"Ready for Execution": 3, "In Review": 3}  # both 1.0
    throughput = {"Ready for Execution": 5, "In Review": 1}  # In Review drains slower
    assert gov.bottleneck(counts, limits, throughput) == "In Review"


def test_bottleneck_none_on_empty_board() -> None:
    # m4: an idle/empty funnel is not WIP-constrained — no phantom bottleneck.
    # (Old behavior returned the earliest bounded funnel stage at ratio 0.)
    counts: dict[str, int] = {}
    limits = {"Prioritized for Planning": 5, "In Progress": 2}
    assert gov.bottleneck(counts, limits) is None


def test_bottleneck_none_when_all_bounded_stages_empty() -> None:
    # m4: only the unbounded intake holds cards -> no bounded stage is a
    # constraint -> None.
    counts = {"Inbox": 10}
    limits = {"Inbox": 0, "Prioritized for Planning": 5, "In Progress": 2}
    assert gov.bottleneck(counts, limits) is None


def test_bottleneck_present_when_one_bounded_stage_has_work() -> None:
    # A single card in a bounded stage IS a (small) constraint — still named.
    counts = {"In Progress": 1}
    limits = {"Prioritized for Planning": 5, "In Progress": 2}
    assert gov.bottleneck(counts, limits) == "In Progress"


# --------------------------------------------------- A5: deterministic ranker


def test_ranker_stub_prefers_priority_label() -> None:
    ranker = gov.DeterministicInboxRanker()
    eligible = [
        card(10, "Inbox", node="A"),
        card(11, "Inbox", labels=["expedite"], node="B"),
    ]
    ctx = {"active_age": {"A": 9 * DAY, "B": 1 * DAY}}
    assert ranker.rank_inbox(eligible, ctx)["issue_number"] == 11


def test_ranker_stub_then_age_then_number() -> None:
    ranker = gov.DeterministicInboxRanker()
    eligible = [
        card(10, "Inbox", node="A"),
        card(11, "Inbox", node="B"),
        card(12, "Inbox", node="C"),
    ]
    # No priority labels: oldest active-age wins.
    ctx = {"active_age": {"A": 2 * DAY, "B": 8 * DAY, "C": 8 * DAY}}
    # B and C tie on age -> lowest issue number (11).
    assert ranker.rank_inbox(eligible, ctx)["issue_number"] == 11


# --------------------------------------------- A4: selector decision table


def test_selector_holds_and_reports_bottleneck_when_bottom_at_limit() -> None:
    rows = [
        card(1, "Inbox"),
        card(2, "Inbox"),
        card(3, "In Progress", node="P1"),
        card(4, "In Progress", node="P2"),  # In Progress 2/2 = at limit
    ]
    aging_rows = [
        aging("P1", "In Progress", 1 * DAY),
        aging("P2", "In Progress", 1 * DAY),
    ]
    decision = gov.select(rows, aging_rows, base_config(), stall_counts={})
    assert decision.action == "HOLD"
    assert decision.bottleneck == "In Progress"


def test_selector_grooms_when_healthy_with_inbox_backlog() -> None:
    rows = [
        card(1, "Inbox", node="A"),
        card(2, "Inbox", node="B"),
        card(3, "In Progress", node="P1"),  # 1/2, healthy
    ]
    aging_rows = [aging("P1", "In Progress", 1 * DAY)]
    decision = gov.select(rows, aging_rows, base_config(), stall_counts={})
    assert decision.action == "GROOM"
    eligible_numbers = {c["issue_number"] for c in decision.eligible_set}
    assert eligible_numbers == {1, 2}


def test_selector_excludes_blocked_inbox_from_eligible_set() -> None:
    rows = [
        card(1, "Inbox", node="A"),
        card(2, "Inbox", labels=["blocked"], node="B"),
    ]
    decision = gov.select(rows, [], base_config(), stall_counts={})
    assert decision.action == "GROOM"
    eligible_numbers = {c["issue_number"] for c in decision.eligible_set}
    assert eligible_numbers == {1}  # blocked Inbox item is not groom-eligible


def test_selector_escalate_wins_over_groom() -> None:
    rows = [
        card(1, "Inbox", node="A"),  # grooming would otherwise be possible
        card(5, "In Progress", node="P1"),  # stalled
    ]
    aging_rows = [aging("P1", "In Progress", 10 * DAY)]  # way over 3d SLE
    decision = gov.select(rows, aging_rows, base_config(), stall_counts={"P1": 5})
    assert decision.action == "ESCALATE"
    assert decision.target["issue_number"] == 5


def test_partial_wip_config_merges_and_holds_when_downstream_jammed() -> None:
    # M1 regression (config merge, proven through the selector): a partial
    # wip_limits that OMITS In Progress must not leave it unbounded. With
    # merge-from-defaults, a jammed In Progress is the bottleneck and select
    # HOLDs rather than grooming intake into the jam.
    cfg = StewardConfig.model_validate({"wip_limits": {"Inbox": 0}})
    rows = [card(1, "Inbox", node="A")] + [
        card(n, "In Progress", node=f"P{n}")
        for n in range(2, 7)  # 5 in In Progress
    ]
    aging_rows = [aging(f"P{n}", "In Progress", 1 * DAY) for n in range(2, 7)]
    decision = gov.select(rows, aging_rows, cfg, stall_counts={})
    assert decision.action == "HOLD"
    assert decision.bottleneck == "In Progress"


def test_selector_escalate_picks_worst_over_sle_first() -> None:
    rows = [
        card(5, "In Progress", node="P1"),
        card(6, "In Review", node="R1"),
    ]
    aging_rows = [
        aging("P1", "In Progress", 4 * DAY),  # 1d over 3d SLE
        aging("R1", "In Review", 10 * DAY),  # 8d over 2d SLE -> worst
    ]
    decision = gov.select(
        rows, aging_rows, base_config(), stall_counts={"P1": 2, "R1": 2}
    )
    assert decision.action == "ESCALATE"
    assert decision.target["issue_number"] == 6


# ------------------------------------ A5 invariants: ranker only on GROOM


class SpyRanker:
    """Records every rank_inbox call to prove the selector's invariants."""

    def __init__(self) -> None:
        self.calls: list[list[dict[str, Any]]] = []

    def rank_inbox(
        self, eligible_set: list[dict[str, Any]], context: dict[str, Any]
    ) -> dict[str, Any]:
        self.calls.append(list(eligible_set))
        return eligible_set[0]


def test_selector_calls_ranker_only_on_groom_and_only_eligible() -> None:
    rows = [
        card(1, "Inbox", node="A"),
        card(2, "Inbox", labels=["blocked"], node="B"),  # not eligible
        card(3, "In Progress", node="P1"),  # 1/2 healthy
    ]
    aging_rows = [aging("P1", "In Progress", 1 * DAY)]
    spy = SpyRanker()
    decision = gov.select(rows, aging_rows, base_config(), stall_counts={}, ranker=spy)
    assert decision.action == "GROOM"
    assert len(spy.calls) == 1
    passed = {c["issue_number"] for c in spy.calls[0]}
    assert passed == {1}  # only the eligible, ungroomed Inbox card
    assert decision.target["issue_number"] == 1  # ranker's pick becomes the target


def test_selector_does_not_call_ranker_on_hold() -> None:
    rows = [
        card(3, "In Progress", node="P1"),
        card(4, "In Progress", node="P2"),  # at limit -> HOLD
    ]
    aging_rows = [
        aging("P1", "In Progress", 1 * DAY),
        aging("P2", "In Progress", 1 * DAY),
    ]
    spy = SpyRanker()
    decision = gov.select(rows, aging_rows, base_config(), stall_counts={}, ranker=spy)
    assert decision.action == "HOLD"
    assert spy.calls == []


def test_selector_does_not_call_ranker_on_escalate() -> None:
    rows = [card(5, "In Progress", node="P1")]
    aging_rows = [aging("P1", "In Progress", 10 * DAY)]
    spy = SpyRanker()
    decision = gov.select(
        rows, aging_rows, base_config(), stall_counts={"P1": 5}, ranker=spy
    )
    assert decision.action == "ESCALATE"
    assert spy.calls == []


# --------------------- M1: a ranker pick must come from the eligible set


class RogueRanker:
    """A buggy/rogue ranker that returns a card the selector never offered it —
    one that is NOT in the gated `eligible_set` (here, a blocked Inbox card)."""

    def __init__(self, pick: dict[str, Any]) -> None:
        self.pick = pick

    def rank_inbox(
        self, eligible_set: list[dict[str, Any]], context: dict[str, Any]
    ) -> dict[str, Any]:
        return self.pick


def test_selector_rejects_ranker_pick_outside_eligible_set() -> None:
    # M1 — the selector must not blindly trust the ranker. A pick that is not a
    # member of the deterministically-gated eligible_set (e.g. a fabricated or a
    # NON-eligible card) is a contract breach: the selector raises rather than
    # emit a GROOM targeting a card the gate never cleared.
    rows = [
        card(1, "Inbox", node="A"),
        card(2, "Inbox", labels=["blocked"], node="B"),  # NOT groom-eligible
        card(3, "In Progress", node="P1"),  # 1/2 healthy -> GROOM is reachable
    ]
    aging_rows = [aging("P1", "In Progress", 1 * DAY)]
    # The rogue returns the blocked card, which is deliberately excluded from
    # the eligible set the ranker was handed.
    rogue = RogueRanker(rows[1])
    with pytest.raises(ValueError, match="eligible"):
        gov.select(rows, aging_rows, base_config(), stall_counts={}, ranker=rogue)


def test_selector_rejects_fabricated_ranker_pick() -> None:
    # M1 — even a well-formed but fabricated card (one never on the board) is
    # rejected: eligibility is membership in the exact set that was offered.
    rows = [
        card(1, "Inbox", node="A"),
        card(3, "In Progress", node="P1"),
    ]
    aging_rows = [aging("P1", "In Progress", 1 * DAY)]
    fabricated = card(999, "Inbox", node="Z")
    rogue = RogueRanker(fabricated)
    with pytest.raises(ValueError, match="eligible"):
        gov.select(rows, aging_rows, base_config(), stall_counts={}, ranker=rogue)
