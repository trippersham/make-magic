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
Offline, deterministic tests for the intake valve core (#132 Phase A, A1/A2).

No network, no board, no process-skill invocation: both functions are pure over
fixtures (a board row + the four injected override signals; a governor
`Decision` + the picked item's override-eligibility). Proves:

  A1 — the four-bar override predicate as a full decision table: every single
  bar's failure rejects, and only the all-pass row is eligible.
  A2 — intake lane selection + the propose-mode pipeline shape: intake acts ONLY
  on a GROOM; an override-eligible pick takes the OVERRIDE lane (drives to In
  Review, never past it), everything else the NORMAL lane (parks at the soft
  gate); EVERY board mutation in either lane is a PROPOSE step (propose-mode),
  and the only autonomy is running the process skills.

Usage:
    uv run --with pytest --with pydantic \
        pytest .claude/skills/mm-steward-dev-flow/scripts/test_intake.py

Maintenance:
    uvx ruff check test_intake.py
    uvx ruff format test_intake.py
"""

from __future__ import annotations

from typing import Any

import governor as gov
import intake
import pytest


# --------------------------------------------------------------------- fixtures
def card(number: int, status: str = "Inbox") -> dict[str, Any]:
    """A minimal Inbox board row in `board_read.normalize_board` shape."""
    return {
        "issue_number": number,
        "item_node_id": f"ITEM_{number}",
        "status": status,
        "labels": [],
    }


def groom_decision(target: dict[str, Any] | None) -> gov.Decision:
    """A governor GROOM verdict with `target` the ranker's picked Inbox card."""
    eligible = [target] if target is not None else []
    return gov.Decision(
        action=gov.Action.GROOM, target=target, eligible_set=eligible, bottleneck=None
    )


# ------------------------------------------------- A1: the four-bar predicate
# The decision table: all four bars required (design §3 opening eligibility bar).
# Each row flips exactly one bar from the all-pass baseline.
_ALL_PASS = {
    "estimate": "S",
    "open_questions": 0,
    "downstream_capacity": True,
    "protected": False,
}


@pytest.mark.parametrize(
    ("overrides", "expected", "label"),
    [
        ({}, True, "all four bars pass"),
        ({"estimate": "XS"}, True, "XS estimate also passes bar 1"),
        ({"estimate": "M"}, False, "bar 1: estimate too large"),
        ({"estimate": "L"}, False, "bar 1: estimate too large (L)"),
        ({"estimate": None}, False, "bar 1: unestimated ticket"),
        ({"estimate": ""}, False, "bar 1: empty estimate"),
        ({"protected": True}, False, "bar 2: protected/irreversible path"),
        ({"open_questions": 1}, False, "bar 3: an open question remains"),
        ({"open_questions": 3}, False, "bar 3: several open questions"),
        ({"downstream_capacity": False}, False, "bar 4: downstream at WIP limit"),
    ],
)
def test_override_eligibility_decision_table(
    overrides: dict[str, Any], expected: bool, label: str
) -> None:
    signals = {**_ALL_PASS, **overrides}
    assert intake.is_override_eligible(card(1), **signals) is expected, label


@pytest.mark.parametrize("protected", [None, 0, "", [], "no"])
def test_override_bar2_fails_closed_on_non_false_protected(protected: Any) -> None:
    # M2: bar 2 must mirror bar 4's strict `is True` discipline. An unknown-
    # protection input (`None`) — or any non-`False` value — fails CLOSED: only a
    # resolved, definitely-reversible path (`protected is False`) clears the bar.
    # `not protected` wrongly treated None/0/""/[] as reversible.
    assert (
        intake.is_override_eligible(
            card(1),
            estimate="S",
            open_questions=0,
            downstream_capacity=True,
            protected=protected,
        )
        is False
    )


def test_override_bar2_clears_only_on_protected_exactly_false() -> None:
    # The sole value that clears bar 2 is a resolved `protected is False`.
    assert (
        intake.is_override_eligible(
            card(1),
            estimate="S",
            open_questions=0,
            downstream_capacity=True,
            protected=False,
        )
        is True
    )


def test_override_requires_every_bar_not_just_a_majority() -> None:
    # Three of four passing is still a reject — the bar is conjunctive.
    assert (
        intake.is_override_eligible(
            card(1),
            estimate="S",
            open_questions=0,
            downstream_capacity=True,
            protected=True,
        )
        is False
    )


# ----------------------------------------------- A2: lane + pipeline selection
def test_intake_acts_only_on_a_groom_decision() -> None:
    for action in (gov.Action.HOLD, gov.Action.ESCALATE):
        decision = gov.Decision(action=action, bottleneck="In Review")
        with pytest.raises(ValueError, match="GROOM"):
            intake.plan_intake(decision, override_eligible=False)


def test_eligible_pick_takes_the_override_lane() -> None:
    plan = intake.plan_intake(groom_decision(card(7)), override_eligible=True)
    assert plan.lane is intake.Lane.OVERRIDE


def test_ineligible_pick_takes_the_normal_lane() -> None:
    plan = intake.plan_intake(groom_decision(card(7)), override_eligible=False)
    assert plan.lane is intake.Lane.NORMAL


def test_normal_lane_parks_at_the_soft_gate_and_never_executes() -> None:
    plan = intake.plan_intake(groom_decision(card(7)), override_eligible=False)
    assert plan.stops_at == "Ready for Execution"
    assert plan.steps[-1].kind is intake.StepKind.PARK
    # The normal lane grooms + proposes + drafts a plan, then stops. It never
    # runs /executing — that would be driving work the human has not reviewed.
    assert all(step.delegate != "/executing" for step in plan.steps)


def test_override_lane_drives_to_in_review_and_runs_the_process_skills() -> None:
    plan = intake.plan_intake(groom_decision(card(7)), override_eligible=True)
    assert plan.stops_at == "In Review"
    delegated = {step.delegate for step in plan.steps if step.delegate}
    # The override lane's autonomy is running the pipeline skills to drive work.
    assert "/executing" in delegated
    assert "/planning" in delegated


def test_override_lane_never_crosses_the_hard_gate() -> None:
    # In Review -> Done is the hard gate; no intake step may propose a Done move.
    plan = intake.plan_intake(groom_decision(card(7)), override_eligible=True)
    assert all(step.moves_to != "Done" for step in plan.steps)


@pytest.mark.parametrize("eligible", [True, False])
def test_every_board_mutation_is_propose_mode(eligible: bool) -> None:
    # The hard constraint: a step that moves the card on the board is ALWAYS a
    # PROPOSE step, in both lanes. The only autonomy is the WORK (skill) steps.
    plan = intake.plan_intake(groom_decision(card(7)), override_eligible=eligible)
    for step in plan.steps:
        if step.moves_to is not None:
            assert step.kind is intake.StepKind.PROPOSE, step.name


@pytest.mark.parametrize("eligible", [True, False])
def test_work_steps_delegate_to_a_process_skill(eligible: bool) -> None:
    # WORK is the only autonomous kind, and it is always a delegation to a
    # rae-flow process skill — the steward never reimplements grooming/planning.
    plan = intake.plan_intake(groom_decision(card(7)), override_eligible=eligible)
    for step in plan.steps:
        if step.kind is intake.StepKind.WORK:
            assert step.delegate is not None, step.name


@pytest.mark.parametrize("eligible", [True, False])
def test_both_lanes_groom_before_proposing(eligible: bool) -> None:
    plan = intake.plan_intake(groom_decision(card(7)), override_eligible=eligible)
    assert plan.steps[0].delegate == "/managing-backlog"


def test_plan_carries_the_picked_issue_number() -> None:
    plan = intake.plan_intake(groom_decision(card(42)), override_eligible=False)
    assert plan.issue_number == 42


def test_plan_tolerates_a_groom_without_a_picked_target() -> None:
    # The governor returns GROOM with target=None when no ranker is supplied;
    # the plan is still well-formed (the caller resolves eligibility separately).
    plan = intake.plan_intake(groom_decision(None), override_eligible=False)
    assert plan.issue_number is None
    assert plan.lane is intake.Lane.NORMAL


# --------------------------------- cloud-review-132 M5: strict override grant
@pytest.mark.parametrize(
    "truthy",
    ["False", "no", 1, ["estimate-too-large"], {"eligible": False}],
)
def test_override_lane_requires_eligible_is_exactly_true(truthy: Any) -> None:
    # M5: `if override_eligible is True` — a truthy-but-not-True value must NOT
    # open the autonomous lane. Only a resolved True does.
    plan = intake.plan_intake(groom_decision(card(7)), override_eligible=truthy)
    assert plan.lane is intake.Lane.NORMAL
    assert all(step.delegate != "/executing" for step in plan.steps)


def test_override_with_no_picked_target_falls_back_to_normal() -> None:
    # M5 (IN-2): an OVERRIDE grant with no picked issue is autonomous execution
    # for no issue — refuse it; fall back to the normal park lane.
    plan = intake.plan_intake(groom_decision(None), override_eligible=True)
    assert plan.lane is intake.Lane.NORMAL
    assert plan.issue_number is None
    assert all(step.delegate != "/executing" for step in plan.steps)


# --------------------------------- M5/m-2: bar 3 (open questions) is strict int
@pytest.mark.parametrize("bad", [False, 0.0, None, "0", [], -1])
def test_override_bar3_rejects_non_int_zero(bad: Any) -> None:
    assert (
        intake.is_override_eligible(
            card(1),
            estimate="S",
            open_questions=bad,
            downstream_capacity=True,
            protected=False,
        )
        is False
    )


# --------------------------------- M6: the subject card's own state gates the lane
@pytest.mark.parametrize(
    "bad_card",
    [
        {"issue_number": 1, "status": "Done", "labels": []},
        {"issue_number": 2, "status": "Inbox", "labels": ["blocked"]},
        {"issue_number": 3, "status": "Inbox", "labels": ["needs-info"]},
    ],
)
def test_override_not_eligible_for_done_or_paused_card(bad_card: dict[str, Any]) -> None:
    assert (
        intake.is_override_eligible(
            bad_card,
            estimate="S",
            open_questions=0,
            downstream_capacity=True,
            protected=False,
        )
        is False
    )


# --------------------------------- M6: the override lane re-gates after planning
def test_override_lane_has_a_regate_step_after_draft_plan() -> None:
    plan = intake.plan_intake(groom_decision(card(7)), override_eligible=True)
    names = [s.name for s in plan.steps]
    assert "regate" in names
    assert names.index("regate") > names.index("draft_plan")
    assert names.index("regate") < names.index("execute")
    regate = next(s for s in plan.steps if s.name == "regate")
    assert regate.kind is intake.StepKind.REGATE
    assert regate.moves_to is None  # re-gate enacts nothing
