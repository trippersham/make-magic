#!/usr/bin/env -S uv run --python 3.12 --with pydantic --script
#
# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "pydantic",
# ]
# [tool.uv]
# exclude-newer = "2026-11-25T00:00:00Z"
# ///
"""
Backlog Steward — the intake valve core (design §3/§6/§8; plan #132 Phase A).

The governor (`governor.py`) ALREADY owns the groom-gate: `select()` returns a
GROOM `Decision` only when the whole funnel is healthy enough to pull intake
(downstream has pull capacity AND the bottleneck is below `groom_threshold`),
and the one non-deterministic seam (the `InboxRanker`) picks WHICH Inbox card.
This module does NOT re-derive that gate. It adds the two pieces Phase A owns:

  A1 — `is_override_eligible(...)` (PURE). The four-bar opening-eligibility
  predicate for the soft-gate override (design §3). ALL FOUR required:
    1. estimate is XS/S (from `/managing-backlog`);
    2. reversible — NOT an `mm-change` protected path / schema / release;
    3. zero open questions on the ticket;
    4. the downstream stage is under its WIP limit.
  Any bar failing => not eligible => the item stops at the soft gate and
  escalates for human input. The four signals are passed in already-resolved
  (consume-not-detect): `/managing-backlog` owns the estimate and the open-
  question count, the `mm-change` protected-path globs own `protected`, and the
  governor's `has_pull_capacity` owns `downstream_capacity`.

  A2 — `plan_intake(decision, *, override_eligible)` (PURE). Turns a governor
  GROOM `Decision` + the picked item's override-eligibility into the typed
  intake pipeline as DATA: groom -> propose prioritization -> draft plan ->
  (park at the soft gate | drive to In Review). The data model is the machine-
  checkable form of the propose-mode contract (design §8): EVERY board mutation
  is a `PROPOSE` step; the ONLY autonomy is the `WORK` steps that delegate to a
  rae-flow process skill; and the override lane's terminus is In Review — it
  never proposes a move past the In Review -> Done hard gate. The delegation
  itself (invoking `/managing-backlog` / `/planning` / `/executing` /
  `/run-empirical-test`) is prose in `references/intake.md`; this module is the
  pure selection/shape layer the orchestrator consumes.

Usage (library; import the pure functions):
    import intake
    if intake.is_override_eligible(card, estimate="S", open_questions=0,
                                   downstream_capacity=True, protected=False):
        ...
    plan = intake.plan_intake(groom_decision, override_eligible=True)

Maintenance:
    uvx ruff format intake.py
    uvx ruff check intake.py

References:
    - PEP 723: https://peps.python.org/pep-0723/
    - design.md §3 (gates + override bar), §6 (intake valve), §8 (safety)
    - governor.py (the sibling `Decision`/`Action` types this consumes)
    - .claude/skills/mm-steward-dev-flow/references/intake.md
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import Enum
from typing import Any

import governor as gov
from pydantic import BaseModel

BoardRow = dict[str, Any]

# The estimates small enough for the override lane (design §3 bar 1).
_OVERRIDE_ESTIMATES: frozenset[str] = frozenset({"XS", "S"})

# The stages the funnel's soft gates park at, and the override lane's terminus.
_READY = "Ready for Execution"
_IN_REVIEW = "In Review"
_DONE = "Done"

# Pause labels that disqualify a card from the autonomous lane (M6): a blocked /
# needs-info card is parked on a human decision, never a four-bar auto-run.
# Mirrors the governor's PAUSE_LABELS (duplicated, not imported — same reason the
# governor duplicates them: these pure modules stay import-light siblings).
_PAUSE_LABELS: frozenset[str] = frozenset({"blocked", "needs-info"})


def _label_names(raw: object) -> frozenset[str]:
    """Normalise a card's `labels` to lowercase name strings (tolerant of shapes)."""
    if raw is None:
        return frozenset()
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, (list, tuple, set, frozenset)):
        return frozenset()
    names: set[str] = set()
    for item in raw:
        name = item.get("name") if isinstance(item, Mapping) else item
        if name is not None:
            names.add(str(name).strip().lower())
    return frozenset(names)


# --------------------------------------------------------- A1: the override bar
def is_override_eligible(
    card: BoardRow,
    *,
    estimate: str | None,
    open_questions: int,
    downstream_capacity: bool,
    protected: bool,
) -> bool:
    """True iff an Inbox item clears ALL FOUR soft-gate override bars (§3).

    `card` is the board row the decision is about (held for the caller's
    traceability); the four bars are passed in already-resolved, per the
    consume-not-detect rule — this predicate does not re-derive them:

      1. `estimate` is XS/S (from `/managing-backlog`);
      2. `protected` is False — not an `mm-change` protected path, schema, or
         release (reversible / low-risk);
      3. `open_questions` is 0;
      4. `downstream_capacity` is True (the downstream stage is under WIP).

    The bar is conjunctive: any single failing condition => not eligible, so the
    item stops at the soft gate and escalates. The bar is conservative to start
    and loosens as the steward earns trust (staged autonomy, §8).

    The subject `card`'s OWN state is also a gate (adversarial M6): a `Done`,
    `blocked`, or `needs-info` card is NEVER override-eligible, whatever the four
    injected signals say. Bar 3 is strict (adversarial M5/m-2): the open-question
    count must be a real `int` (not a `bool`, not a float, not a string) equal to
    0 — there is no "unknown-defaults-to-0" shortcut into the autonomous lane.
    """
    status = card.get("status") if isinstance(card, Mapping) else None
    labels = _label_names(card.get("labels")) if isinstance(card, Mapping) else frozenset()
    if status == _DONE or _PAUSE_LABELS & labels:
        return False
    return (
        estimate in _OVERRIDE_ESTIMATES
        and protected is False
        and isinstance(open_questions, int)
        and not isinstance(open_questions, bool)
        and open_questions == 0
        and downstream_capacity is True
    )


# ---------------------------------------------- A2: the intake pipeline as data
class Lane(str, Enum):
    """Which lane an eligible GROOM pick takes out of Inbox."""

    NORMAL = "NORMAL"  # groom -> propose -> draft plan -> PARK at the soft gate
    OVERRIDE = "OVERRIDE"  # the four-bar lane: drive the work toward In Review


class StepKind(str, Enum):
    """The three kinds of pipeline step, and the one autonomy boundary.

    `WORK` is the ONLY autonomous kind — running a rae-flow process skill.
    `PROPOSE` is a board mutation shown for human accept (propose-mode); the
    reasoning step never enacts it. `PARK` stops and waits at a soft gate.
    """

    WORK = "WORK"
    PROPOSE = "PROPOSE"
    PARK = "PARK"
    # REGATE re-evaluates the four override bars AFTER the plan is drafted, with
    # the plan's REAL touched-path list in hand (adversarial M6). It enacts
    # nothing; if it fails, the lane must fall back to the normal park-and-review.
    REGATE = "REGATE"


class IntakeStep(BaseModel):
    """One step of the intake pipeline.

    `delegate` names the rae-flow skill a `WORK` step runs (always set for
    `WORK`, else None). `moves_to` is the target Status of a `PROPOSE` board
    move (always set for a board-mutating `PROPOSE`, else None).
    """

    name: str
    kind: StepKind
    delegate: str | None = None
    moves_to: str | None = None


class IntakePlan(BaseModel):
    """The ordered intake pipeline for one GROOM pick.

    `stops_at` is the furthest stage the lane may reach: the soft gate
    (`Ready for Execution`) on the normal lane, In Review on the override lane —
    never Done, which is the hard gate a human alone crosses.
    """

    lane: Lane
    issue_number: int | None
    steps: list[IntakeStep]
    stops_at: str


# The shared head of both lanes: groom the raw issue, propose its prioritization
# (soft gate Inbox -> Prioritized), then draft a plan (soft gate Prioritized ->
# Ready). Each board move is a PROPOSE; each skill run is a WORK delegation.
def _pipeline_head() -> list[IntakeStep]:
    return [
        IntakeStep(name="groom", kind=StepKind.WORK, delegate="/managing-backlog"),
        IntakeStep(
            name="propose_prioritization",
            kind=StepKind.PROPOSE,
            moves_to="Prioritized for Planning",
        ),
        IntakeStep(name="draft_plan", kind=StepKind.WORK, delegate="/planning"),
        IntakeStep(name="propose_ready", kind=StepKind.PROPOSE, moves_to=_READY),
    ]


def plan_intake(decision: gov.Decision, *, override_eligible: bool) -> IntakePlan:
    """Turn a governor GROOM `Decision` into the typed intake pipeline (A2).

    Intake acts ONLY on a GROOM (the governor's gate already decided the funnel
    is healthy enough to pull); a HOLD/ESCALATE decision is a programming error
    here and raises. An override-eligible pick takes the OVERRIDE lane (the
    steward may autonomously run the process skills to drive the work toward In
    Review); every other pick takes the NORMAL lane (park at the soft gate for
    the human's plan review). In BOTH lanes every board mutation is a PROPOSE
    step — the propose-mode contract (§8).
    """
    if decision.action != gov.Action.GROOM:
        msg = (
            f"plan_intake only acts on a GROOM decision; got {decision.action!r}. "
            "The governor's gate decides whether intake runs at all."
        )
        raise ValueError(msg)

    target = decision.target
    issue_number = target.get("issue_number") if target is not None else None

    # M5: the override lane is the ONE autonomy exemption — grant it ONLY on a
    # strict, resolved `True` (never a truthy string / int / list / function),
    # and ONLY for a concrete picked issue. A targetless / issue_number-less GROOM
    # cannot take the autonomous lane; it falls back to the normal park lane.
    take_override = override_eligible is True and issue_number is not None

    steps = _pipeline_head()
    if take_override:
        # M6: re-gate the four bars with the drafted plan's real path list BEFORE
        # any autonomous execution — override eligibility was first computed
        # before groom/plan, so the path/protected signals were not yet known.
        steps.append(IntakeStep(name="regate", kind=StepKind.REGATE))
        # The override lane's one autonomy: run the pipeline skills to drive the
        # work. /run-empirical-test supplies diagnosis where a bug needs it.
        steps.append(
            IntakeStep(name="execute", kind=StepKind.WORK, delegate="/executing")
        )
        steps.append(
            IntakeStep(
                name="diagnose",
                kind=StepKind.WORK,
                delegate="/run-empirical-test",
            )
        )
        # The board move stays a PROPOSE, and the lane terminates AT In Review —
        # it never proposes a move across the In Review -> Done hard gate.
        steps.append(
            IntakeStep(
                name="propose_in_review", kind=StepKind.PROPOSE, moves_to=_IN_REVIEW
            )
        )
        stops_at = _IN_REVIEW
        lane = Lane.OVERRIDE
    else:
        steps.append(IntakeStep(name="park", kind=StepKind.PARK))
        stops_at = _READY
        lane = Lane.NORMAL

    assert stops_at != _DONE  # the hard gate is never an intake terminus
    return IntakePlan(
        lane=lane, issue_number=issue_number, steps=steps, stops_at=stops_at
    )
