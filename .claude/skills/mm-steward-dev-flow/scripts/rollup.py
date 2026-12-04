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
Backlog Steward — the cadenced roll-up assembler (design §11; plan #131 C1).

A PURE assembler. Given the governor's `Decision` for this sweep, the open
escalation proposals, per-stage board counts + WIP limits, and an INJECTED
per-item escalation-age counter, it returns a `RollUp`: three ORDERED sections —

  1. items-awaiting-human — stalled/gated escalations + a GROOM prioritization
     proposal, ordered so an item UNRESOLVED across successive standups rises
     above a fresh one (rising prominence; design §6/§11);
  2. flow-health — per-stage WIP (count vs. limit, at-limit) + the bottleneck;
  3. autonomous-activity — what the sweep did / would do (the governor action
     and, on a GROOM, the target it would pull).

STRUCTURED DATA + ORDERING ONLY — NO prose, NO voice. The chief-of-staff voice
(design §10) is the running steward agent's (the bundle persona), applied when it
speaks this structure to the human. This module never writes persona. Keeping the
structure here and the voice in the prompt is the design's load-bearing seam.

The rising-prominence counter is a tiny per-item int ("how many standups has this
awaited the human"). Its PURE transition — `bump_escalation_ages` — lives here;
the FILE persistence of it in the steward store
(`~/.local/share/backlog-steward/`) is a thin wrapper kept OUT of this module, so
`assemble` is unit-tested with injected ages. This mirrors exactly how the
governor split `is_stalled` (pure, injected counts) from `bump_stall_counts`
(pure transition) and left the store write a later wrapper.

Architecture rule (load-bearing, same as the governor): local sibling imports of
`governor`/`escalate` are fine; this module does NOT import the measure/session
skills (`board_read`, `flow_store`, `session_map`). GATHERING the inputs (running
those CLIs / `gh` / the DuckDB views) is the orchestrator's job (SKILL.md); the
assembler is a pure consumer.

Usage (library; import the pure assembler + the counter transition):
    import rollup
    ages = rollup.bump_escalation_ages(prev_ages, open_issue_numbers)
    digest = rollup.assemble(decision, proposals, counts, limits, ages)

Maintenance:
    uvx ruff format rollup.py
    uvx ruff check rollup.py

References:
    - PEP 723: https://peps.python.org/pep-0723/
    - design.md §6 (escalate-once / rising pressure), §10 (voice), §11 (roll-up)
    - .claude/skills/mm-steward-dev-flow/references/rollup.md
    - governor.py (`Decision`/`Action`), escalate.py (`EscalationProposal`)
"""

from __future__ import annotations

from collections.abc import Collection
from typing import Literal

from pydantic import BaseModel, ConfigDict

from escalate import EscalationProposal, OpenEscalation
from governor import FUNNEL, Action, Decision

# The three section names, in the fixed order the human reads them (design §11:
# what waits on you -> flow health -> what the steward did). Exposed as a tested
# contract via `RollUp.sections()`.
SECTION_AWAITING = "items-awaiting-human"
SECTION_FLOW = "flow-health"
SECTION_AUTONOMOUS = "autonomous-activity"

AwaitingKind = Literal["escalation", "prioritization"]

# Tie-break rank among awaiting items of equal age: a confirmed stall/gate
# (escalation) is louder than a fresh groom prioritization proposal.
_KIND_RANK: dict[AwaitingKind, int] = {"escalation": 0, "prioritization": 1}


def _is_unbounded(limit: int | None) -> bool:
    """A limit of 0 (or missing) means no WIP cap (Inbox/Done) — never at-limit."""
    return limit is None or limit <= 0


# ------------------------------------------ the pure escalation-age transition
def bump_escalation_ages(
    prev_ages: dict[int, int], open_issue_numbers: Collection[int]
) -> dict[int, int]:
    """Pure per-sweep transition for the rising-prominence counter.

    Each still-open awaiting item's age climbs by one (a first appearance starts
    at 1); an item the human has resolved (absent from `open_issue_numbers`)
    drops out entirely. An item open across N standups therefore carries age N
    and outranks a fresh one in `assemble`. Mirrors the governor's
    `bump_stall_counts`; the store read/write around it is a thin wrapper kept
    out of this pure function.
    """
    return {number: prev_ages.get(number, 0) + 1 for number in open_issue_numbers}


# ----------------------------------------------------------------- the sections
class AwaitingItem(BaseModel):
    """One thing waiting on the human (section 1).

    `kind` is `escalation` (a stalled/gated card surfaced by the escalate valve)
    or `prioritization` (a GROOM proposal the human reviews at the soft gate).
    `reason` is a machine tag, not prose: the escalation's label
    (`stalled`/`needs-decision`) or `prioritize`. `age` is the rising-prominence
    counter — how many standups this has awaited the human.
    """

    model_config = ConfigDict(frozen=True)

    issue_number: int
    kind: AwaitingKind
    reason: str
    age: int


class StageWip(BaseModel):
    """One funnel stage's work-in-progress (section 2)."""

    model_config = ConfigDict(frozen=True)

    stage: str
    count: int
    limit: int
    at_limit: bool


class FlowHealth(BaseModel):
    """Where the funnel stands: per-stage WIP in funnel order + the bottleneck."""

    model_config = ConfigDict(frozen=True)

    stages: list[StageWip]
    bottleneck: str | None


class AutonomousActivity(BaseModel):
    """What the sweep did / would do this cycle (section 3).

    `action` is the governor's `Action` (ESCALATE/GROOM/HOLD). `groom_target` is
    the issue the GROOM would pull, when the ranker chose one. Bottom-of-funnel
    hygiene (closures/archives/auto-unmapped sessions) is #132 and is not
    assembled here yet.
    """

    model_config = ConfigDict(frozen=True)

    action: str
    groom_target: int | None = None


class RollUp(BaseModel):
    """The assembled digest: three ordered sections + an emptiness flag.

    `is_empty` is the "nothing awaits you" shortcut (the awaiting list is empty);
    the three sections always exist so an idle roll-up is clean, not absent.
    """

    model_config = ConfigDict(frozen=True)

    awaiting_human: list[AwaitingItem]
    flow_health: FlowHealth
    autonomous_activity: AutonomousActivity
    is_empty: bool

    def sections(self) -> list[tuple[str, object]]:
        """The three sections in their fixed presentation order (design §11)."""
        return [
            (SECTION_AWAITING, self.awaiting_human),
            (SECTION_FLOW, self.flow_health),
            (SECTION_AUTONOMOUS, self.autonomous_activity),
        ]


# ------------------------------------------------------------- the pure assembler
def _awaiting_items(
    decision: Decision,
    proposals: list[EscalationProposal],
    open_escalations: Collection[OpenEscalation],
    escalation_ages: dict[int, int],
) -> list[AwaitingItem]:
    """Build + order section 1.

    Escalation entries and (on a GROOM) the chosen prioritization target become
    awaiting items, each stamped with its rising-prominence age. Escalation
    entries come from TWO sources, deduped by issue number (a fresh proposal
    wins): this sweep's FRESH `proposals`, and the STILL-OPEN escalations the
    production path enumerates from the board (`open_escalations`) — the latter
    is how an already-accepted escalation keeps rising in later roll-ups even
    though it yields no fresh proposal (M3). Ordered by age DESC (unresolved
    rises above fresh), then escalation-before-prioritization, then issue
    number — fully deterministic.
    """
    escalations: dict[int, str] = {}
    for p in proposals:
        escalations[p.issue_number] = p.add_label
    for oe in open_escalations:
        escalations.setdefault(oe.issue_number, oe.label)
    items: list[AwaitingItem] = [
        AwaitingItem(
            issue_number=number,
            kind="escalation",
            reason=label,
            age=escalation_ages.get(number, 0),
        )
        for number, label in escalations.items()
    ]
    if decision.action == Action.GROOM.value and decision.target is not None:
        number = decision.target["issue_number"]
        items.append(
            AwaitingItem(
                issue_number=number,
                kind="prioritization",
                reason="prioritize",
                age=escalation_ages.get(number, 0),
            )
        )

    def sort_key(item: AwaitingItem) -> tuple[int, int, int]:
        # Oldest first (negate age), then stalls before fresh groom proposals,
        # then lowest issue number.
        return (-item.age, _KIND_RANK[item.kind], item.issue_number)

    return sorted(items, key=sort_key)


def _flow_health(
    counts: dict[str, int], limits: dict[str, int], bottleneck: str | None
) -> FlowHealth:
    """Build section 2: per-stage WIP in funnel order + the bottleneck."""
    stages = [
        StageWip(
            stage=stage,
            count=counts.get(stage, 0),
            limit=limits.get(stage, 0),
            at_limit=(
                not _is_unbounded(limits.get(stage))
                and counts.get(stage, 0) >= limits[stage]
            ),
        )
        for stage in FUNNEL
        if stage in limits
    ]
    return FlowHealth(stages=stages, bottleneck=bottleneck)


def assemble(
    decision: Decision,
    proposals: list[EscalationProposal],
    counts: dict[str, int],
    limits: dict[str, int],
    escalation_ages: dict[int, int],
    *,
    open_escalations: Collection[OpenEscalation] = (),
) -> RollUp:
    """Assemble the three-section roll-up (design §11; plan C1).

    PURE: no store I/O, no network, no voice. `escalation_ages` is injected (the
    store wrapper computes it with `bump_escalation_ages`). `open_escalations`
    is the set of STILL-OPEN escalations the production path enumerates from the
    board (`escalate.open_escalations`) — surfaced with rising age even when
    this sweep produced no fresh proposal for them (M3). The result is
    structured data + ordering; the running steward speaks it in the chief-of-
    staff voice (design §10), which is NOT this module's concern.
    """
    awaiting = _awaiting_items(decision, proposals, open_escalations, escalation_ages)
    flow = _flow_health(counts, limits, decision.bottleneck)
    groom_target = (
        decision.target["issue_number"]
        if decision.action == Action.GROOM.value and decision.target is not None
        else None
    )
    activity = AutonomousActivity(action=decision.action, groom_target=groom_target)
    return RollUp(
        awaiting_human=awaiting,
        flow_health=flow,
        autonomous_activity=activity,
        is_empty=not awaiting,
    )
