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
Backlog Steward — the deterministic governor core (design §4, plan #131 A2-A5).

PURE functions over ALREADY-GATHERED data: board rows (the
`board_read.normalize_board` shape), aging rows (the `aging_wip` view shape),
the typed `StewardConfig`, and injected stall counts in -> a `Decision` out.

Architecture rule (load-bearing): this module does NOT import `board_read`,
`flow_store`, or `session_map` from the sibling measure/session skills. Runtime
GATHERING (calling those CLIs / `gh` / the DuckDB views) is the orchestrator's
job, wired in SKILL.md in a later phase. Keeping the governor import-clean is
what makes it deterministic and offline-unit-testable.

The one non-deterministic seam is the Inbox-priority ranker (A5): an interface
the brain implements, called by the selector ONLY on a GROOM action and ONLY
over the deterministically-gated eligible_set. A deterministic stub ships here
for tests; the brain-backed impl is wired later.

Usage (library; import the pure functions):
    import governor as gov
    decision = gov.select(board_rows, aging_rows, config, stall_counts)

Maintenance:
    uvx ruff format governor.py
    uvx ruff check governor.py

References:
    - PEP 723: https://peps.python.org/pep-0723/
    - design.md §4 (governor), §8 (safety); implementation-131-governor.md A2-A5
    - the CONSUMED (never imported) measure layer:
      .claude/skills/mm-flow-metrics/scripts/{views.sql,board_read.py}
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

# Funnel order (design §2); the final deterministic tie-break for bottleneck.
FUNNEL: tuple[str, ...] = (
    "Inbox",
    "Prioritized for Planning",
    "Ready for Execution",
    "In Progress",
    "In Review",
    "Done",
)

# Labels that PAUSE the aging clock — a paused card is never a stall (design §4).
PAUSE_LABELS: frozenset[str] = frozenset({"blocked", "needs-info"})

# Labels that mark an Inbox item as higher-priority for the ranker stub.
PRIORITY_LABELS: frozenset[str] = frozenset({"expedite", "priority"})

# The stage directly downstream of Inbox: intake's immediate pull target.
_DOWNSTREAM_OF_INBOX = "Prioritized for Planning"

BoardRow = dict[str, Any]
AgingRow = dict[str, Any]


class Action(str, Enum):
    """The three sweep actions, in priority order."""

    ESCALATE = "ESCALATE"
    GROOM = "GROOM"
    HOLD = "HOLD"


class Decision(BaseModel):
    """The governor's verdict for one sweep.

    `target` is the single card for an ESCALATE (worst-over-SLE) or the chosen
    card for a GROOM when a ranker is supplied. `eligible_set` is the
    deterministic groom-candidate set (set only on GROOM). `bottleneck` is the
    constraint stage, reported on every decision so a HOLD is explainable.
    """

    model_config = ConfigDict(use_enum_values=True)

    action: Action
    target: BoardRow | None = None
    eligible_set: list[BoardRow] | None = None
    bottleneck: str | None = None


# ----------------------------------------------------------------- A2: WIP math
def counts_by_stage(board_rows: list[BoardRow]) -> dict[str, int]:
    """Tally board rows by their Status. Rows with no status are ignored."""
    counts: dict[str, int] = {}
    for row in board_rows:
        status = row.get("status")
        if status is None:
            continue
        counts[status] = counts.get(status, 0) + 1
    return counts


def _is_unbounded(limit: int | None) -> bool:
    """A limit of 0 (or missing) means no WIP cap is enforced (Inbox/Done)."""
    return limit is None or limit <= 0


def has_pull_capacity(
    stage: str, counts: dict[str, int], limits: dict[str, int]
) -> bool:
    """True when `stage` can accept more work: under its cap, or uncapped."""
    limit = limits.get(stage)
    if _is_unbounded(limit):
        return True
    return counts.get(stage, 0) < limit


# ------------------------------------------------- A3: debounced stall predicate
def _aging_by_item(aging_rows: list[AgingRow]) -> dict[str, float]:
    """Map item_node_id -> active (net, minus-blocked) seconds in current state."""
    return {row["item_node_id"]: row["net_secs"] for row in aging_rows}


def is_stalled(
    card: BoardRow,
    aging_rows: list[AgingRow],
    sle: dict[str, int],
    stall_counts: dict[str, int],
    debounce: int = 2,
) -> bool:
    """Pure stall predicate (no store I/O; counts are injected).

    Stalled iff: the card is NOT paused (`blocked`/`needs-info`), its active age
    (net_secs from `aging_wip`, already minus-blocked) exceeds its stage SLE,
    AND it has been past-SLE on >= `debounce` consecutive sweeps.
    """
    if PAUSE_LABELS.intersection(card.get("labels") or []):
        return False
    node = card["item_node_id"]
    ages = _aging_by_item(aging_rows)
    if node not in ages:
        return False
    threshold = sle.get(card.get("status"))
    if threshold is None:
        return False
    past_sle = ages[node] > threshold
    return past_sle and stall_counts.get(node, 0) >= debounce


def bump_stall_counts(
    prev_counts: dict[str, int], past_sle_by_item: dict[str, bool]
) -> dict[str, int]:
    """Pure consecutive-count transition for this sweep.

    Increment the count for each item still past SLE; reset to 0 otherwise.
    Items absent from `past_sle_by_item` (gone from the board) drop out. The
    FILE persistence (reading/writing the steward store at
    ~/.local/share/backlog-steward/) is a thin wrapper kept OUT of this pure
    transition so the predicate is unit-tested with injected counts.
    """
    nxt: dict[str, int] = {}
    for node, past_sle in past_sle_by_item.items():
        nxt[node] = prev_counts.get(node, 0) + 1 if past_sle else 0
    return nxt


# --------------------------------------------------------------- A4: bottleneck
def _fill_ratio(stage: str, counts: dict[str, int], limits: dict[str, int]) -> float:
    """count / limit for a CONSTRAINED stage (caller excludes unbounded ones)."""
    limit = limits[stage]
    return counts.get(stage, 0) / limit


def bottleneck(
    counts: dict[str, int],
    limits: dict[str, int],
    throughput: dict[str, float] | None = None,
) -> str | None:
    """The constraint stage: fullest-relative-to-limit (Theory of Constraints).

    Tie-break on the slowest-draining stage (lowest `throughput`), then on
    funnel order for full determinism. Unbounded stages (limit 0/missing) and
    stages off the funnel are never candidates. Returns None when nothing is
    WIP-constrained.
    """
    throughput = throughput or {}
    # A stage is a constraint only when it is bounded, on the funnel, AND
    # actually holds work. An empty bounded stage (fill ratio 0) is not a
    # bottleneck, so an idle/empty board yields None rather than a phantom
    # bottleneck at the earliest funnel position (m4).
    candidates = [
        stage
        for stage in limits
        if not _is_unbounded(limits.get(stage))
        and stage in FUNNEL
        and counts.get(stage, 0) > 0
    ]
    if not candidates:
        return None

    def sort_key(stage: str) -> tuple[float, float, int]:
        # Most-full first (negate ratio), then slowest-draining (ascending
        # throughput), then earliest funnel position.
        return (
            -_fill_ratio(stage, counts, limits),
            throughput.get(stage, 0.0),
            FUNNEL.index(stage),
        )

    return min(candidates, key=sort_key)


# --------------------------------------------------- A5: Inbox-priority ranker
@runtime_checkable
class InboxRanker(Protocol):
    """The one non-deterministic seam. The brain implements this; the selector
    calls it ONLY on a GROOM action, ONLY over the gated eligible_set."""

    def rank_inbox(
        self, eligible_set: list[BoardRow], context: dict[str, Any]
    ) -> BoardRow:
        """Return the single card to pull next, chosen from `eligible_set`."""
        ...


class DeterministicInboxRanker:
    """Deterministic stub ranker for tests + a safe default.

    Order: priority label (expedite/priority) first, then oldest active-age,
    then lowest issue number. `context["active_age"]` maps item_node_id ->
    active seconds. The brain-backed implementation is wired in SKILL.md later.
    """

    def rank_inbox(
        self, eligible_set: list[BoardRow], context: dict[str, Any]
    ) -> BoardRow:
        ages: dict[str, float] = context.get("active_age", {})

        def sort_key(card: BoardRow) -> tuple[bool, float, int]:
            is_priority = bool(PRIORITY_LABELS.intersection(card.get("labels") or []))
            age = ages.get(card["item_node_id"], 0.0)
            # Priority first (not is_priority ascending), then oldest age
            # (negate), then lowest issue number.
            return (not is_priority, -age, card["issue_number"])

        return min(eligible_set, key=sort_key)


# ------------------------------------------------- A4: deterministic selector
def _ungroomed_inbox(board_rows: list[BoardRow]) -> list[BoardRow]:
    """Inbox cards eligible for grooming: in Inbox and not paused."""
    return [
        row
        for row in board_rows
        if row.get("status") == "Inbox"
        and not PAUSE_LABELS.intersection(row.get("labels") or [])
    ]


def _stalled_cards(
    board_rows: list[BoardRow],
    aging_rows: list[AgingRow],
    config: Any,
    stall_counts: dict[str, int],
) -> list[BoardRow]:
    return [
        row
        for row in board_rows
        if is_stalled(
            row, aging_rows, config.sle_seconds, stall_counts, config.debounce_sweeps
        )
    ]


def select(
    board_rows: list[BoardRow],
    aging_rows: list[AgingRow],
    config: Any,
    stall_counts: dict[str, int],
    ranker: InboxRanker | None = None,
) -> Decision:
    """The ordered, deterministic sweep decision (design §4; plan A4/D1).

    Order: ESCALATE (worst-over-SLE first) -> GROOM (iff Inbox has an ungroomed
    item AND the downstream stage has pull AND the bottleneck is below
    `groom_threshold`) -> else HOLD. The gate is fully deterministic; the ONLY
    judgment is which eligible Inbox card to pull, delegated to the ranker and
    only on a GROOM.
    """
    counts = counts_by_stage(board_rows)
    bn = bottleneck(counts, config.wip_limits)

    # 1) ESCALATE — a confirmed stall always wins. Worst-over-SLE first.
    stalled = _stalled_cards(board_rows, aging_rows, config, stall_counts)
    if stalled:
        ages = _aging_by_item(aging_rows)

        def overage(row: BoardRow) -> tuple[float, int]:
            sle = config.sle_seconds.get(row.get("status"), 0)
            over = ages.get(row["item_node_id"], 0.0) - sle
            # Most-over-SLE first (negate), then lowest issue number.
            return (-over, row["issue_number"])

        return Decision(
            action=Action.ESCALATE, target=min(stalled, key=overage), bottleneck=bn
        )

    # 2) GROOM — only when the whole funnel is healthy enough to pull intake.
    eligible = _ungroomed_inbox(board_rows)
    downstream_has_pull = has_pull_capacity(
        _DOWNSTREAM_OF_INBOX, counts, config.wip_limits
    )
    bottleneck_healthy = (
        bn is None
        or _fill_ratio(bn, counts, config.wip_limits) < config.groom_threshold
    )
    if eligible and downstream_has_pull and bottleneck_healthy:
        target: BoardRow | None = None
        if ranker is not None:
            context = {"active_age": _aging_by_item(aging_rows)}
            target = ranker.rank_inbox(eligible, context)
            # M1: the ranker is the one non-deterministic seam, but it must pick
            # WITHIN the deterministically-gated eligible_set — it can never
            # introduce a card the gate did not clear. A pick that is not a
            # member (a rogue/buggy ranker, or a fabricated card) is a contract
            # breach: fail closed rather than emit a GROOM targeting an
            # unvetted card (e.g. a blocked/paused one the gate excluded).
            if not any(target is candidate for candidate in eligible):
                msg = (
                    "InboxRanker returned a card outside the eligible_set "
                    f"(issue {target.get('issue_number')!r}); the ranker may only "
                    "pick within the gated eligible candidates"
                )
                raise ValueError(msg)
        return Decision(
            action=Action.GROOM, target=target, eligible_set=eligible, bottleneck=bn
        )

    # 3) HOLD — nothing to escalate, flow not healthy enough to groom.
    return Decision(action=Action.HOLD, bottleneck=bn)
