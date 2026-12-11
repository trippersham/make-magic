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
Backlog Steward — the finish-session core (design §6/§7; plan #132 Phase C).

PURE functions over ALREADY-GATHERED data — board rows (the
`board_read.normalize_board` shape), PR link state, and a session's edges +
passive git signals — plus ONE injected I/O seam: archiving a session via
`sys_session_update(session_id, archived=true)`. The reconcile/eligibility logic
is deterministic and offline-unit-testable; the archive call is behind a
`Protocol` so the propose/accept contract is provable without the live MCP tool.

Architecture rule (load-bearing, matching `governor.py`): this module does NOT
import the sibling measure/session scripts. Runtime GATHERING (the omnigent
reads, `gh`, the DuckDB map) is the orchestrator's job, wired in SKILL.md.
Keeping it import-clean is what makes it deterministic. The session's `Edge` /
`GitSignal` inputs mirror `session_map.py`'s shapes (field-for-field), so the
orchestrator feeds `[e.model_dump() for e in edges]` straight in.

The three Phase-C pieces:

  C1 — `is_verifiably_done` / `propose_closures` (PURE). A merged PR declaring
  `Closes #N` is verifiable evidence the issue's work landed => a PROPOSE
  closure (closing is human-gated; never enacted here). An open PR, a merge with
  no linkage, or no PR is NOT evidence; staleness is NEVER evidence (design §8).

  C2 — `detect_unfiled_work` (PURE decision; delegates the writing). Work
  abandoned on a branch/commit/PR that carries no `#N` — which `mm-change`
  REQUIRES on real branches and PRs — is unfiled, and becomes a ticket at the
  funnel stage the work reached. The ticket WRITING delegates to
  `/managing-backlog`; the DECISION (what is unfiled, where it lands) is here.

  C3 — `archive_eligibility` + `plan_finish` + `apply_finish`. The eligibility
  guard (review M13 + adversarial B1/M1): a session is archivable ONLY when it is
  session-WIDE complete — the backing session is NOT live (`session_is_live`),
  every mapped issue landed (corroborated by a merged PR) or safely ticketed on
  the board, with no unfiled WIP — and a session still owning active in-flight
  work is NOT archived. An unlanded issue ABSENT from the board snapshot is
  UNKNOWN, never assumed parked (B1); a session with recent activity is never
  eligible however its cards' stages read (M1). Corroboration PREFERS PR/branch
  edges over title edges (a title `#N` can be a spurious false positive — comms.md). The
  finish action sequences reconcile -> file -> archive -> update-board for ONE
  session; `apply_finish` enacts the archive only on the human's accept, and the
  guard is absolute (an ineligible session is never archived, even on accept).

Usage (library; import the pure functions). `session_is_live` is a REQUIRED
keyword on both calls — the orchestrator resolves it per-session from the cheap
`last_activity_at` via `is_session_live(row, now)` (MISSING-MEANS-LIVE), and
re-reads it at accept so a session that went live is not archived on a stale plan:
    import finish_session as fs
    live = fs.is_session_live(session_row, now)  # per-session, missing => live
    plan = fs.plan_finish(session_work, cards_by_number, prs, session_is_live=live)
    report = fs.apply_finish(plan, archive_writer, propose_mode=False,
                             session_is_live=fs.is_session_live(fresh_row, now))

Maintenance:
    uvx ruff format finish_session.py
    uvx ruff check finish_session.py

References:
    - PEP 723: https://peps.python.org/pep-0723/
    - design.md §6 (hygiene valve), §7 (archive substrate), §8 (safety)
    - .claude/skills/mm-finish-session/references/finishing.md
    - .claude/skills/mm-flow-sessions/references/comms.md (the archive verb,
      the session<->issue map, the title-edge confidence caveat)
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

BoardRow = dict[str, Any]

# The funnel stages (design §2), terminal last. A card at Done is already closed.
_DONE = "Done"
_IN_REVIEW = "In Review"

# The stages at which a session's mapped issue is live, in-flight work: archiving
# the session would stop a runner mid-execution. Earlier stages (Inbox,
# Prioritized, Ready) are parked/handed-off to the board, and later is Done.
ACTIVE_STAGES: frozenset[str] = frozenset({"In Progress", _IN_REVIEW})

# The ONLY stages that count as parked/handed-off-to-the-board — an ALLOWLIST
# (adversarial B1/M1). A mapped issue at one of these is safely ticketed with no
# runner mid-execution, so it does not block an archive. Any OTHER status —
# `None`, `""`, a renamed column (`Doing`), a custom `Blocked` — is UNKNOWN and
# goes through the same trusted/provisional split as an absent card, never the
# old fail-open `continue`. `board_read.normalize_board` emits `status=None` for
# a freshly-added Projects v2 item, which is exactly the B1 case.
PARKED_STAGES: frozenset[str] = frozenset(
    {"Inbox", "Prioritized for Planning", "Ready for Execution", _DONE}
)

# The stages at which a MERGED `Closes #N` is honoured as "landed": the issue has
# settled (In Review awaiting the Done move, or already Done). A merged closer on
# a card the board shows pulled BACK into active development is a reopen (or a
# stacked non-default base) — NOT landed (adversarial M4); it falls through to
# the normal stage logic so this session's live rework still blocks the archive.
LANDED_SETTLED_STAGES: frozenset[str] = frozenset({_IN_REVIEW, _DONE})

# Edge-source provenance that is LOW-confidence: a `#N` mined from a session
# title can be a spurious false positive (`smell#2` -> `#2`), so a title-only
# edge is provisional and must never, by itself, block an archive (comms.md).
PROVISIONAL_SOURCES: frozenset[str] = frozenset({"title"})

# The TRUSTED (verified, out-of-band) edge sources — an ALLOWLIST, not a single-
# string denylist (adversarial M5/M7). `"Title"`, `"title "`, `""`, `"llm-guess"`
# must NOT be read as trusted. Source of truth for the set:
# `mm-flow-sessions/scripts/session_map.py` `VERIFIED_SOURCES` (replicated here,
# not imported — finish_session stays import-clean across skills).
TRUSTED_SOURCES: frozenset[str] = frozenset(
    {"git-commit", "branch", "pr", "steward-seed"}
)

# A passive git signal's `kind` -> the edge `source` it rides in as (mirrors
# `session_map.GIT_SOURCE`). Used to reconcile git-signal-referenced issues into
# the archive guard alongside the mapped edges (adversarial M2).
_GIT_EDGE_SOURCE: dict[str, str] = {"commit": "git-commit", "branch": "branch", "pr": "pr"}

# How long a backing session may go without a turn before it is dormant — the
# per-session liveness window (B1). Mirrors `session_map.DEFAULT_DORMANT_AFTER`.
DEFAULT_LIVENESS_WINDOW = timedelta(hours=24)


def _normalize_source(source: str) -> str:
    """Canonicalise an edge source for the trusted-source allowlist (M5/M7)."""
    return source.strip().lower()


def _as_utc(dt: datetime) -> datetime:
    """Read a tz-naive timestamp as UTC so a comparison never raises."""
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def is_session_live(
    row: Mapping[str, Any] | None,
    now: datetime,
    *,
    window: timedelta = DEFAULT_LIVENESS_WINDOW,
) -> bool:
    """Per-session liveness for the ARCHIVE gate — MISSING-MEANS-LIVE (B1).

    The polarity is the OPPOSITE of the per-card stall signal
    (`session_map.session_liveness`): there, a missing row / missing
    `last_activity_at` reads as dormant (cannot prove liveness). Here it reads as
    LIVE, because archiving a session we cannot prove is dormant would stop a
    possibly-live runner. `sys_session_list` returns the newest page and excludes
    archived sessions, so a truncated gather drops the row of a running session —
    which must therefore count as live, not archivable.

    `row` is the one cheap session row (a mapping carrying `last_activity_at`), or
    `None` when the session was not in the gathered page. Live when `row` is
    `None`, when `last_activity_at` is missing, or when the last turn is within
    `window` of `now`.
    """
    if row is None:
        return True
    last_activity = row.get("last_activity_at")
    if last_activity is None:
        return True
    if not isinstance(last_activity, datetime):
        return True
    return _as_utc(last_activity) >= _as_utc(now) - window

# The funnel stage an abandoned piece of work lands at, by how far it got. The
# strongest signal present wins (a worktree with a branch AND a PR files at the
# PR's stage). `mm-change` requires `#N` on real branches/PRs, so a signal
# WITHOUT an issue ref is exactly abandoned, unfiled work.
_STAGE_BY_KIND: dict[str, str] = {
    "branch": "Inbox",
    "commit": "In Progress",
    "pr": "In Review",
}
_KIND_RANK: dict[str, int] = {"branch": 1, "commit": 2, "pr": 3}


# --- inputs (mirror session_map.py's Edge / GitSignal, import-clean) ----------
class Edge(BaseModel):
    """A many-to-many (session, issue) edge — the `session_map.py` shape.

    `source` records provenance (`title`, `git-commit`, `branch`, `pr`,
    `steward-seed`); `title` is provisional (see `PROVISIONAL_SOURCES`).
    """

    conversation_id: str
    issue_number: int
    source: str
    dev_link: str | None = None


class GitSignal(BaseModel):
    """A passive git/gh signal on a worktree — the `session_map.py` shape.

    `issue_numbers` is the set of `#N` the signal carries (empty => the branch /
    commit / PR references no tracked issue). Gathered free from the git/`gh`
    state the sweep already reads; never by querying a session.
    """

    workspace: str
    issue_numbers: frozenset[int]
    kind: str  # 'commit' | 'branch' | 'pr'
    dev_link: str | None = None


class PullRequest(BaseModel):
    """The PR link state the reconcile needs, gathered from `gh` by the caller.

    `closes_issues` is the set of issues the PR declares `Closes #N` for (the
    native dev-link `mm-change` requires). A closure is proposed only from a
    MERGED PR that declares the issue — the single verifiable done-signal.
    """

    number: int
    merged: bool
    closes_issues: frozenset[int]
    dev_link: str | None = None


class SessionWork(BaseModel):
    """One session's reconcilable state: its mapped edges + passive git signals."""

    conversation_id: str
    edges: list[Edge]
    git_signals: list[GitSignal]


# --- C1: close verifiably-done ------------------------------------------------
class ClosureProposal(BaseModel):
    """A PROPOSED closure of an open issue whose work verifiably landed.

    Closing an issue is permanently human-gated (design §8), so this is only ever
    a proposal folded into the roll-up — never an enacted write. `pr_number` /
    `dev_link` anchor it to the merged PR that justifies it.
    """

    model_config = ConfigDict(frozen=True)

    issue_number: int
    pr_number: int
    dev_link: str | None
    reason: str


def is_verifiably_done(issue_number: int, prs: list[PullRequest]) -> bool:
    """True iff a MERGED PR declares `Closes #issue_number`.

    This is the ONLY verifiable done-signal. An open PR (not merged), a merge
    that declares no linkage, or no PR at all is not evidence — and staleness is
    never evidence (there is deliberately no age path into this predicate).
    """
    return any(p.merged and issue_number in p.closes_issues for p in prs)


def _closing_pr(issue_number: int, prs: list[PullRequest]) -> PullRequest | None:
    """The first merged PR that declares `Closes #issue_number` (the anchor)."""
    return next((p for p in prs if p.merged and issue_number in p.closes_issues), None)


def _is_closed(card: BoardRow) -> bool:
    """A card already at Done (or a closed GitHub issue) needs no closure.

    `state` is read defensively for a caller that supplies it, but
    `board_read.normalize_board` does NOT emit it today (m-7): without the issue's
    open/closed state the only reliable closed-signal here is the Done column, so
    a card genuinely closed-on-GitHub yet still parked at In Review cannot be
    distinguished from a legitimate pre-Done In Review landing — see the Limits
    note in `finishing.md`.
    """
    return card.get("status") == _DONE or card.get("state") == "closed"


def _public_pr_link(pr_number: int, repo: str | None) -> str:
    """The PUBLIC closure dev-link, built ONLY from the trusted repo + numeric PR
    number (B2) — never from a ref fragment that could carry a local session id.
    A bare `PR #N` when the repo is unknown is numeric-only and cannot leak one.
    """
    if repo:
        return f"https://github.com/{repo}/pull/{pr_number}"
    return f"PR #{pr_number}"


def propose_closures(
    cards: list[BoardRow], prs: list[PullRequest], *, repo: str | None = None
) -> list[ClosureProposal]:
    """Propose closing every still-open card whose work verifiably landed (C1).

    Reusable board-wide (the sweep's detect/propose) and per-session (finish).
    An already-closed card is skipped, so re-running proposes nothing new. Never
    proposes on staleness — only a merged `Closes #N` qualifies a card.

    A card the board shows pulled back into active development (not in a settled
    `LANDED_SETTLED_STAGES` stage) with a merged closer is a reopen / stacked
    non-default base, not landed work awaiting a close — it is NEVER auto-proposed
    for closure on that historical merge (adversarial M4). The `dev_link` is built
    from the repo + numeric PR number, never the PR's raw ref fragment (B2).
    """
    proposals: list[ClosureProposal] = []
    for card in cards:
        number = card.get("issue_number")
        if number is None or _is_closed(card):
            continue
        # M4: only a settled card (In Review awaiting the Done move) is landed
        # work to propose closing; a reopened / in-dev card is not.
        if card.get("status") not in LANDED_SETTLED_STAGES:
            continue
        closing = _closing_pr(number, prs)
        if closing is None:
            continue
        proposals.append(
            ClosureProposal(
                issue_number=number,
                pr_number=closing.number,
                dev_link=_public_pr_link(closing.number, repo),
                reason=f"merged PR #{closing.number} declares Closes #{number}",
            )
        )
    return proposals


# --- C2: file unfiled WIP -----------------------------------------------------
class FileTicketProposal(BaseModel):
    """A PROPOSED ticket for work abandoned in a worktree with no `#N`.

    The ticket WRITING is delegated to `/managing-backlog` (prose, reusing
    `/executing`'s discovery-to-ticket flow); this records the DECISION — the
    funnel stage the unfiled work lands at.

    The `conversation_id` is DELIBERATELY NOT a field (B2): this payload is handed
    to `/managing-backlog` to write a PUBLIC GPL issue, and the local-only
    conversation_id must never ride a public ticket. The finish plan keys the
    proposal to its session via `FinishPlan.conversation_id`, OUTSIDE this
    payload. `evidence` is repo-relative — it never carries the absolute
    `/Users/...` workspace path (whose worktree-hash basename would itself trip a
    local-id scrub).
    """

    model_config = ConfigDict(frozen=True)

    funnel_stage: str
    evidence: str
    delegate: str = "/managing-backlog"


def detect_unfiled_work(work: SessionWork) -> FileTicketProposal | None:
    """Decide whether a session carries abandoned, unfiled work (C2).

    Decided PER WORKTREE, not per signal (adversarial M8): `mm-change` carries the
    issue ref on the PR body (`Closes #N`), not necessarily on the branch NAME
    (branches are `<type>/<slug>`), so a worktree is "filed" when ANY of its
    signals carries an issue ref. Only a worktree whose signals ALL lack a ref is
    unfiled; the most-advanced such signal sets the funnel stage. A session with
    no wholly-unreferenced worktree yields no proposal — this stops a fully-landed,
    PR-linked conforming session (its branch name carries no `#N`) from being
    flagged for a duplicate ticket every sweep.
    """
    signals_by_workspace: dict[str, list[GitSignal]] = {}
    for signal in work.git_signals:
        signals_by_workspace.setdefault(signal.workspace, []).append(signal)
    unfiled: list[GitSignal] = []
    for signals in signals_by_workspace.values():
        if any(s.issue_numbers for s in signals):
            continue  # this worktree is filed — some signal carries an issue ref
        unfiled.extend(signals)
    if not unfiled:
        return None
    best = max(unfiled, key=lambda s: _KIND_RANK.get(s.kind, 0))
    stage = _STAGE_BY_KIND.get(best.kind, "Inbox")
    return FileTicketProposal(
        funnel_stage=stage,
        evidence=f"unfiled {best.kind} with no issue reference",
    )


# --- C3: the archive eligibility guard (review M13) ---------------------------
class ArchiveEligibility(BaseModel):
    """Whether a session is session-WIDE complete and so safe to archive.

    `blocking_issues` are trusted, in-flight, unlanded mapped issues — the
    session still owns active work, so it is NOT eligible. `provisional_active`
    are title-only edges to active cards: low-confidence (possibly a spurious
    `#N`). `needs_human` is the THIRD state (adversarial M2/M3): the session is
    not blocked by trusted live work, but it cannot be declared session-wide
    complete either — it has a provisional active edge, or NO trusted evidence at
    all — so it is surfaced to the human, `eligible=False`, never archived.

    `conversation_id` is the immutable session identity the eligibility was
    computed for (adversarial M9): `apply_finish` refuses to archive unless the
    plan's own `conversation_id` matches it, so an eligibility built for one
    session can never be transplanted to archive another.
    """

    model_config = ConfigDict(frozen=True)

    eligible: bool
    reason: str
    blocking_issues: list[int]
    provisional_active: list[int]
    needs_human: bool = False
    conversation_id: str = ""


def _is_trusted(issue_number: int, edges: list[Edge]) -> bool:
    """True iff some edge for the issue is corroborated by a TRUSTED source.

    An ALLOWLIST (`TRUSTED_SOURCES`), normalised — not a `title` denylist — so a
    malformed/unknown source (`"Title"`, `""`, `"llm-guess"`) is NOT trusted
    (adversarial M5/M7).
    """
    return any(
        e.issue_number == issue_number
        and _normalize_source(e.source) in TRUSTED_SOURCES
        for e in edges
    )


def _has_trusted_evidence(edges: list[Edge], merged_closures: frozenset[int]) -> bool:
    """True iff the session has ANY trusted (verified) evidence to reconcile on.

    A session with only title edges — or no edges at all — has NO trusted
    evidence, so a "session-wide complete" verdict would be vacuous (adversarial
    M2/M3). A verified edge or a corroborated merged closure is trusted evidence.
    """
    if any(_normalize_source(e.source) in TRUSTED_SOURCES for e in edges):
        return True
    return bool(merged_closures & {e.issue_number for e in edges})


def archive_eligibility(
    edges: list[Edge],
    cards_by_number: dict[int, BoardRow],
    merged_closures: frozenset[int],
    *,
    has_unfiled_work: bool,
    session_is_live: bool,
    conversation_id: str = "",
) -> ArchiveEligibility:
    """The pure archive guard (C3 / review M13 + adversarial B1/M1).

    Eligible ONLY when the session is session-WIDE complete: the session is NOT
    live, there is no unfiled WIP, and every mapped issue is either landed (in
    `merged_closures` — PR corroboration) or parked/ticketed on the board (not in
    an `ACTIVE_STAGES` stage). A trusted (non-title) edge to an active, unlanded
    issue BLOCKS — that is live work whose runner archiving would stop. A
    title-only such edge is provisional: surfaced, never blocking (comms.md's
    spurious-`#N` caveat; GitHub corrects it). The guard PREFERS PR/branch
    corroboration over the card title.

    An UNLANDED issue ABSENT from the board snapshot is UNKNOWN state, not
    evidence of parking (B1): an open issue with a branch not yet on the board,
    or a scoped/stale read. A trusted edge to such an absent issue blocks; a
    title-only edge is provisional. The session-wide-complete verdict is never
    returned when an issue has no board evidence of parking.

    `session_is_live` is the orchestrator-resolved liveness of the backing
    session (from `session_map.session_liveness` / `last_activity_at` + the
    dormancy window — consume-not-detect, so this module stays import-clean).
    Board status is unreliable in the window before the PROPOSE move to In
    Progress is accepted, so a session with RECENT activity can NEVER be eligible
    regardless of any mapped card's stage (M1): archiving it stops a live runner.
    """
    blocking: list[int] = []
    provisional: list[int] = []
    for number in sorted({e.issue_number for e in edges}):
        card = cards_by_number.get(number)
        status = card.get("status") if card is not None else None
        # M4: a merged closer is "landed" ONLY when the board agrees the issue
        # settled (card absent, or in a settled stage). A merged closer on a card
        # the board shows pulled back into active dev is a reopen / stacked base —
        # NOT landed; it falls through so this session's live rework still blocks.
        if number in merged_closures and (card is None or status in LANDED_SETTLED_STAGES):
            continue  # landed — corroborated by a merged PR, board settled
        if status in PARKED_STAGES:
            continue  # parked / handed-off to the board (ticketed) — safe
        # Active (In Progress / In Review), unknown status (M1 allowlist: None,
        # "", a renamed/unrecognised column), or an absent card (B1) — all are
        # UNKNOWN-or-active and take the trusted/provisional split.
        trusted = _is_trusted(number, edges)
        (blocking if trusted else provisional).append(number)

    needs_human = False
    if session_is_live is not False:
        # Strict: only a resolved `session_is_live is False` may pass (B1/B2).
        # `None`/`0`/`""` (unknown liveness) force ineligible, never read as not-live.
        reason = "session is live (recent activity); a live runner is never archived"
        eligible = False
    elif has_unfiled_work:
        reason = "unfiled work must be ticketed before archiving (file-first)"
        eligible = False
    elif blocking:
        reason = f"session still owns active work on {blocking}"
        eligible = False
    elif provisional:
        # M3: a provisional (title-only) active edge is not blocking, but it
        # cannot clear a session-wide-complete verdict either — surface to human.
        reason = (
            f"needs human: provisional (title-only) active edge(s) on {provisional} "
            "— corroborate against git/PR before archiving"
        )
        eligible = False
        needs_human = True
    elif not _has_trusted_evidence(edges, merged_closures):
        # M2/M3: no trusted evidence gathered (only title edges, or nothing) —
        # "session-wide complete" would be vacuous. Surface to human.
        reason = (
            "needs human: no trusted (git/PR) evidence this session is complete "
            "— nothing to corroborate an archive"
        )
        eligible = False
        needs_human = True
    else:
        reason = "session-wide complete: all mapped issues landed or ticketed"
        eligible = True
    return ArchiveEligibility(
        eligible=eligible,
        reason=reason,
        blocking_issues=blocking,
        provisional_active=provisional,
        needs_human=needs_human,
        conversation_id=conversation_id,
    )


def merged_closed_issues(prs: list[PullRequest]) -> frozenset[int]:
    """The issues closed by a MERGED PR — the corroborated 'landed' set."""
    landed: set[int] = set()
    for p in prs:
        if p.merged:
            landed |= p.closes_issues
    return frozenset(landed)


# --- C3: the finish orchestration (reconcile -> file -> archive) --------------
class FinishPlan(BaseModel):
    """The finish action for ONE session as DATA: reconcile, file, then the guard.

    `closures` (C1) and `file_ticket` (C2) are propose-mode outputs; `eligibility`
    (C3) gates the archive. The order is load-bearing: `file_ticket` feeds the
    guard (`has_unfiled_work`), so a session with unfiled work is never eligible
    until that work is filed — file-before-archive, structurally.

    FROZEN (adversarial M9): the plan's `conversation_id` cannot be mutated after
    it is built, so an approval taken for this plan can never be re-pointed at a
    different session. The eligibility carries the same id, and `apply_finish`
    verifies the two match before any archive.
    """

    model_config = ConfigDict(frozen=True)

    conversation_id: str
    closures: list[ClosureProposal]
    file_ticket: FileTicketProposal | None
    eligibility: ArchiveEligibility


def _reconciled_edges(work: SessionWork) -> list[Edge]:
    """The session's mapped edges PLUS synthetic trusted edges for every issue a
    passive git signal references (adversarial M2).

    A branch/commit/PR on this session's worktree that carries `#N` is trusted,
    out-of-band evidence the session owns work on `#N`, even when the session-map
    has not yet minted an `Edge` for it. Reconciling both means current git state
    is never ignored when deciding session-wide completion.
    """
    edges = list(work.edges)
    for signal in work.git_signals:
        source = _GIT_EDGE_SOURCE.get(signal.kind, signal.kind)
        for issue in signal.issue_numbers:
            edges.append(
                Edge(
                    conversation_id=work.conversation_id,
                    issue_number=issue,
                    source=source,
                    dev_link=signal.dev_link,
                )
            )
    return edges


def plan_finish(
    work: SessionWork,
    cards_by_number: dict[int, BoardRow],
    prs: list[PullRequest],
    *,
    session_is_live: bool,
    repo: str | None = None,
) -> FinishPlan:
    """Build the finish plan for one session (pure): reconcile -> file -> guard.

    Reconcile proposes closure of the session's verifiably-done mapped issues;
    file detects unfiled WIP; the guard decides archive eligibility with the
    unfiled-work result folded in. The guard reconciles BOTH the mapped edges and
    the issues the session's passive git signals reference (M2), so current git
    state is never ignored. `session_is_live` (the orchestrator-resolved
    backing-session liveness; a REQUIRED keyword — there is no unsafe default) is
    threaded straight to the guard so a session with recent activity is never
    eligible, whatever its cards' stages (M1/B1). Nothing is enacted —
    `apply_finish` does that.
    """
    edges = _reconciled_edges(work)
    session_issues = {e.issue_number for e in edges}
    session_cards = [
        cards_by_number[n] for n in sorted(session_issues) if n in cards_by_number
    ]
    closures = propose_closures(session_cards, prs, repo=repo)
    file_ticket = detect_unfiled_work(work)
    eligibility = archive_eligibility(
        edges,
        cards_by_number,
        merged_closed_issues(prs),
        has_unfiled_work=file_ticket is not None,
        session_is_live=session_is_live,
        conversation_id=work.conversation_id,
    )
    return FinishPlan(
        conversation_id=work.conversation_id,
        closures=closures,
        file_ticket=file_ticket,
        eligibility=eligibility,
    )


# --- the one I/O seam: archive via sys_session_update(archived=true) ----------
@runtime_checkable
class ArchiveWriter(Protocol):
    """The single I/O seam (design §8). The production impl is AGENT-SIDE: the
    orchestrator calls the MCP tool `sys_session_update(session_id=<conv>,
    archived=true)` — the universal archive that stops the runner and unpins the
    session (comms.md; verified live). There is no CLI to shell to, so unlike
    `escalate.GhEscalationWriter` no concrete writer ships here; tests inject a
    spy. `delete_worktree` is NOT exposed by `sys_session_update`, so archive is
    non-destructive by construction — never a worktree delete."""

    def archive(self, conversation_id: str) -> None: ...


class FinishReport(BaseModel):
    """The outcome of `apply_finish`.

    `archived` is True only when the human accepted (`propose_mode is False`) AND
    the guard passed. In propose-mode, or for an ineligible session, nothing is
    archived and `archived` is False.
    """

    model_config = ConfigDict(frozen=True)

    propose_mode: bool
    archived: bool
    conversation_id: str
    eligibility: ArchiveEligibility


def apply_finish(
    plan: FinishPlan,
    writer: ArchiveWriter,
    *,
    propose_mode: bool | None = True,
    session_is_live: bool,
) -> FinishReport:
    """Enact (or dry-run) the archive step of a finish plan.

    propose_mode on (DEFAULT): make ZERO archive calls — the plan is a dry-run.
    propose_mode off (the human accepted): archive the session via the injected
    writer, but ONLY if every gate passes. The accept test is `is False`, not
    `not propose_mode` (mirroring `escalate.apply`): a falsy-but-not-False value
    (None/0/"") must never be read as an accept.

    THREE gates, all required before the single archive write:
      1. the eligibility guard passed at plan time (`plan.eligibility.eligible`);
      2. the plan's identity matches the eligibility it carries
         (`conversation_id`) — an eligibility built for one session can never be
         transplanted onto a plan that archives another (adversarial M9);
      3. liveness is RE-ASSERTED here at enactment with a fresh read
         (`session_is_live`, a REQUIRED keyword) — only `is False` may pass, so a
         session that went live between plan time and a late accept is not
         archived on the stale plan (adversarial B1).

    The guard is ABSOLUTE — an ineligible/mismatched/live session is never
    archived, even on an explicit accept. The closure and file-ticket proposals
    stay propose-mode and are folded into the roll-up by the caller.
    """
    is_accept = propose_mode is False
    reported_propose_mode = not is_accept
    identity_matches = plan.conversation_id == plan.eligibility.conversation_id
    not_live = session_is_live is False

    may_archive = (
        is_accept and plan.eligibility.eligible and identity_matches and not_live
    )
    if not may_archive:
        return FinishReport(
            propose_mode=reported_propose_mode,
            archived=False,
            conversation_id=plan.conversation_id,
            eligibility=plan.eligibility,
        )

    writer.archive(plan.conversation_id)
    return FinishReport(
        propose_mode=reported_propose_mode,
        archived=True,
        conversation_id=plan.conversation_id,
        eligibility=plan.eligibility,
    )
