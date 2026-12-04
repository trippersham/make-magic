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

Usage (library; import the pure functions):
    import finish_session as fs
    plan = fs.plan_finish(session_work, cards_by_number, prs)
    report = fs.apply_finish(plan, archive_writer, propose_mode=False)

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

from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

BoardRow = dict[str, Any]

# The funnel stages (design §2), terminal last. A card at Done is already closed.
_DONE = "Done"

# The stages at which a session's mapped issue is live, in-flight work: archiving
# the session would stop a runner mid-execution. Earlier stages (Inbox,
# Prioritized, Ready) are parked/handed-off to the board, and later is Done.
ACTIVE_STAGES: frozenset[str] = frozenset({"In Progress", "In Review"})

# Edge-source provenance that is LOW-confidence: a `#N` mined from a session
# title can be a spurious false positive (`smell#2` -> `#2`), so a title-only
# edge is provisional and must never, by itself, block an archive (comms.md).
# Everything else (git-commit / branch / pr / steward-seed) is trusted.
PROVISIONAL_SOURCES: frozenset[str] = frozenset({"title"})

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
    """A card already at Done (or a closed GitHub issue) needs no closure."""
    return card.get("status") == _DONE or card.get("state") == "closed"


def propose_closures(
    cards: list[BoardRow], prs: list[PullRequest]
) -> list[ClosureProposal]:
    """Propose closing every still-open card whose work verifiably landed (C1).

    Reusable board-wide (the sweep's detect/propose) and per-session (finish).
    An already-closed card is skipped, so re-running proposes nothing new. Never
    proposes on staleness — only a merged `Closes #N` qualifies a card.
    """
    proposals: list[ClosureProposal] = []
    for card in cards:
        number = card.get("issue_number")
        if number is None or _is_closed(card):
            continue
        closing = _closing_pr(number, prs)
        if closing is None:
            continue
        proposals.append(
            ClosureProposal(
                issue_number=number,
                pr_number=closing.number,
                dev_link=closing.dev_link,
                reason=f"merged PR #{closing.number} declares Closes #{number}",
            )
        )
    return proposals


# --- C2: file unfiled WIP -----------------------------------------------------
class FileTicketProposal(BaseModel):
    """A PROPOSED ticket for work abandoned in a session/branch with no `#N`.

    The ticket WRITING is delegated to `/managing-backlog` (prose, reusing
    `/executing`'s discovery-to-ticket flow); this records the DECISION — which
    session's work is unfiled and the funnel stage it lands at.
    """

    model_config = ConfigDict(frozen=True)

    conversation_id: str
    funnel_stage: str
    evidence: str
    delegate: str = "/managing-backlog"


def detect_unfiled_work(work: SessionWork) -> FileTicketProposal | None:
    """Decide whether a session carries abandoned, unfiled work (C2).

    A git signal (branch / commit / PR) whose `issue_numbers` is empty references
    no tracked issue — and `mm-change` REQUIRES `#N` on real branches and PRs, so
    an unreferenced signal is exactly abandoned work. The most-advanced such
    signal sets the funnel stage. A signal that carries an issue ref is already
    filed; a session with no unreferenced signal yields no proposal.
    """
    unfiled = [s for s in work.git_signals if not s.issue_numbers]
    if not unfiled:
        return None
    best = max(unfiled, key=lambda s: _KIND_RANK.get(s.kind, 0))
    stage = _STAGE_BY_KIND.get(best.kind, "Inbox")
    return FileTicketProposal(
        conversation_id=work.conversation_id,
        funnel_stage=stage,
        evidence=f"unfiled {best.kind} with no issue reference on {best.workspace}",
    )


# --- C3: the archive eligibility guard (review M13) ---------------------------
class ArchiveEligibility(BaseModel):
    """Whether a session is session-WIDE complete and so safe to archive.

    `blocking_issues` are trusted, in-flight, unlanded mapped issues — the
    session still owns active work, so it is NOT eligible. `provisional_active`
    are title-only edges to active cards: low-confidence (possibly a spurious
    `#N`), surfaced to the human but never blocking (GitHub stays the truth).
    """

    model_config = ConfigDict(frozen=True)

    eligible: bool
    reason: str
    blocking_issues: list[int]
    provisional_active: list[int]


def _is_trusted(issue_number: int, edges: list[Edge]) -> bool:
    """True iff some edge for the issue is corroborated (not title-only)."""
    return any(
        e.issue_number == issue_number and e.source not in PROVISIONAL_SOURCES
        for e in edges
    )


def archive_eligibility(
    edges: list[Edge],
    cards_by_number: dict[int, BoardRow],
    merged_closures: frozenset[int],
    *,
    has_unfiled_work: bool,
    session_is_live: bool = False,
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
        if number in merged_closures:
            continue  # landed — corroborated by a merged PR
        card = cards_by_number.get(number)
        if card is None:
            # B1: an absent card for a non-landed issue is UNKNOWN, not parked.
            trusted = _is_trusted(number, edges)
            (blocking if trusted else provisional).append(number)
            continue
        if card.get("status") not in ACTIVE_STAGES:
            continue  # parked / handed-off to the board (ticketed) — safe
        if _is_trusted(number, edges):
            blocking.append(number)
        else:
            provisional.append(number)

    if session_is_live:
        reason = "session is live (recent activity); a live runner is never archived"
        eligible = False
    elif has_unfiled_work:
        reason = "unfiled work must be ticketed before archiving (file-first)"
        eligible = False
    elif blocking:
        reason = f"session still owns active work on {blocking}"
        eligible = False
    else:
        reason = "session-wide complete: all mapped issues landed or ticketed"
        eligible = True
    return ArchiveEligibility(
        eligible=eligible,
        reason=reason,
        blocking_issues=blocking,
        provisional_active=provisional,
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
    """

    conversation_id: str
    closures: list[ClosureProposal]
    file_ticket: FileTicketProposal | None
    eligibility: ArchiveEligibility


def plan_finish(
    work: SessionWork,
    cards_by_number: dict[int, BoardRow],
    prs: list[PullRequest],
    *,
    session_is_live: bool = False,
) -> FinishPlan:
    """Build the finish plan for one session (pure): reconcile -> file -> guard.

    Reconcile proposes closure of the session's verifiably-done mapped issues;
    file detects unfiled WIP; the guard decides archive eligibility with the
    unfiled-work result folded in. `session_is_live` (the orchestrator-resolved
    backing-session liveness) is threaded straight to the guard so a session with
    recent activity is never eligible, whatever its cards' stages (M1). Nothing
    is enacted — `apply_finish` does that.
    """
    session_issues = {e.issue_number for e in work.edges}
    session_cards = [
        cards_by_number[n] for n in sorted(session_issues) if n in cards_by_number
    ]
    closures = propose_closures(session_cards, prs)
    file_ticket = detect_unfiled_work(work)
    eligibility = archive_eligibility(
        work.edges,
        cards_by_number,
        merged_closed_issues(prs),
        has_unfiled_work=file_ticket is not None,
        session_is_live=session_is_live,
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
) -> FinishReport:
    """Enact (or dry-run) the archive step of a finish plan.

    propose_mode on (DEFAULT): make ZERO archive calls — the plan is a dry-run.
    propose_mode off (the human accepted): archive the session via the injected
    writer, but ONLY if the guard passed. The accept test is `is False`, not
    `not propose_mode` (mirroring `escalate.apply`): a falsy-but-not-False value
    (None/0/"") must never be read as an accept. The eligibility guard is
    ABSOLUTE — an ineligible session is never archived, even on an explicit
    accept; its blockers must be resolved first. The closure and file-ticket
    proposals stay propose-mode and are folded into the roll-up by the caller.
    """
    is_accept = propose_mode is False
    reported_propose_mode = not is_accept

    if not is_accept or not plan.eligibility.eligible:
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
