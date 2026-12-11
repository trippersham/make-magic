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
Offline, deterministic tests for the finish-session core (#132 Phase C).

No network, no omnigent, no board: every decision is pure over fixtures (board
rows, PR link state, session edges + git signals). The ONE I/O seam — archiving
a session via `sys_session_update(archived=true)` — is an injected spy, so the
propose/accept contract is provable without the live MCP tool. Proves:

  C1 — close verifiably-done: a merged PR declaring `Closes #N` makes an open
  card verifiably done => a PROPOSE closure; an open PR, a merge with no
  linkage, no PR, or an already-closed card does NOT; staleness NEVER does.
  C2 — file unfiled WIP: a worktree whose signals carry no `#N` is abandoned-
  unfiled work => a file-ticket proposal at the funnel stage the work reached;
  work that carries an issue ref ON THE WORKTREE is already filed.
  C3 — the archive eligibility guard (review M13) + the finish orchestration:
  only a session-WIDE-complete session (all mapped issues landed or ticketed,
  corroborated by PR/branch over title edges, no unfiled WIP) is eligible; an
  in-flight corroborated edge blocks; a provisional title-only edge, or a session
  with no trusted evidence, is surfaced to the human (needs_human); propose-mode
  archives nothing; an ineligible session is never archived even on accept.

The cloud-review-132 fixes (B1/B2/M1-M9 + folded minors) each add a named test.

Usage:
    uv run --with pytest --with pydantic \
        pytest .claude/skills/mm-finish-session/scripts/test_finish_session.py

Maintenance:
    uvx ruff check test_finish_session.py
    uvx ruff format test_finish_session.py
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import finish_session as fs
import pytest
from pydantic import ValidationError

NOW = datetime(2026, 12, 4, 12, 0, tzinfo=UTC)


# --------------------------------------------------------------------- fixtures
def card(number: int, status: str = "In Progress", **extra: Any) -> dict[str, Any]:
    """A minimal board row in `board_read.normalize_board` shape."""
    return {"issue_number": number, "status": status, "labels": [], **extra}


def pr(
    number: int, *, merged: bool, closes: set[int], dev_link: str | None = None
) -> fs.PullRequest:
    return fs.PullRequest(
        number=number,
        merged=merged,
        closes_issues=frozenset(closes),
        dev_link=dev_link,
    )


def edge(issue: int, source: str = "pr", conv: str = "conv-1") -> fs.Edge:
    return fs.Edge(conversation_id=conv, issue_number=issue, source=source)


def git(
    kind: str,
    issues: set[int] | frozenset[int] = frozenset(),
    ws: str = "/repo",
) -> fs.GitSignal:
    return fs.GitSignal(workspace=ws, issue_numbers=frozenset(issues), kind=kind)


def session(
    *, conv: str = "conv-1", edges: list[fs.Edge], signals: list[fs.GitSignal]
) -> fs.SessionWork:
    return fs.SessionWork(conversation_id=conv, edges=edges, git_signals=signals)


def eligibility(
    edges: list[fs.Edge],
    cards: dict[int, dict[str, Any]],
    merged: frozenset[int],
    *,
    has_unfiled_work: bool = False,
    session_is_live: bool = False,
    conversation_id: str = "conv-1",
) -> fs.ArchiveEligibility:
    return fs.archive_eligibility(
        edges,
        cards,
        merged,
        has_unfiled_work=has_unfiled_work,
        session_is_live=session_is_live,
        conversation_id=conversation_id,
    )


# ============================================================ C1: verifiably done
def test_merged_pr_with_closes_is_verifiably_done() -> None:
    prs = [pr(10, merged=True, closes={42})]
    assert fs.is_verifiably_done(42, prs) is True


def test_open_pr_with_closes_is_not_done() -> None:
    # The PR declares Closes #42 but has not merged — the work has not landed.
    prs = [pr(10, merged=False, closes={42})]
    assert fs.is_verifiably_done(42, prs) is False


def test_merged_pr_without_closes_linkage_is_not_done() -> None:
    # A merge that does not declare Closes #42 is not verifiable evidence for 42.
    prs = [pr(10, merged=True, closes={99})]
    assert fs.is_verifiably_done(42, prs) is False


def test_no_pr_is_not_done() -> None:
    assert fs.is_verifiably_done(42, []) is False


def test_propose_closures_emits_a_proposal_for_a_done_card() -> None:
    cards = [card(42, status="In Review")]
    prs = [pr(10, merged=True, closes={42}, dev_link="https://x/pull/10")]
    proposals = fs.propose_closures(cards, prs)
    assert [p.issue_number for p in proposals] == [42]


def test_closure_proposal_dev_link_is_built_from_repo_and_number() -> None:
    # B2: the dev_link is constructed from the trusted repo + numeric PR number,
    # NEVER carried verbatim from the PR's raw ref fragment (which could carry an
    # id). With a repo it is the canonical public PR URL.
    cards = [card(42, status="In Review")]
    prs = [pr(10, merged=True, closes={42}, dev_link="ignored/raw/ref")]
    proposal = fs.propose_closures(cards, prs, repo="o/r")[0]
    assert proposal.pr_number == 10
    assert proposal.dev_link == "https://github.com/o/r/pull/10"


def test_closure_proposal_dev_link_without_repo_is_numeric_only() -> None:
    # B2: no repo -> a numeric `PR #N` that cannot leak a local id, never the
    # PR's raw dev_link.
    cards = [card(42, status="In Review")]
    prs = [pr(10, merged=True, closes={42}, dev_link="work/01JXABCDEFGHJKMN")]
    proposal = fs.propose_closures(cards, prs)[0]
    assert proposal.dev_link == "PR #10"


def test_propose_closures_skips_an_already_closed_card() -> None:
    # A card already in Done is not re-proposed — the proposal is idempotent.
    cards = [card(42, status="Done")]
    prs = [pr(10, merged=True, closes={42})]
    assert fs.propose_closures(cards, prs) == []


def test_propose_closures_never_proposes_on_staleness() -> None:
    # An old, untouched open card with NO merged-closes PR is never proposed for
    # closure — staleness is a surfacing signal, not closure evidence.
    cards = [card(42, status="In Progress", age_days=120)]
    assert fs.propose_closures(cards, []) == []


# ================================================================ C2: file unfiled
def test_branch_without_issue_ref_is_unfiled_at_inbox() -> None:
    work = session(edges=[], signals=[git("branch")])
    proposal = fs.detect_unfiled_work(work)
    assert proposal is not None
    assert proposal.funnel_stage == "Inbox"


def test_commits_without_issue_ref_file_at_in_progress() -> None:
    work = session(edges=[], signals=[git("commit")])
    proposal = fs.detect_unfiled_work(work)
    assert proposal is not None
    assert proposal.funnel_stage == "In Progress"


def test_pr_without_issue_ref_files_at_in_review() -> None:
    work = session(edges=[], signals=[git("pr")])
    proposal = fs.detect_unfiled_work(work)
    assert proposal is not None
    assert proposal.funnel_stage == "In Review"


def test_the_most_advanced_signal_sets_the_stage() -> None:
    # A worktree with a branch AND an open PR (both unfiled) lands at In Review.
    work = session(edges=[], signals=[git("branch"), git("pr")])
    proposal = fs.detect_unfiled_work(work)
    assert proposal is not None
    assert proposal.funnel_stage == "In Review"


def test_work_carrying_an_issue_ref_is_not_unfiled() -> None:
    # mm-change requires #N on branches/PRs; a signal that carries one is filed.
    work = session(edges=[edge(42)], signals=[git("branch", issues={42})])
    assert fs.detect_unfiled_work(work) is None


def test_no_git_signals_means_nothing_to_file() -> None:
    assert fs.detect_unfiled_work(session(edges=[], signals=[])) is None


def test_file_proposal_delegates_to_managing_backlog() -> None:
    proposal = fs.detect_unfiled_work(session(edges=[], signals=[git("commit")]))
    assert proposal is not None
    assert proposal.delegate == "/managing-backlog"


# ========================================================= C3: eligibility guard
def test_a_landed_session_is_archive_eligible() -> None:
    # Every mapped issue is closed by a merged PR -> session-wide complete.
    result = eligibility([edge(42, "pr")], {42: card(42, "In Review")}, frozenset({42}))
    assert result.eligible is True
    assert result.blocking_issues == []
    assert result.needs_human is False


def test_an_active_corroborated_edge_blocks_archive() -> None:
    # A still-In-Progress issue with a PR/branch edge, not landed, is live work.
    result = eligibility([edge(7, "branch")], {7: card(7, "In Progress")}, frozenset())
    assert result.eligible is False
    assert result.blocking_issues == [7]


def test_an_in_review_unlanded_corroborated_edge_blocks() -> None:
    result = eligibility([edge(7, "pr")], {7: card(7, "In Review")}, frozenset())
    assert result.eligible is False


def test_a_title_only_active_edge_is_needs_human_not_blocking() -> None:
    # M3: the spurious `smell#2` title false-positive (comms.md caveat) is a
    # title-only edge to an active card. It is NOT blocking (GitHub stays the
    # truth), but it can no longer clear a session-wide-complete verdict either —
    # it routes to needs_human (eligible False), never to a silent archive.
    result = eligibility([edge(2, "title")], {2: card(2, "In Progress")}, frozenset())
    assert result.eligible is False
    assert result.needs_human is True
    assert result.blocking_issues == []
    assert result.provisional_active == [2]


def test_a_parked_ticketed_issue_does_not_block() -> None:
    # An Inbox/parked mapped issue is captured on the board (ticketed) and the
    # runner is not mid-execution on it, so it does not block the archive.
    result = eligibility([edge(9, "steward-seed")], {9: card(9, "Inbox")}, frozenset())
    assert result.eligible is True


def test_unfiled_work_blocks_archive() -> None:
    # File-before-archive: pending unfiled work makes the session ineligible.
    result = eligibility(
        [edge(42, "pr")], {42: card(42, "Done")}, frozenset({42}), has_unfiled_work=True
    )
    assert result.eligible is False


def test_title_only_done_claim_is_needs_human_not_eligible() -> None:
    # M2/M3: a card that merely LOOKS done via a title-only edge, with no merged
    # PR, is NOT landed AND carries no trusted evidence — it must route to
    # needs_human, never be silently archived on a phantom title claim.
    result = eligibility([edge(5, "title")], {5: card(5, "In Progress")}, frozenset())
    assert result.eligible is False
    assert result.needs_human is True


# ===================================================== C3: finish orchestration
def test_plan_finish_reconciles_closures() -> None:
    work = session(edges=[edge(42, "pr")], signals=[git("pr", issues={42})])
    cards = {42: card(42, status="In Review")}
    prs = [pr(10, merged=True, closes={42}, dev_link="https://x/pull/10")]
    plan = fs.plan_finish(work, cards, prs, session_is_live=False)
    assert [c.issue_number for c in plan.closures] == [42]


def test_plan_finish_files_unfiled_work_before_eligibility() -> None:
    # A branch with no #N is unfiled; the plan files it AND is not eligible until
    # it is filed (file-before-archive is load-bearing).
    work = session(edges=[], signals=[git("branch")])
    plan = fs.plan_finish(work, {}, [], session_is_live=False)
    assert plan.file_ticket is not None
    assert plan.eligibility.eligible is False


def test_plan_finish_eligible_when_landed_and_nothing_unfiled() -> None:
    work = session(edges=[edge(42, "pr")], signals=[git("pr", issues={42})])
    cards = {42: card(42, status="In Review")}
    prs = [pr(10, merged=True, closes={42})]
    plan = fs.plan_finish(work, cards, prs, session_is_live=False)
    assert plan.file_ticket is None
    assert plan.eligibility.eligible is True


# ------------------------------------------------- the archive I/O seam + apply
class SpyArchiveWriter:
    """A test double for the one I/O seam: records archive calls, writes nothing."""

    def __init__(self) -> None:
        self.archived: list[str] = []

    def archive(self, conversation_id: str) -> None:
        self.archived.append(conversation_id)


def _eligible_plan() -> fs.FinishPlan:
    work = session(edges=[edge(42, "pr")], signals=[git("pr", issues={42})])
    cards = {42: card(42, status="In Review")}
    prs = [pr(10, merged=True, closes={42})]
    return fs.plan_finish(work, cards, prs, session_is_live=False)


def test_apply_finish_propose_mode_makes_zero_archive_calls() -> None:
    writer = SpyArchiveWriter()
    # default propose_mode=True
    report = fs.apply_finish(_eligible_plan(), writer, session_is_live=False)
    assert report.archived is False
    assert writer.archived == []


def test_apply_finish_accept_archives_an_eligible_session_once() -> None:
    writer = SpyArchiveWriter()
    report = fs.apply_finish(
        _eligible_plan(), writer, propose_mode=False, session_is_live=False
    )
    assert report.archived is True
    assert writer.archived == ["conv-1"]


def test_apply_finish_never_archives_an_ineligible_session_even_on_accept() -> None:
    # The guard is absolute: an accept cannot archive a session still owning
    # active work — the blockers must be resolved first.
    work = session(edges=[edge(7, "branch")], signals=[])
    cards = {7: card(7, status="In Progress")}
    plan = fs.plan_finish(work, cards, [], session_is_live=False)
    assert plan.eligibility.eligible is False
    writer = SpyArchiveWriter()
    report = fs.apply_finish(
        plan, writer, propose_mode=False, session_is_live=False
    )
    assert report.archived is False
    assert writer.archived == []


def test_apply_finish_falsy_but_not_false_propose_mode_is_not_an_accept() -> None:
    # Mirror escalate.apply: only `propose_mode is False` is an accept, so None
    # (a falsy-but-not-False value) never enacts the archive.
    writer = SpyArchiveWriter()
    report = fs.apply_finish(
        _eligible_plan(), writer, propose_mode=None, session_is_live=False
    )
    assert report.archived is False
    assert writer.archived == []


# =============================================== B1: absent card is UNKNOWN state
def test_absent_card_for_a_trusted_edge_blocks_not_safe() -> None:
    # B1: a trusted (branch) edge to #7 whose card is MISSING from the board
    # snapshot (an open issue with a branch not yet on the board, or a scoped /
    # stale read) is UNKNOWN state — NOT evidence of parking/ticketing. It must
    # block, never be lumped in with "parked/ticketed = safe".
    result = eligibility([edge(7, "branch")], {}, frozenset())
    assert result.eligible is False
    assert result.blocking_issues == [7]
    # The session-wide-complete reason must never be emitted with no board
    # evidence of parking.
    assert "landed or ticketed" not in result.reason


def test_absent_card_for_a_title_edge_is_provisional_not_blocking() -> None:
    # B1 complement: a title-only edge to an absent card is low-confidence, so it
    # is surfaced (provisional / needs_human) but never blocks.
    result = eligibility([edge(2, "title")], {}, frozenset())
    assert result.blocking_issues == []
    assert result.provisional_active == [2]
    assert result.needs_human is True


def test_absent_card_for_a_landed_trusted_edge_is_still_safe() -> None:
    # An absent card whose work landed (merged PR) is corroborated as done and
    # never blocks — the absent-card guard only fires for UNLANDED issues.
    result = eligibility([edge(7, "branch")], {}, frozenset({7}))
    assert result.eligible is True


def test_absent_card_live_trusted_work_is_never_archived_on_accept() -> None:
    # B1 end-to-end: a session owning a live trusted branch on #7 that is absent
    # from the board snapshot must not be archived even on a human accept — the
    # guard blocks and ZERO writer calls are made. The git signal carries #7, so
    # the work is filed (not unfiled); the only reason for ineligibility is #7.
    work = session(edges=[edge(7, "branch")], signals=[git("branch", issues={7})])
    plan = fs.plan_finish(work, {}, [], session_is_live=False)
    assert plan.file_ticket is None
    assert plan.eligibility.eligible is False
    assert plan.eligibility.blocking_issues == [7]
    writer = SpyArchiveWriter()
    report = fs.apply_finish(
        plan, writer, propose_mode=False, session_is_live=False
    )
    assert report.archived is False
    assert writer.archived == []


# =============================================== B1: card present, unknown status
def test_present_card_with_no_status_is_unknown_not_parked() -> None:
    # B1 sibling (FS-1): a card PRESENT with status None (a freshly-added Projects
    # v2 item) must not take the fail-open parked path — a trusted edge to it is
    # UNKNOWN/active and blocks. Same for "", an unrecognised column, case/space
    # variants: only the exact PARKED_STAGES allowlist is safe.
    for status in (None, "", "in progress", "In Progress ", "Doing", "Blocked"):
        result = eligibility([edge(7, "branch")], {7: card(7, status)}, frozenset())
        assert result.eligible is False, status
        assert result.blocking_issues == [7], status
        assert "landed or ticketed" not in result.reason, status


def test_present_card_with_no_status_live_edge_is_never_archived() -> None:
    # FS-1 end-to-end: a no-status card with a trusted branch edge, unlanded, is
    # not archived on accept.
    work = session(
        edges=[edge(7, "branch")], signals=[git("branch", issues={7})]
    )
    plan = fs.plan_finish(work, {7: card(7, None)}, [], session_is_live=False)
    assert plan.eligibility.eligible is False
    writer = SpyArchiveWriter()
    report = fs.apply_finish(
        plan, writer, propose_mode=False, session_is_live=False
    )
    assert report.archived is False
    assert writer.archived == []


# ============================================= M1: session liveness gates archive
def test_a_live_session_is_never_eligible_even_when_cards_look_parked() -> None:
    # M1: board status is unreliable in the normal window before the PROPOSE move
    # to In Progress is accepted. A LIVE session (recent activity) working a card
    # still at Ready for Execution must NEVER be archived — a live runner.
    result = eligibility(
        [edge(8, "branch")], {8: card(8, "Ready for Execution")}, frozenset(),
        session_is_live=True,
    )
    assert result.eligible is False


def test_unknown_liveness_is_not_read_as_not_live() -> None:
    # B2 (FS-2b): only `session_is_live is False` may pass. None / 0 / "" / []
    # (unknown liveness) force ineligible — the archive gate fails closed.
    for value in (None, 0, "", []):
        result = fs.archive_eligibility(
            [edge(8, "branch")],
            {8: card(8, "Ready for Execution")},
            frozenset(),
            has_unfiled_work=False,
            session_is_live=value,  # type: ignore[arg-type]
        )
        assert result.eligible is False, value


def test_a_dormant_session_with_everything_landed_stays_eligible() -> None:
    # The complement: liveness only ever gates. A dormant session whose mapped
    # issues all landed is still session-wide complete and eligible.
    result = eligibility(
        [edge(42, "pr")], {42: card(42, "In Review")}, frozenset({42}),
        session_is_live=False,
    )
    assert result.eligible is True


def test_plan_finish_threads_session_liveness_into_the_guard() -> None:
    # M1 end-to-end: a live session working a Ready-for-Execution card is not
    # eligible and is never archived on accept, no matter the card's stage.
    work = session(edges=[edge(8, "branch")], signals=[git("branch", issues={8})])
    cards = {8: card(8, status="Ready for Execution")}
    plan = fs.plan_finish(work, cards, [], session_is_live=True)
    assert plan.eligibility.eligible is False
    writer = SpyArchiveWriter()
    report = fs.apply_finish(plan, writer, propose_mode=False, session_is_live=True)
    assert report.archived is False
    assert writer.archived == []


# ----------------- B1: the per-session liveness helper (MISSING-MEANS-LIVE)
def test_is_session_live_missing_row_is_live() -> None:
    # Polarity opposite to the stall signal: an absent row (truncated gather)
    # cannot be proven dormant, so it is LIVE (not archivable).
    assert fs.is_session_live(None, NOW) is True


def test_is_session_live_missing_activity_is_live() -> None:
    assert fs.is_session_live({"status": "running"}, NOW) is True


def test_is_session_live_recent_activity_is_live() -> None:
    row = {"last_activity_at": NOW - timedelta(minutes=2)}
    assert fs.is_session_live(row, NOW) is True


def test_is_session_live_old_activity_is_not_live() -> None:
    row = {"last_activity_at": NOW - timedelta(days=5)}
    assert fs.is_session_live(row, NOW) is False


def test_apply_finish_re_asserts_liveness_at_enactment() -> None:
    # B1: even a plan that was eligible at plan time is NOT archived if a fresh
    # liveness read at accept says the session went live (stale-plan accept).
    plan = _eligible_plan()
    assert plan.eligibility.eligible is True
    writer = SpyArchiveWriter()
    report = fs.apply_finish(
        plan, writer, propose_mode=False, session_is_live=True
    )
    assert report.archived is False
    assert writer.archived == []


# ================================= M2: current git evidence enters the guard
def test_git_signal_issue_is_reconciled_into_the_guard() -> None:
    # M2: with NO mapped edge but a branch signal referencing #7 on an In-Progress
    # card, plan_finish must reconcile the raw git signal as trusted active work —
    # it blocks the archive rather than being ignored.
    work = session(edges=[], signals=[git("branch", issues={7})])
    plan = fs.plan_finish(work, {7: card(7, "In Progress")}, [], session_is_live=False)
    assert plan.eligibility.eligible is False
    assert plan.eligibility.blocking_issues == [7]


# ================================= M3: zero trusted evidence => needs_human
def test_zero_evidence_session_is_needs_human_not_complete() -> None:
    # M3 (FS-4): a session with no edges and no git signals cannot be declared
    # "session-wide complete" — that would be vacuous truth. It is surfaced.
    plan = fs.plan_finish(
        session(edges=[], signals=[]), {}, [], session_is_live=False
    )
    assert plan.eligibility.eligible is False
    assert plan.eligibility.needs_human is True
    assert "landed or ticketed" not in plan.eligibility.reason


def test_title_only_absent_card_is_needs_human_not_archived() -> None:
    # M3 (FS-5): a title-only edge to an absent card is provisional -> needs_human,
    # never archived, and the reason does not falsely claim completion.
    work = session(edges=[edge(45, "title")], signals=[])
    plan = fs.plan_finish(work, {}, [], session_is_live=False)
    assert plan.eligibility.needs_human is True
    assert plan.eligibility.eligible is False
    writer = SpyArchiveWriter()
    report = fs.apply_finish(plan, writer, propose_mode=False, session_is_live=False)
    assert report.archived is False


# ============================= M4: reopened issue not landed by a historical merge
def test_reopened_in_progress_issue_with_historical_merge_blocks() -> None:
    # M4 (FS-3): issue #7 reopened (card back at In Progress), an earlier merged
    # PR #50 `Closes #7`, this session's open follow-up PR #77. The historical
    # merge must NOT count as landed, and no closure is proposed for the reopen.
    prs = [
        pr(50, merged=True, closes={7}, dev_link="pull/50"),
        pr(77, merged=False, closes={7}, dev_link="pull/77"),
    ]
    work = session(edges=[edge(7, "pr")], signals=[git("pr", issues={7})])
    plan = fs.plan_finish(work, {7: card(7, "In Progress")}, prs, session_is_live=False)
    assert plan.eligibility.eligible is False
    assert plan.eligibility.blocking_issues == [7]
    assert plan.closures == []  # no closure proposed for the reopened issue
    writer = SpyArchiveWriter()
    report = fs.apply_finish(plan, writer, propose_mode=False, session_is_live=False)
    assert report.archived is False


def test_landed_in_review_card_with_merged_closer_is_still_eligible() -> None:
    # The complement: a card legitimately settled at In Review with a merged
    # closer is landed and eligible (the merge did settle the work).
    result = eligibility([edge(7, "pr")], {7: card(7, "In Review")}, frozenset({7}))
    assert result.eligible is True


# ================================= M8: detect_unfiled_work is per worktree
def test_conforming_landed_session_is_not_flagged_unfiled() -> None:
    # M8 (FS-6): a fully-landed PR-linked session whose branch name carries no
    # `#N` (mm-change branches are `<type>/<slug>`) must NOT be flagged for a
    # duplicate ticket — the worktree is filed because its PR signal carries #132.
    signals = [
        fs.GitSignal(workspace="/w", issue_numbers=frozenset(), kind="branch"),
        fs.GitSignal(workspace="/w", issue_numbers=frozenset(), kind="commit"),
        fs.GitSignal(workspace="/w", issue_numbers=frozenset({132}), kind="pr"),
    ]
    work = session(edges=[edge(132, "pr")], signals=signals)
    assert fs.detect_unfiled_work(work) is None


def test_second_worktree_unfiled_is_still_flagged() -> None:
    # Per-worktree: a filed worktree does not mask a genuinely-unfiled second one.
    signals = [
        fs.GitSignal(workspace="/w1", issue_numbers=frozenset({9}), kind="pr"),
        fs.GitSignal(workspace="/w2", issue_numbers=frozenset(), kind="commit"),
    ]
    proposal = fs.detect_unfiled_work(session(edges=[], signals=signals))
    assert proposal is not None
    assert proposal.funnel_stage == "In Progress"


# =========================== B2: FileTicketProposal carries no conversation_id/path
def test_file_ticket_payload_carries_no_local_id_or_path() -> None:
    # B2 (FS-8): the payload bound for a PUBLIC ticket must not carry the local
    # conversation_id nor the absolute workspace path.
    work = fs.SessionWork(
        conversation_id="788f758326084992b854cef5ce79f313",
        edges=[],
        git_signals=[
            fs.GitSignal(
                workspace="/Users/trippwickersham/Code/magic-tools-worktrees/worktree-d7947914",
                issue_numbers=frozenset(),
                kind="commit",
            )
        ],
    )
    proposal = fs.detect_unfiled_work(work)
    assert proposal is not None
    dump = proposal.model_dump()
    assert "conversation_id" not in dump
    assert "788f758326084992b854cef5ce79f313" not in proposal.model_dump_json()
    assert "/Users/" not in proposal.evidence
    assert "worktree-d7947914" not in proposal.evidence


# =========================== M9: eligibility bound to an immutable session identity
def test_finish_plan_is_frozen() -> None:
    # M9: the plan's identity cannot be mutated after an approval is taken.
    plan = _eligible_plan()
    with pytest.raises(ValidationError):  # pydantic frozen model
        plan.conversation_id = "OTHER"  # type: ignore[misc]


def test_transplanted_eligibility_does_not_archive_another_session() -> None:
    # M9: an eligibility computed for session A, carried on a plan whose
    # conversation_id is B, must NOT archive B — the identities must match.
    good = _eligible_plan()  # conversation_id == "conv-1"
    forged = fs.FinishPlan(
        conversation_id="OTHER-SESSION",
        closures=[],
        file_ticket=None,
        eligibility=good.eligibility,  # carries conversation_id == "conv-1"
    )
    writer = SpyArchiveWriter()
    report = fs.apply_finish(
        forged, writer, propose_mode=False, session_is_live=False
    )
    assert report.archived is False
    assert writer.archived == []


# ================================= M5/M7: trusted source is an allowlist, normalised
@pytest.mark.parametrize("bad_source", ["Title", "title ", "", "llm-guess"])
def test_malformed_source_is_not_trusted(bad_source: str) -> None:
    # M5/M7: the trusted test is an allowlist, normalised — a malformed/unknown
    # source is NOT trusted, so an active edge with it is provisional (surfaced),
    # never a blocking "trusted" edge nor trusted evidence of completion.
    result = eligibility(
        [fs.Edge(conversation_id="conv-1", issue_number=3, source=bad_source)],
        {3: card(3, "In Progress")},
        frozenset(),
    )
    assert result.blocking_issues == []
    assert result.needs_human is True


def test_normalised_trusted_source_still_counts() -> None:
    # Canonical trusted sources count regardless of surrounding whitespace/case.
    result = eligibility(
        [fs.Edge(conversation_id="conv-1", issue_number=3, source=" PR ")],
        {3: card(3, "In Progress")},
        frozenset(),
    )
    assert result.blocking_issues == [3]
