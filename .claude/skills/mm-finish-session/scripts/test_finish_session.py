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
  C2 — file unfiled WIP: a branch/commit/PR carrying no `#N` (which `mm-change`
  requires) is abandoned-unfiled work => a file-ticket proposal at the funnel
  stage the work reached; work that carries an issue ref is already filed.
  C3 — the archive eligibility guard (review M13) + the finish orchestration:
  only a session-WIDE-complete session (all mapped issues landed or ticketed,
  corroborated by PR/branch over title edges, no unfiled WIP) is eligible; an
  in-flight corroborated edge blocks; a spurious title-only edge is provisional,
  not blocking; propose-mode archives nothing; an ineligible session is never
  archived even on accept.

Usage:
    uv run --with pytest --with pydantic \
        pytest .claude/skills/mm-finish-session/scripts/test_finish_session.py

Maintenance:
    uvx ruff check test_finish_session.py
    uvx ruff format test_finish_session.py
"""

from __future__ import annotations

from typing import Any

import finish_session as fs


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
    kind: str, issues: set[int] | frozenset[int] = frozenset(), ws: str = "/repo"
) -> fs.GitSignal:
    return fs.GitSignal(workspace=ws, issue_numbers=frozenset(issues), kind=kind)


def session(
    *, conv: str = "conv-1", edges: list[fs.Edge], signals: list[fs.GitSignal]
) -> fs.SessionWork:
    return fs.SessionWork(conversation_id=conv, edges=edges, git_signals=signals)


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


def test_closure_proposal_carries_the_merged_pr_dev_link() -> None:
    cards = [card(42, status="In Review")]
    prs = [pr(10, merged=True, closes={42}, dev_link="https://x/pull/10")]
    proposal = fs.propose_closures(cards, prs)[0]
    assert proposal.pr_number == 10
    assert proposal.dev_link == "https://x/pull/10"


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
    edges = [edge(42, "pr")]
    cards = {42: card(42, status="In Review")}
    result = fs.archive_eligibility(
        edges, cards, frozenset({42}), has_unfiled_work=False
    )
    assert result.eligible is True
    assert result.blocking_issues == []


def test_an_active_corroborated_edge_blocks_archive() -> None:
    # A still-In-Progress issue with a PR/branch edge, not landed, is live work.
    edges = [edge(7, "branch")]
    cards = {7: card(7, status="In Progress")}
    result = fs.archive_eligibility(edges, cards, frozenset(), has_unfiled_work=False)
    assert result.eligible is False
    assert result.blocking_issues == [7]


def test_an_in_review_unlanded_corroborated_edge_blocks() -> None:
    edges = [edge(7, "pr")]
    cards = {7: card(7, status="In Review")}
    result = fs.archive_eligibility(edges, cards, frozenset(), has_unfiled_work=False)
    assert result.eligible is False


def test_a_title_only_active_edge_is_provisional_not_blocking() -> None:
    # The spurious `smell#2` title false-positive (comms.md caveat): a title-only
    # edge to an active card is provisional, surfaced, but never jams archive.
    edges = [edge(2, "title")]
    cards = {2: card(2, status="In Progress")}
    result = fs.archive_eligibility(edges, cards, frozenset(), has_unfiled_work=False)
    assert result.eligible is True
    assert result.blocking_issues == []
    assert result.provisional_active == [2]


def test_a_parked_ticketed_issue_does_not_block() -> None:
    # An Inbox/parked mapped issue is captured on the board (ticketed) and the
    # runner is not mid-execution on it, so it does not block the archive.
    edges = [edge(9, "steward-seed")]
    cards = {9: card(9, status="Inbox")}
    result = fs.archive_eligibility(edges, cards, frozenset(), has_unfiled_work=False)
    assert result.eligible is True


def test_unfiled_work_blocks_archive() -> None:
    # File-before-archive: pending unfiled work makes the session ineligible.
    edges = [edge(42, "pr")]
    cards = {42: card(42, status="Done")}
    result = fs.archive_eligibility(
        edges, cards, frozenset({42}), has_unfiled_work=True
    )
    assert result.eligible is False


def test_eligibility_prefers_pr_corroboration_over_a_title_done_claim() -> None:
    # A card that merely LOOKS done via a title-only edge, with no merged PR, is
    # not treated as landed; but a title edge never blocks, so a quiet Done-by-
    # title session stays eligible (GitHub remains the source of truth).
    edges = [edge(5, "title")]
    cards = {5: card(5, status="In Progress")}
    result = fs.archive_eligibility(edges, cards, frozenset(), has_unfiled_work=False)
    assert result.eligible is True


# ===================================================== C3: finish orchestration
def test_plan_finish_reconciles_closures() -> None:
    work = session(edges=[edge(42, "pr")], signals=[git("pr", issues={42})])
    cards = {42: card(42, status="In Review")}
    prs = [pr(10, merged=True, closes={42}, dev_link="https://x/pull/10")]
    plan = fs.plan_finish(work, cards, prs)
    assert [c.issue_number for c in plan.closures] == [42]


def test_plan_finish_files_unfiled_work_before_eligibility() -> None:
    # A branch with no #N is unfiled; the plan files it AND is not eligible until
    # it is filed (file-before-archive is load-bearing).
    work = session(edges=[], signals=[git("branch")])
    plan = fs.plan_finish(work, {}, [])
    assert plan.file_ticket is not None
    assert plan.eligibility.eligible is False


def test_plan_finish_eligible_when_landed_and_nothing_unfiled() -> None:
    work = session(edges=[edge(42, "pr")], signals=[git("pr", issues={42})])
    cards = {42: card(42, status="In Review")}
    prs = [pr(10, merged=True, closes={42})]
    plan = fs.plan_finish(work, cards, prs)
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
    return fs.plan_finish(work, cards, prs)


def test_apply_finish_propose_mode_makes_zero_archive_calls() -> None:
    writer = SpyArchiveWriter()
    report = fs.apply_finish(_eligible_plan(), writer)  # default propose_mode=True
    assert report.archived is False
    assert writer.archived == []


def test_apply_finish_accept_archives_an_eligible_session_once() -> None:
    writer = SpyArchiveWriter()
    report = fs.apply_finish(_eligible_plan(), writer, propose_mode=False)
    assert report.archived is True
    assert writer.archived == ["conv-1"]


def test_apply_finish_never_archives_an_ineligible_session_even_on_accept() -> None:
    # The guard is absolute: an accept cannot archive a session still owning
    # active work — the blockers must be resolved first.
    work = session(edges=[edge(7, "branch")], signals=[])
    cards = {7: card(7, status="In Progress")}
    plan = fs.plan_finish(work, cards, [])
    assert plan.eligibility.eligible is False
    writer = SpyArchiveWriter()
    report = fs.apply_finish(plan, writer, propose_mode=False)
    assert report.archived is False
    assert writer.archived == []


def test_apply_finish_falsy_but_not_false_propose_mode_is_not_an_accept() -> None:
    # Mirror escalate.apply: only `propose_mode is False` is an accept, so None
    # (a falsy-but-not-False value) never enacts the archive.
    writer = SpyArchiveWriter()
    report = fs.apply_finish(_eligible_plan(), writer, propose_mode=None)
    assert report.archived is False
    assert writer.archived == []
