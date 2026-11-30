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
Offline, deterministic tests for the escalate valve (B1 propose, B2 apply).

The whole phase is offline-testable because the one I/O seam is an injectable
`EscalationWriter` (Protocol); tests inject a stateful fake/spy. No network, no
`gh`, no board.

Proves THE decide/act split:
  - B1 is PURE: the proposal carries the native PR/branch dev-link and NEVER a
    `conversation_id` or any local session id (string-assert it never appears);
    a card whose ticket already holds a steward escalation comment -> `None`
    (no re-escalation).
  - B2 is a thin apply-step: propose-mode (default) makes ZERO writer calls
    (the spy asserts call-count 0); accepted-mode enacts idempotently (a second
    apply of the same batch writes nothing); the assignee is PROPOSED in
    propose-mode, never an enacted write (assigning a person is human-gated).

Usage:
    uv run --with pytest --with pydantic \
        pytest .claude/skills/mm-steward-dev-flow/scripts/test_escalate.py

Maintenance:
    uvx ruff check test_escalate.py
    uvx ruff format test_escalate.py
"""

from __future__ import annotations

from typing import Any

import escalate as esc
import governor as gov

# A local-only identifier that must NEVER leak into a public ticket comment.
CONVERSATION_ID = "01JX-omnigent-conversation-7f3a9c2b-local"

# --------------------------------------------------------------------- fixtures


def card(
    number: int,
    status: str,
    *,
    labels: list[str] | None = None,
    assignees: list[str] | None = None,
    linked_pr: int | None = None,
    linked_branch: str | None = None,
    repo: str | None = "trippersham/make-magic",
    node: str | None = None,
) -> dict[str, Any]:
    """A board row in `board_read.normalize_board` shape (B1's pure input)."""
    return {
        "issue_number": number,
        "item_node_id": node or f"ITEM_{number}",
        "repo": repo,
        "status": status,
        "labels": labels or [],
        "assignees": assignees or [],
        "linked_pr": linked_pr,
        "linked_branch": linked_branch,
    }


def escalate_decision(target: dict[str, Any]) -> gov.Decision:
    return gov.Decision(
        action=gov.Action.ESCALATE, target=target, bottleneck="In Progress"
    )


class FakeWriter:
    """A stateful spy implementing the `EscalationWriter` Protocol.

    Records EVERY call (`total_calls`) so a propose-mode run can be proven to
    make zero of them, and separates write calls from reads so idempotency is
    visible (a re-apply writes nothing). It also behaves like a real ticket:
    writes land in `comments`/`labels`/`assignees`, so a second apply reads the
    marker/label back and dedups.
    """

    def __init__(
        self,
        *,
        comments: list[str] | None = None,
        labels: list[str] | None = None,
        assignees: list[str] | None = None,
    ) -> None:
        self.comments = list(comments or [])
        self.labels = list(labels or [])
        self.assignees = list(assignees or [])
        self.write_calls: list[tuple[str, int, str]] = []
        self.read_calls: list[tuple[str, int]] = []

    @property
    def total_calls(self) -> int:
        return len(self.write_calls) + len(self.read_calls)

    def get_comments(self, issue_number: int) -> list[str]:
        self.read_calls.append(("get_comments", issue_number))
        return list(self.comments)

    def get_labels(self, issue_number: int) -> list[str]:
        self.read_calls.append(("get_labels", issue_number))
        return list(self.labels)

    def get_assignees(self, issue_number: int) -> list[str]:
        self.read_calls.append(("get_assignees", issue_number))
        return list(self.assignees)

    def add_comment(self, issue_number: int, body: str) -> None:
        self.write_calls.append(("add_comment", issue_number, body))
        self.comments.append(body)

    def add_label(self, issue_number: int, label: str) -> None:
        self.write_calls.append(("add_label", issue_number, label))
        self.labels.append(label)

    def set_assignee(self, issue_number: int, assignee: str) -> None:
        self.write_calls.append(("set_assignee", issue_number, assignee))
        self.assignees.append(assignee)


# ============================================================ B1: propose (PURE)


def test_proposal_carries_native_pr_dev_link() -> None:
    c = card(42, "In Progress", linked_pr=57, node="P1")
    proposal = esc.build_escalation(c, escalate_decision(c), existing_comments=[])
    assert proposal is not None
    assert "https://github.com/trippersham/make-magic/pull/57" in proposal.comment


def test_proposal_falls_back_to_branch_when_no_pr() -> None:
    c = card(42, "In Progress", linked_branch="feat/mm-steward-governor", node="P1")
    proposal = esc.build_escalation(c, escalate_decision(c), existing_comments=[])
    assert proposal is not None
    # No PR -> the native branch dev-link (or at least the branch name) is the
    # public way back into the work.
    assert "feat/mm-steward-governor" in proposal.comment


def test_proposal_never_contains_conversation_id() -> None:
    # The card carries a local-only conversation_id; it MUST NOT leak into the
    # public ticket comment (or anywhere in the serialized proposal).
    c = card(42, "In Progress", linked_pr=57, node="P1")
    c["conversation_id"] = CONVERSATION_ID
    proposal = esc.build_escalation(c, escalate_decision(c), existing_comments=[])
    assert proposal is not None
    assert CONVERSATION_ID not in proposal.comment
    assert CONVERSATION_ID not in proposal.model_dump_json()


def test_no_reescalation_when_marker_already_present() -> None:
    c = card(42, "In Progress", linked_pr=57, node="P1")
    prior = f"earlier escalation\n{esc.ESCALATION_MARKER}\n"
    proposal = esc.build_escalation(
        c, escalate_decision(c), existing_comments=["unrelated chatter", prior]
    )
    assert proposal is None  # escalate once; never append a second comment


def test_proposal_proposes_assignee_but_builds_no_write() -> None:
    # The decision-owner is PROPOSED (the card's current assignee by default);
    # B1 is pure, so there is nothing enacted here at all.
    c = card(42, "In Progress", assignees=["alice"], linked_pr=57, node="P1")
    proposal = esc.build_escalation(c, escalate_decision(c), existing_comments=[])
    assert proposal is not None
    assert proposal.assignee == "alice"
    assert proposal.add_label == "stalled"


def test_proposal_labels_gated_card_needs_decision() -> None:
    # A card parked at a gate (blocked/needs-info) needs a human DECISION, not a
    # stall nudge -> the state-naming label is `needs-decision`.
    c = card(42, "In Progress", labels=["blocked"], linked_pr=57, node="P1")
    proposal = esc.build_escalation(c, escalate_decision(c), existing_comments=[])
    assert proposal is not None
    assert proposal.add_label == "needs-decision"


def test_build_escalation_none_for_non_escalate_decision() -> None:
    c = card(42, "In Progress", linked_pr=57, node="P1")
    hold = gov.Decision(action=gov.Action.HOLD, bottleneck="In Progress")
    assert esc.build_escalation(c, hold, existing_comments=[]) is None


# ========================================================= B2: apply (thin/idem)


def test_dry_run_makes_zero_writer_calls() -> None:
    c = card(42, "In Progress", assignees=["alice"], linked_pr=57, node="P1")
    proposal = esc.build_escalation(c, escalate_decision(c), existing_comments=[])
    assert proposal is not None
    spy = FakeWriter()
    report = esc.apply([proposal], spy, propose_mode=True)
    # THE proof: propose-mode touches the writer not at all (no reads, no writes).
    assert spy.total_calls == 0
    assert report.enacted == []
    # It still returns a plan of what it WOULD do, including the assignee.
    kinds = {w.kind for w in report.planned}
    assert kinds == {"label", "assignee", "comment"}


def test_dry_run_is_the_default_mode() -> None:
    c = card(42, "In Progress", linked_pr=57, node="P1")
    proposal = esc.build_escalation(c, escalate_decision(c), existing_comments=[])
    assert proposal is not None
    spy = FakeWriter()
    report = esc.apply([proposal], spy)  # propose_mode defaults ON
    assert report.propose_mode is True
    assert spy.total_calls == 0


def test_apply_enacts_label_and_one_comment_when_accepted() -> None:
    c = card(42, "In Progress", linked_pr=57, node="P1")
    proposal = esc.build_escalation(c, escalate_decision(c), existing_comments=[])
    assert proposal is not None
    spy = FakeWriter()
    report = esc.apply([proposal], spy, propose_mode=False)
    assert spy.comments == [proposal.comment]  # exactly one comment
    assert spy.labels == ["stalled"]
    enacted_kinds = sorted(w.kind for w in report.enacted)
    assert enacted_kinds == ["comment", "label"]


def test_apply_is_idempotent_second_run_is_noop() -> None:
    c = card(42, "In Progress", linked_pr=57, node="P1")
    proposal = esc.build_escalation(c, escalate_decision(c), existing_comments=[])
    assert proposal is not None
    spy = FakeWriter()

    esc.apply([proposal], spy, propose_mode=False)
    writes_after_first = len(spy.write_calls)

    report2 = esc.apply([proposal], spy, propose_mode=False)
    # Second run writes NOTHING: the marker + label are read back and dedup.
    assert len(spy.write_calls) == writes_after_first
    assert report2.enacted == []
    assert len(spy.comments) == 1  # no duplicate comment
    assert spy.labels == ["stalled"]  # no duplicate label


def test_apply_dedups_comment_against_preexisting_marker() -> None:
    # The marker is already on the ticket (e.g. a prior accepted run); even a
    # first apply here posts no second comment.
    c = card(42, "In Progress", linked_pr=57, node="P1")
    proposal = esc.build_escalation(c, escalate_decision(c), existing_comments=[])
    assert proposal is not None
    spy = FakeWriter(comments=[f"old\n{esc.ESCALATION_MARKER}"])
    esc.apply([proposal], spy, propose_mode=False)
    assert len(spy.comments) == 1  # unchanged; no duplicate escalation comment


def test_assignee_is_proposed_not_autoset_in_propose_mode() -> None:
    # Assigning a person is human-gated: in propose-mode the assignee is part of
    # the plan, never an enacted write.
    c = card(42, "In Progress", assignees=["alice"], linked_pr=57, node="P1")
    proposal = esc.build_escalation(c, escalate_decision(c), existing_comments=[])
    assert proposal is not None
    spy = FakeWriter()
    report = esc.apply([proposal], spy, propose_mode=True)
    assert ("set_assignee", 42, "alice") not in spy.write_calls
    assert spy.write_calls == []
    assigns = [w for w in report.planned if w.kind == "assignee"]
    assert [w.value for w in assigns] == ["alice"]


def test_apply_sets_assignee_once_when_accepted_then_idempotent() -> None:
    c = card(42, "In Progress", assignees=["alice"], linked_pr=57, node="P1")
    proposal = esc.build_escalation(c, escalate_decision(c), existing_comments=[])
    assert proposal is not None
    spy = FakeWriter()
    esc.apply([proposal], spy, propose_mode=False)
    assert spy.assignees == ["alice"]
    esc.apply([proposal], spy, propose_mode=False)
    assert spy.assignees == ["alice"]  # not re-added


# ===================================== M2: the §8 assignee gate (human-gated)


def test_reaffirming_current_assignee_is_noop() -> None:
    # M2a — the proposed assignee is the one already on the ticket: there is
    # nothing to change, so even an accepted apply writes no assignee.
    c = card(42, "In Progress", assignees=["alice"], linked_pr=57, node="P1")
    proposal = esc.build_escalation(c, escalate_decision(c), existing_comments=[])
    assert proposal is not None
    assert proposal.assignee == "alice"
    spy = FakeWriter(assignees=["alice"])  # already assigned to alice
    report = esc.apply([proposal], spy, propose_mode=False)
    assert ("set_assignee", 42, "alice") not in spy.write_calls
    assert spy.assignees == ["alice"]  # unchanged
    assert any(w.kind == "assignee" for w in report.skipped)  # recorded as a no-op


def test_changed_assignee_enacts_only_on_human_accept() -> None:
    # M2b — a CHANGED assignee (proposed != the one on the ticket) is enacted
    # when the human accepts the batch (propose_mode off): accepting IS the act.
    c = card(42, "In Progress", linked_pr=57, node="P1")
    proposal = esc.build_escalation(
        c, escalate_decision(c), existing_comments=[], owner="carol"
    )
    assert proposal is not None
    assert proposal.assignee == "carol"
    spy = FakeWriter(assignees=["bob"])  # a DIFFERENT person is on the ticket
    report = esc.apply([proposal], spy, propose_mode=False)
    assert ("set_assignee", 42, "carol") in spy.write_calls
    assert "carol" in spy.assignees
    assert any(w.kind == "assignee" for w in report.enacted)


def test_auto_graduation_cannot_set_changed_assignee_without_human_accept() -> None:
    # M2b — the STRUCTURAL guarantee: a future autonomy-graduation wiring cannot
    # bypass the human gate on assigning. Here a caller tries to graduate EVERY
    # action kind, assignee included, WITHOUT a human accept (propose_mode stays
    # on — nobody accepted the batch). The changed assignee is STILL NOT written,
    # even though the graduated label/comment ARE enacted.
    c = card(42, "In Progress", linked_pr=57, node="P1")
    proposal = esc.build_escalation(
        c, escalate_decision(c), existing_comments=[], owner="carol"
    )
    assert proposal is not None
    assert proposal.assignee == "carol"
    spy = FakeWriter(assignees=["bob"])
    report = esc.apply(
        [proposal],
        spy,
        propose_mode=True,
        auto_actions={"assignee", "label", "comment"},
    )
    # Assigning is structurally incapable of riding an auto-graduated batch.
    assert ("set_assignee", 42, "carol") not in spy.write_calls
    assert spy.assignees == ["bob"]  # unchanged
    assert not any(w.kind == "assignee" for w in report.enacted)
    # ... but the graduated label/comment DID enact (proves the seam strips only
    # the human-gated kind, not the whole batch).
    assert spy.labels == ["stalled"]
    assert len(spy.comments) == 1


def test_assign_cannot_be_auto_enacted_even_when_sole_graduated_kind() -> None:
    # M2b — even if a caller graduates ONLY assignee, nothing is written: assign
    # never graduates to auto; it requires the explicit human accept.
    c = card(42, "In Progress", linked_pr=57, node="P1")
    proposal = esc.build_escalation(
        c, escalate_decision(c), existing_comments=[], owner="carol"
    )
    assert proposal is not None
    spy = FakeWriter(assignees=["bob"])
    report = esc.apply([proposal], spy, propose_mode=True, auto_actions={"assignee"})
    assert spy.write_calls == []
    assert report.enacted == []


# ============================== m5: within-batch duplicate-proposal dedup


def test_apply_dedups_duplicate_proposals_for_same_issue() -> None:
    # m5 — defensive: normal flow emits <=1 proposal per card, but if two
    # proposals target the SAME issue with different labels, apply enacts only
    # the first and never adds a second label.
    c = card(42, "In Progress", linked_pr=57, node="P1")
    p1 = esc.build_escalation(c, escalate_decision(c), existing_comments=[])
    assert p1 is not None
    assert p1.add_label == "stalled"
    p2 = p1.model_copy(update={"add_label": "needs-decision"})
    spy = FakeWriter()
    report = esc.apply([p1, p2], spy, propose_mode=False)
    assert spy.labels == ["stalled"]  # only the first proposal's label
    assert ("add_label", 42, "needs-decision") not in spy.write_calls
    # The plan reflects the dedup too: one label write for the issue, not two.
    label_writes = [w for w in report.planned if w.kind == "label"]
    assert len(label_writes) == 1
