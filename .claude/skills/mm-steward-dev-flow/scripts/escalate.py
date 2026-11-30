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
Backlog Steward — the escalate valve, built as a strict decide/act split
(design §6 escalate valve, §8 safety; plan #131 B1/B2).

THE constraint this module enforces is the decide/act split:

  B1 — propose (PURE). `build_escalation(card, decision, existing_comments)`
  turns an ESCALATE target into an `EscalationProposal` (or `None`). The comment
  carries the NATIVE PR/branch dev-link (or the branch name) — the public,
  durable way back into the work from a public GPL ticket. It MUST NEVER contain
  a `conversation_id` or any local session id: that binding is local-only
  (`mm-flow-sessions` references/comms.md) and both leaks a host-local
  identifier and resolves to nothing for anyone else. If the ticket already
  holds a steward escalation comment -> `None` (escalate once; never re-escalate
  by appending — rising pressure lives in the roll-up, not the thread).

  B2 — apply (thin, idempotent, I/O behind an injectable writer).
  `apply(proposals, writer, *, propose_mode)`. In propose-mode (the default) it
  emits a dry-run plan and makes ZERO writer calls. Accepted (propose_mode off),
  it enacts each proposal via the injected `EscalationWriter` idempotently: it
  reads existing comments/labels/assignees first and writes only what is
  missing, so re-running the same batch adds no duplicate comment, label, or
  assignee.

Staged autonomy (design §8): assigning a person is human-gated, INDEPENDENTLY of
autonomy graduation. Reaffirming the current assignee is a no-op; a *changed*
assignee is enacted only on the human's explicit batch-accept (propose_mode off)
— accepting the batch is the human act. The `assign` kind is in `NEVER_AUTO`, so
`apply` strips it from any `auto_actions` graduation set a later-phase caller
passes: a changed assignee is structurally incapable of riding an auto-graduated
batch. In propose-mode the assignee stays plan-only, never an enacted write.

The real `GhEscalationWriter` shells to `gh` and is the injectable seam — it is
NOT exercised by the unit tests (tests inject a stateful spy). Comment bodies go
to `gh` via stdin, never on the command line (repo safety contract).

Usage (library; import the pure builder + the apply-step):
    import escalate as esc
    proposal = esc.build_escalation(card, decision, existing_comments)
    report = esc.apply([proposal], esc.GhEscalationWriter("owner/repo"),
                       propose_mode=True)

Maintenance:
    uvx ruff format escalate.py
    uvx ruff check escalate.py

References:
    - PEP 723: https://peps.python.org/pep-0723/
    - design.md §6 (valves), §8 (safety / decide-act split, staged autonomy)
    - .claude/skills/mm-steward-dev-flow/references/escalating.md
    - governor.py (the sibling `Decision` type this consumes)
"""

from __future__ import annotations

import subprocess
from collections.abc import Collection
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

from governor import Action, Decision

BoardRow = dict[str, Any]

# A hidden HTML-comment marker stamped into every steward escalation comment.
# It is how B1's no-re-escalation guard and B2's idempotent apply both recognize
# "the steward already escalated this ticket" without parsing prose.
ESCALATION_MARKER = "<!-- mm-steward:escalation -->"

# Labels that name a card parked at a gate — it needs a human DECISION, not a
# stall nudge. Their presence routes the escalation to the `needs-decision`
# label instead of `stalled`.
_GATE_LABELS: frozenset[str] = frozenset({"blocked", "needs-info"})

LABEL_STALLED = "stalled"
LABEL_NEEDS_DECISION = "needs-decision"

WriteKind = Literal["label", "assignee", "comment"]

# Every write kind a proposal can represent.
ALL_KINDS: frozenset[WriteKind] = frozenset({"label", "assignee", "comment"})

# Kinds that NEVER graduate to autonomous enactment (design §8). Assigning a
# person is human-gated: a *changed* assignee is enacted only on the human's
# explicit batch-accept (propose_mode off), NEVER because an autonomy-graduation
# wiring put the action in its auto set. `apply` strips these from any
# `auto_actions` a caller passes, so `assign` is structurally incapable of
# riding an auto-graduated batch even if a future caller tries.
NEVER_AUTO: frozenset[WriteKind] = frozenset({"assignee"})


# --------------------------------------------------------------- B1: the proposal
class EscalationProposal(BaseModel):
    """One ticket's escalation, decided but not yet enacted (design §6).

    `add_label` names the state (`stalled`, or `needs-decision` for a gated
    card). `assignee` is the PROPOSED decision-owner (human-gated — only enacted
    on an accepted apply). `comment` is the single human-readable escalation
    note carrying the native PR/branch dev-link; it never carries a
    conversation_id.
    """

    model_config = ConfigDict(frozen=True)

    issue_number: int
    add_label: str
    assignee: str | None
    comment: str


def _dev_link(card: BoardRow) -> str:
    """The public, durable pointer back into the work (design §6; escalating.md).

    Prefer the native PR dev-link, then the branch (as a repo tree link, or the
    bare branch name when the repo is unknown), and NEVER a local session id.
    """
    repo = card.get("repo")
    linked_pr = card.get("linked_pr")
    linked_branch = card.get("linked_branch")
    if linked_pr is not None:
        if repo:
            return f"https://github.com/{repo}/pull/{linked_pr}"
        return f"PR #{linked_pr}"
    if linked_branch:
        if repo:
            return f"https://github.com/{repo}/tree/{linked_branch}"
        return f"branch `{linked_branch}`"
    return (
        "No linked PR or branch yet — the work has not started. "
        "Open one so there is a public way back into it."
    )


def _escalation_comment(card: BoardRow, label: str) -> str:
    """The single escalation comment body (plain language + dev-link + marker).

    Built only from board facts the public ticket may carry. It deliberately
    reads nothing that could be a local session id, so no `conversation_id` can
    leak into a public comment.
    """
    status = card.get("status")
    if label == LABEL_NEEDS_DECISION:
        waiting = f"parked at a gate in **{status}** and needs a human decision"
    else:
        waiting = (
            f"stalled past its service-level expectation in **{status}** "
            "and needs a human decision"
        )
    return (
        f"**Steward escalation** — this card has {waiting}.\n\n"
        f"Pick the work back up here: {_dev_link(card)}\n\n"
        "_The steward surfaces; it does not move the card. If this stays "
        "unresolved it rises in the next roll-ups, not as more comments here._\n"
        f"{ESCALATION_MARKER}"
    )


def _already_escalated(existing_comments: list[str]) -> bool:
    return any(ESCALATION_MARKER in (body or "") for body in existing_comments)


def build_escalation(
    card: BoardRow,
    decision: Decision,
    existing_comments: list[str],
    *,
    owner: str | None = None,
) -> EscalationProposal | None:
    """PURE: an ESCALATE target -> its proposal, or `None` (plan B1).

    `None` when the decision is not an ESCALATE, or when the ticket already
    holds a steward escalation comment (no re-escalation). The proposed
    `assignee` defaults to the card's current assignee (the owner already on it)
    unless `owner` overrides it; assigning is human-gated, so this is only ever a
    proposal here. No I/O: `existing_comments` is injected by the caller.
    """
    if decision.action != Action.ESCALATE.value:
        return None
    if _already_escalated(existing_comments):
        return None

    labels = card.get("labels") or []
    add_label = (
        LABEL_NEEDS_DECISION if _GATE_LABELS.intersection(labels) else LABEL_STALLED
    )
    assignees = card.get("assignees") or []
    assignee = owner if owner is not None else (assignees[0] if assignees else None)

    return EscalationProposal(
        issue_number=card["issue_number"],
        add_label=add_label,
        assignee=assignee,
        comment=_escalation_comment(card, add_label),
    )


# ------------------------------------------------------------- B2: the apply-step
class PlannedWrite(BaseModel):
    """One intended mutation — the unit of both the dry-run plan and the enacted
    record (so a propose-mode run shows exactly what an accepted run would do)."""

    model_config = ConfigDict(frozen=True)

    issue_number: int
    kind: WriteKind
    value: str


class AppliedReport(BaseModel):
    """The outcome of an `apply` batch.

    `planned` is every write the batch represents. In propose-mode nothing is
    enacted (`enacted == []`); accepted, `enacted` holds what was actually
    written this run and `skipped` holds the idempotent no-ops (already present),
    so a second apply reports everything skipped and nothing enacted.
    """

    model_config = ConfigDict(frozen=True)

    propose_mode: bool
    planned: list[PlannedWrite]
    enacted: list[PlannedWrite]
    skipped: list[PlannedWrite]


@runtime_checkable
class EscalationWriter(Protocol):
    """The one I/O seam (design §8). The real impl shells to `gh`; tests inject a
    spy. The apply-step reads current state through it first so writes stay
    idempotent (design §8 anti-noise: read existing labels first)."""

    def get_comments(self, issue_number: int) -> list[str]: ...
    def get_labels(self, issue_number: int) -> list[str]: ...
    def get_assignees(self, issue_number: int) -> list[str]: ...
    def add_comment(self, issue_number: int, body: str) -> None: ...
    def add_label(self, issue_number: int, label: str) -> None: ...
    def set_assignee(self, issue_number: int, assignee: str) -> None: ...


def _plan(proposal: EscalationProposal) -> list[PlannedWrite]:
    """The ordered writes a proposal represents: label, assignee (if any),
    comment. The dry-run plan and the accepted enactment share this order."""
    writes = [
        PlannedWrite(
            issue_number=proposal.issue_number,
            kind="label",
            value=proposal.add_label,
        )
    ]
    if proposal.assignee is not None:
        writes.append(
            PlannedWrite(
                issue_number=proposal.issue_number,
                kind="assignee",
                value=proposal.assignee,
            )
        )
    writes.append(
        PlannedWrite(
            issue_number=proposal.issue_number,
            kind="comment",
            value=proposal.comment,
        )
    )
    return writes


def _enact_one(
    proposal: EscalationProposal,
    writer: EscalationWriter,
    enacted: list[PlannedWrite],
    skipped: list[PlannedWrite],
    enactable: frozenset[WriteKind],
) -> None:
    """Enact a single proposal idempotently via the writer (read-then-write).

    `enactable` is the set of write kinds this run is authorized to touch. A
    kind outside it is plan-only — not read, not written (and not a skip: a skip
    means "would write but already present"). The assignee kind is in `enactable`
    only when the human accepted the batch; it never arrives there via
    autonomy graduation (see `NEVER_AUTO` / `apply`).
    """
    n = proposal.issue_number

    # Label — add only when absent.
    if "label" in enactable:
        label_write = PlannedWrite(
            issue_number=n, kind="label", value=proposal.add_label
        )
        if proposal.add_label in writer.get_labels(n):
            skipped.append(label_write)
        else:
            writer.add_label(n, proposal.add_label)
            enacted.append(label_write)

    # Assignee — human-gated; enacted only when `assignee` is enactable (which
    # happens only on the human accept) and the person is not already on it.
    if proposal.assignee is not None and "assignee" in enactable:
        assignee_write = PlannedWrite(
            issue_number=n, kind="assignee", value=proposal.assignee
        )
        if proposal.assignee in writer.get_assignees(n):
            skipped.append(assignee_write)
        else:
            writer.set_assignee(n, proposal.assignee)
            enacted.append(assignee_write)

    # Comment — exactly one; dedup on the marker so a re-apply is a no-op.
    if "comment" in enactable:
        comment_write = PlannedWrite(
            issue_number=n, kind="comment", value=proposal.comment
        )
        if _already_escalated(writer.get_comments(n)):
            skipped.append(comment_write)
        else:
            writer.add_comment(n, proposal.comment)
            enacted.append(comment_write)


def _dedup_by_issue(
    proposals: list[EscalationProposal],
) -> list[EscalationProposal]:
    """Keep the first proposal per `issue_number` (m5).

    The normal flow emits at most one escalation per card, so this is defensive:
    two proposals for the SAME issue (e.g. different `add_label`) must not both
    write — the batch acts on each ticket once.
    """
    seen: set[int] = set()
    unique: list[EscalationProposal] = []
    for proposal in proposals:
        if proposal.issue_number in seen:
            continue
        seen.add(proposal.issue_number)
        unique.append(proposal)
    return unique


def apply(
    proposals: list[EscalationProposal],
    writer: EscalationWriter,
    *,
    propose_mode: bool = True,
    auto_actions: Collection[WriteKind] | None = None,
) -> AppliedReport:
    """Enact (or dry-run) a batch of escalations (plan B2).

    propose_mode on (DEFAULT): build the plan and make ZERO writer calls — not
    even reads. propose_mode off (accepted): the human accepted the batch — enact
    each proposal idempotently via the injected writer. Re-running the same batch
    writes nothing.

    `auto_actions` is the autonomy-graduation seam a LATER phase will use: the
    set of write kinds that have graduated to enact WITHOUT a per-batch human
    accept. It never includes the human-gated kinds (`NEVER_AUTO`, i.e.
    `assignee`): those are stripped here, so a changed assignee can be written
    only on the explicit human accept and never by graduation — structurally,
    even if a caller passes `auto_actions={"assignee"}`.

    Duplicate proposals for one issue are collapsed to the first (m5).
    """
    proposals = _dedup_by_issue(proposals)
    planned = [write for proposal in proposals for write in _plan(proposal)]

    # The human accepting the batch (propose_mode off) authorizes every kind,
    # assignee included. Absent that, only graduated kinds act — with the
    # human-gated kinds stripped, so `assign` can never auto-enact.
    graduated = frozenset(auto_actions or ()) - NEVER_AUTO
    enactable = ALL_KINDS if not propose_mode else graduated

    if not enactable:
        return AppliedReport(
            propose_mode=propose_mode, planned=planned, enacted=[], skipped=[]
        )

    enacted: list[PlannedWrite] = []
    skipped: list[PlannedWrite] = []
    for proposal in proposals:
        _enact_one(proposal, writer, enacted, skipped, enactable)
    return AppliedReport(
        propose_mode=propose_mode, planned=planned, enacted=enacted, skipped=skipped
    )


# ------------------------------------------------------ the real `gh` writer seam
class GhEscalationWriter:
    """Real `EscalationWriter` backed by the `gh` CLI (the injectable seam).

    NOT exercised by unit tests — it is the one place real I/O lives, isolated so
    the whole valve is offline-testable through an injected spy. Comment bodies
    go to `gh` via stdin, never the command line (repo safety contract: never put
    content that could carry a secret on an argv).
    """

    def __init__(self, repo: str | None = None) -> None:
        self.repo = repo

    def _repo_args(self) -> list[str]:
        return ["--repo", self.repo] if self.repo else []

    def _run(self, args: list[str], *, stdin: str | None = None) -> str:
        result = subprocess.run(
            ["gh", *args],
            check=True,
            capture_output=True,
            text=True,
            input=stdin,
        )
        return result.stdout

    def get_comments(self, issue_number: int) -> list[str]:
        import json

        out = self._run(
            [
                "issue",
                "view",
                str(issue_number),
                *self._repo_args(),
                "--json",
                "comments",
            ]
        )
        data = json.loads(out or "{}")
        return [c.get("body", "") for c in data.get("comments", [])]

    def get_labels(self, issue_number: int) -> list[str]:
        import json

        out = self._run(
            [
                "issue",
                "view",
                str(issue_number),
                *self._repo_args(),
                "--json",
                "labels",
            ]
        )
        data = json.loads(out or "{}")
        return [label.get("name", "") for label in data.get("labels", [])]

    def get_assignees(self, issue_number: int) -> list[str]:
        import json

        out = self._run(
            [
                "issue",
                "view",
                str(issue_number),
                *self._repo_args(),
                "--json",
                "assignees",
            ]
        )
        data = json.loads(out or "{}")
        return [a.get("login", "") for a in data.get("assignees", [])]

    def add_comment(self, issue_number: int, body: str) -> None:
        # Body via stdin (`--body-file -`): never on the command line.
        self._run(
            [
                "issue",
                "comment",
                str(issue_number),
                *self._repo_args(),
                "--body-file",
                "-",
            ],
            stdin=body,
        )

    def add_label(self, issue_number: int, label: str) -> None:
        self._run(
            [
                "issue",
                "edit",
                str(issue_number),
                *self._repo_args(),
                "--add-label",
                label,
            ]
        )

    def set_assignee(self, issue_number: int, assignee: str) -> None:
        self._run(
            [
                "issue",
                "edit",
                str(issue_number),
                *self._repo_args(),
                "--add-assignee",
                assignee,
            ]
        )
