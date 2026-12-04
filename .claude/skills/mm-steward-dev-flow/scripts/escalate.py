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

import re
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

# Shapes of a host-LOCAL identifier (an omnigent `conversation_id`) that must
# never reach a public ticket comment (B2; design §8). The binding is local-only
# (`mm-flow-sessions` references/comms.md): it leaks a host identifier and
# resolves to nothing for anyone else. Ignoring the `conversation_id` KEY does
# not protect the same value carried in the `linked_branch` FIELD, so the FINAL
# assembled comment text is scrubbed against these shapes and falls back to the
# public issue link when any matches. Known forms (see the T3 fixture
# `01JX-omnigent-conversation-7f3a9c2b-local`):
#   * a ULID-ish token with the `01J…` millisecond-timestamp prefix;
#   * the `omnigent` / `conversation` session markers;
#   * a bare hex session-id run (>= 8 hex chars).
_LOCAL_ID_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b01[0-9A-HJKMNP-TV-Z]{2,}\b", re.IGNORECASE),
    re.compile(r"omnigent", re.IGNORECASE),
    re.compile(r"conversation[-_]?id", re.IGNORECASE),
    re.compile(r"\bconversation\b", re.IGNORECASE),
    re.compile(r"\b[0-9a-f]{8,}\b", re.IGNORECASE),
)


def _looks_like_local_id(text: str) -> bool:
    """True when `text` carries any known local-session-id shape (B2 scrub)."""
    return any(pattern.search(text) for pattern in _LOCAL_ID_PATTERNS)


# Kinds that NEVER graduate to autonomous enactment (design §8). Assigning a
# person is human-gated: a *changed* assignee is enacted only on the human's
# explicit batch-accept (propose_mode off), NEVER because an autonomy-graduation
# wiring put the action in its auto set. `apply` strips these from any
# `auto_actions` a caller passes, so `assign` is structurally incapable of
# riding an auto-graduated batch even if a future caller tries.
NEVER_AUTO: frozenset[WriteKind] = frozenset({"assignee"})


class IssueComment(BaseModel):
    """One ticket comment, with its AUTHOR (m6).

    The marker dedup must trust only the STEWARD's own comments: matching the
    marker in ANY comment by ANY author lets anyone on a public repo paste the
    marker to permanently silence the steward on a card (a suppression DoS). The
    author is the authenticated `login` the writer reads from `gh`.
    """

    model_config = ConfigDict(frozen=True)

    author: str
    body: str


class OpenEscalation(BaseModel):
    """A card that is CURRENTLY in an escalated-and-unresolved state (m3/M3).

    It carries a steward escalation label (`stalled`/`needs-decision`) AND a
    steward-authored marker comment — i.e. the steward escalated it on an
    earlier sweep and the human has not resolved it. It is surfaced in the
    roll-up with rising age independent of whether THIS sweep re-proposed it
    (an accepted escalation produces no fresh proposal, so without this it would
    silently vanish from later roll-ups).
    """

    model_config = ConfigDict(frozen=True)

    issue_number: int
    label: str


def _steward_marker_present(
    comments: Collection[IssueComment], steward_login: str | None
) -> bool:
    """True iff the STEWARD itself has already stamped the escalation marker (m6).

    Only comments authored by `steward_login` count — a marker pasted by any
    other author is ignored, so it cannot suppress the steward. When the login
    is unknown (`None`) nothing can be attributed to the steward, so this is
    conservatively False (the steward would re-surface rather than be silenced).
    """
    if steward_login is None:
        return False
    return any(
        ESCALATION_MARKER in (c.body or "") and c.author == steward_login
        for c in comments
    )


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


def _issue_link(card: BoardRow) -> str:
    """The public issue pointer — the always-safe fallback dev-link (B2).

    It is derived only from `repo` + `issue_number`, both public ticket facts,
    so it can never carry a local session id.
    """
    repo = card.get("repo")
    number = card.get("issue_number")
    if repo and number is not None:
        return f"https://github.com/{repo}/issues/{number}"
    if number is not None:
        return f"issue #{number}"
    return (
        "No linked PR or branch yet — the work has not started. "
        "Open one so there is a public way back into it."
    )


def _dev_link(card: BoardRow) -> str:
    """The public, durable pointer back into the work (design §6; escalating.md).

    Prefer the native PR dev-link, then the branch (as a repo tree link, or the
    bare branch name when the repo is unknown), and NEVER a local session id. A
    branch whose name carries a local-session-id shape (a session-named branch
    like `work/<conversation_id>`) is NOT emitted — it falls back to the public
    issue link, because interpolating it raw would leak the host-local id.
    """
    repo = card.get("repo")
    linked_pr = card.get("linked_pr")
    linked_branch = card.get("linked_branch")
    if linked_pr is not None:
        if repo:
            return f"https://github.com/{repo}/pull/{linked_pr}"
        return f"PR #{linked_pr}"
    if linked_branch:
        if _looks_like_local_id(str(linked_branch)):
            # A session-named branch would leak the local id — use the issue.
            return _issue_link(card)
        if repo:
            return f"https://github.com/{repo}/tree/{linked_branch}"
        return f"branch `{linked_branch}`"
    return _issue_link(card)


def _escalation_comment(card: BoardRow, label: str) -> str:
    """The single escalation comment body (plain language + dev-link + marker).

    Built only from board facts the public ticket may carry. The FINAL assembled
    text is scrubbed against local-session-id shapes (B2): the dev-link is the
    one card-derived value that could carry one, so if the chosen link still
    looks like a local id the comment falls back to the public issue link, and a
    closing guard re-checks the whole body so no `conversation_id` can leak.
    """
    status = card.get("status")
    if label == LABEL_NEEDS_DECISION:
        waiting = f"parked at a gate in **{status}** and needs a human decision"
    else:
        waiting = (
            f"stalled past its service-level expectation in **{status}** "
            "and needs a human decision"
        )
    link = _dev_link(card)
    if _looks_like_local_id(link):
        link = _issue_link(card)
    comment = (
        f"**Steward escalation** — this card has {waiting}.\n\n"
        f"Pick the work back up here: {link}\n\n"
        "_The steward surfaces; it does not move the card. If this stays "
        "unresolved it rises in the next roll-ups, not as more comments here._\n"
        f"{ESCALATION_MARKER}"
    )
    # Closing guard (defense in depth): if any local-id shape survived into the
    # final text, drop to the issue link unconditionally.
    if _looks_like_local_id(comment):
        safe_link = _issue_link(card)
        comment = (
            f"**Steward escalation** — this card has {waiting}.\n\n"
            f"Pick the work back up here: {safe_link}\n\n"
            "_The steward surfaces; it does not move the card. If this stays "
            "unresolved it rises in the next roll-ups, not as more comments "
            "here._\n"
            f"{ESCALATION_MARKER}"
        )
    return comment


def _add_label_for(card: BoardRow) -> str:
    """The state-naming label: `needs-decision` for a gated card, else `stalled`."""
    labels = card.get("labels") or []
    return LABEL_NEEDS_DECISION if _GATE_LABELS.intersection(labels) else LABEL_STALLED


def _proposal_for(card: BoardRow, *, owner: str | None) -> EscalationProposal:
    """PURE builder: a board card -> its `EscalationProposal` (no I/O, no dedup).

    The proposed `assignee` defaults to the card's current assignee unless
    `owner` overrides it; assigning is human-gated, so this is only ever a
    proposal.
    """
    add_label = _add_label_for(card)
    assignees = card.get("assignees") or []
    assignee = owner if owner is not None else (assignees[0] if assignees else None)
    return EscalationProposal(
        issue_number=card["issue_number"],
        add_label=add_label,
        assignee=assignee,
        comment=_escalation_comment(card, add_label),
    )


def build_escalation(
    card: BoardRow,
    decision: Decision,
    existing_comments: list[IssueComment],
    *,
    owner: str | None = None,
    steward_login: str | None = None,
) -> EscalationProposal | None:
    """PURE: an ESCALATE target -> its proposal, or `None` (plan B1).

    `None` when the decision is not an ESCALATE, or when the steward itself has
    already escalated the ticket (a steward-authored marker comment — no
    re-escalation; a marker pasted by anyone else is ignored, m6). No I/O:
    `existing_comments` is injected by the caller.
    """
    if decision.action != Action.ESCALATE.value:
        return None
    if _steward_marker_present(existing_comments, steward_login):
        return None
    return _proposal_for(card, owner=owner)


def _is_gated(card: BoardRow) -> bool:
    """A card parked at a gate (`blocked`/`needs-info`) — it needs a human
    DECISION, not an aging nudge. Its aging clock is paused, so it never trips
    the governor's stall signal; the production sweep must still surface it."""
    return bool(_GATE_LABELS.intersection(card.get("labels") or []))


def build_escalations(
    board_rows: list[BoardRow],
    decision: Decision,
    comments_by_issue: dict[int, list[IssueComment]],
    *,
    owner: str | None = None,
    steward_login: str | None = None,
) -> list[EscalationProposal]:
    """PURE: the full batch of FRESH escalation proposals for this sweep (M2).

    Two INDEPENDENT signals feed it, deduped by issue (aging-stall target first):
      1. the governor's aging-stall ESCALATE target (worst-over-SLE), when the
         sweep's decision is ESCALATE;
      2. every GATED card (`blocked`/`needs-info`) on the board that needs a
         human decision — surfaced regardless of the governor's single decision,
         because a paused card never aging-stalls yet still waits on a human.

    A card the steward has ALREADY escalated (its own marker present) is skipped
    here — escalate-once — but stays visible in the roll-up via
    `open_escalations`. `comments_by_issue` is injected (no I/O).
    """
    by_number: dict[int, BoardRow] = {}

    # 1) the aging-stall target (only on an ESCALATE decision).
    if decision.action == Action.ESCALATE.value and decision.target is not None:
        target = decision.target
        by_number[target["issue_number"]] = target

    # 2) every gated card that needs a human decision.
    for row in board_rows:
        if _is_gated(row):
            by_number.setdefault(row["issue_number"], row)

    proposals: list[EscalationProposal] = []
    for number, card in by_number.items():
        if _steward_marker_present(comments_by_issue.get(number, []), steward_login):
            continue  # escalate-once; still surfaced via open_escalations
        proposals.append(_proposal_for(card, owner=owner))
    return proposals


_ESCALATION_LABELS: frozenset[str] = frozenset({LABEL_STALLED, LABEL_NEEDS_DECISION})


def open_escalations(
    board_rows: list[BoardRow],
    comments_by_issue: dict[int, list[IssueComment]],
    *,
    steward_login: str | None = None,
) -> list[OpenEscalation]:
    """PURE: every card CURRENTLY in an escalated-and-unresolved state (M3).

    A card qualifies when it carries a steward escalation label
    (`stalled`/`needs-decision`) AND a steward-authored marker comment — i.e. the
    steward escalated it on an earlier sweep and it is still on the board
    unresolved. The roll-up surfaces these with rising age INDEPENDENTLY of
    whether this sweep re-proposed them, so an accepted escalation does not
    silently disappear from later roll-ups. `comments_by_issue` is injected.
    """
    out: list[OpenEscalation] = []
    for row in board_rows:
        labels = set(row.get("labels") or [])
        marked = _ESCALATION_LABELS.intersection(labels)
        if not marked:
            continue
        number = row["issue_number"]
        if not _steward_marker_present(
            comments_by_issue.get(number, []), steward_login
        ):
            continue
        # needs-decision (a gate) outranks a plain stall label when both are set.
        label = (
            LABEL_NEEDS_DECISION if LABEL_NEEDS_DECISION in marked else LABEL_STALLED
        )
        out.append(OpenEscalation(issue_number=number, label=label))
    return out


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
    idempotent (design §8 anti-noise: read existing labels first).

    `login` is the writer's own authenticated identity — the enact-side marker
    dedup trusts only the steward's OWN comments (m6), and the writer is where
    that identity is known. `get_comments` returns author-tagged comments."""

    login: str | None

    def get_comments(self, issue_number: int) -> list[IssueComment]: ...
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

    # Comment — exactly one; dedup on the STEWARD's OWN marker so a re-apply is
    # a no-op (m6: a marker pasted by anyone else must not suppress the steward).
    if "comment" in enactable:
        comment_write = PlannedWrite(
            issue_number=n, kind="comment", value=proposal.comment
        )
        if _steward_marker_present(writer.get_comments(n), writer.login):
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
    propose_mode: bool | None = True,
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

    # Three DISTINCT, explicit modes (never one overloaded bool):
    #   * accept  — `propose_mode is False`: the human explicitly accepted the
    #     batch, which authorizes EVERY kind, the human-gated `assignee`
    #     included. This is the ONLY path a changed assignee is written.
    #   * graduated — a non-accept call carrying `auto_actions`: only those
    #     kinds act, with the human-gated kinds (`NEVER_AUTO`) stripped.
    #   * preview — any other non-accept call (the default, `auto_actions`
    #     empty/None): nothing graduates, so NOTHING is written (not even reads).
    #
    # The accept test is `is False`, NOT `not propose_mode`: a falsy-but-not-
    # False value (None, 0, "") must NEVER be read as an accept, or it would
    # enact ALL_KINDS — assignee included — bypassing the NEVER_AUTO gate.
    graduated = frozenset(auto_actions or ()) - NEVER_AUTO
    is_accept = propose_mode is False
    enactable = ALL_KINDS if is_accept else graduated
    # The report flag is a clean bool: True for any non-accept (preview or
    # graduated dry-run), False only for the explicit human accept — so a
    # falsy-but-not-False `propose_mode` can never be reported as an accept.
    reported_propose_mode = not is_accept

    if not enactable:
        return AppliedReport(
            propose_mode=reported_propose_mode, planned=planned, enacted=[], skipped=[]
        )

    enacted: list[PlannedWrite] = []
    skipped: list[PlannedWrite] = []
    for proposal in proposals:
        _enact_one(proposal, writer, enacted, skipped, enactable)
    return AppliedReport(
        propose_mode=reported_propose_mode,
        planned=planned,
        enacted=enacted,
        skipped=skipped,
    )


# ------------------------------------------------------ the real `gh` writer seam
class GhEscalationWriter:
    """Real `EscalationWriter` backed by the `gh` CLI (the injectable seam).

    NOT exercised by unit tests — it is the one place real I/O lives, isolated so
    the whole valve is offline-testable through an injected spy. Comment bodies
    go to `gh` via stdin, never the command line (repo safety contract: never put
    content that could carry a secret on an argv).
    """

    def __init__(self, repo: str | None = None, login: str | None = None) -> None:
        self.repo = repo
        # The steward's authenticated identity, for the m6 steward-authored
        # marker dedup. Passed in by the orchestrator, or read lazily from `gh`.
        self._login = login

    @property
    def login(self) -> str | None:
        if self._login is None:
            try:
                self._login = self._run(["api", "user", "--jq", ".login"]).strip()
            except (subprocess.SubprocessError, OSError):
                self._login = None
        return self._login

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

    def get_comments(self, issue_number: int) -> list[IssueComment]:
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
        return [
            IssueComment(
                author=(c.get("author") or {}).get("login", ""),
                body=c.get("body", ""),
            )
            for c in data.get("comments", [])
        ]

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
