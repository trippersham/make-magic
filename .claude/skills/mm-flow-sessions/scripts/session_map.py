#!/usr/bin/env -S uv run --python 3.12 --script
#
# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "pydantic",
#     "duckdb",
#     "typer",
# ]
# [tool.uv]
# exclude-newer = "2026-11-25T00:00:00Z"
# ///
"""Backlog Steward — read-only session <-> issue reconciliation (Phase 1.4).

A pure, offline-testable classifier plus a thin DuckDB persistence layer. It
sorts omnigent working sessions into three sticky buckets keyed by the immutable
``conversation_id`` and records many-to-many (session, issue) edges.

    mapped              -> linked to one or more issues (#N)
    expressly-unmapped  -> legitimate in-repo non-issue work (ad-hoc skill runs,
                           exploration, design sessions)
    not-ours            -> workspace outside the make-magic worktrees

The classifier is deliberately pure: it takes already-gathered cheap-rows (from a
single ``sys_session_list`` pass), synthetic/real passive git signals, and the
prior persisted state, and returns the new buckets/edges plus a *bounded*
``examine`` queue of read-only ``get_info`` requests. It NEVER emits an action
that interrogates a session (``sys_session_message`` / ``get_history`` /
repeated per-list ``get_info``) — untracked sessions stay query-free. This is
the #102 cost contract, encoded.

Why the split: ``sys_session_list`` / ``sys_session_get_info`` are omnigent MCP
tools available to the *agent*, not to a plain script. So the agent (or the
steward at runtime) makes ONE cheap list pass itself, feeds the rows here, and
lets this module classify + persist. See ``outbox.md``.

Usage:
    # classify rows + git signals gathered by the agent, persist, print counts
    ./session_map.py classify --rows rows.json --git git.json
    ./session_map.py counts

Input JSON shapes:
    rows.json : [ {"conversation_id": "...", "title": "...", "status": "...",
                   "runner_online": false, "created_by_session_id": null,
                   "workspace": null, "archived": false}, ... ]
    git.json  : [ {"workspace": "/path", "issue_numbers": [45],
                   "kind": "commit|branch|pr"}, ... ]

Maintenance:
    uv add --script session_map.py 'package-name'
    uvx ruff format session_map.py
    uvx ruff check session_map.py

References:
    - PEP 723: https://peps.python.org/pep-0723/
    - uv scripts: https://docs.astral.sh/uv/guides/scripts/
    - design.md Section 7, implementation.md Phase 1.4
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated

import duckdb
import typer
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator

# --- local-session-id scrub (codex B2 / adversarial B2) ----------------------
#
# A dev-link is the PUBLIC-surface anchor persisted on an edge and surfaced on a
# GPL ticket; it must NEVER carry a host-LOCAL identifier (an omnigent
# ``conversation_id``). These patterns replicate the scrubber in
# ``mm-steward-dev-flow/scripts/escalate.py`` (``_LOCAL_ID_PATTERNS`` /
# ``_looks_like_local_id`` — the SOURCE OF TRUTH). They are replicated, not
# imported: the two skills do not import each other's scripts, and this keeps
# ``session_map`` import-clean. Keep the two sets in sync. Known forms: a ULID-ish
# ``01J…`` token, the ``omnigent`` / ``conversation`` markers, and a bare hex
# session-id run (>= 8 hex chars, e.g. a ``worktree-d7947914`` session branch).
_LOCAL_ID_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b01[0-9A-HJKMNP-TV-Z]{2,}\b", re.IGNORECASE),
    re.compile(r"omnigent", re.IGNORECASE),
    re.compile(r"conversation[-_]?id", re.IGNORECASE),
    re.compile(r"\bconversation\b", re.IGNORECASE),
    re.compile(r"\b[0-9a-f]{8,}\b", re.IGNORECASE),
)


def _looks_like_local_id(text: str) -> bool:
    """True when ``text`` carries any known local-session-id shape (B2 scrub)."""
    return any(pattern.search(text) for pattern in _LOCAL_ID_PATTERNS)


def _safe_dev_link(dev_link: str | None) -> str | None:
    """Drop a dev-link that carries a local-session-id shape (B2).

    A branch ref / PR anchor that looks like a host-local id (a session-named
    branch like ``work/<conversation_id>``, or a worktree-hash branch) is omitted
    rather than persisted and later surfaced — fail-closed to ``None``. A link
    built only from safe public refs survives.
    """
    if dev_link is None:
        return None
    return None if _looks_like_local_id(dev_link) else dev_link


# --- bucket + source constants ----------------------------------------------

MAPPED = "mapped"
EXPRESSLY_UNMAPPED = "expressly-unmapped"
NOT_OURS = "not-ours"

SOURCE_TITLE = "title"
SOURCE_STEWARD_SEED = "steward-seed"
GIT_SOURCE = {"commit": "git-commit", "branch": "branch", "pr": "pr"}

DEFAULT_REPO_ROOTS: tuple[str, ...] = (
    "/Users/trippwickersham/Code/magic-tools",
    "/Users/trippwickersham/Code/magic-tools-worktrees",
)

DEFAULT_DB_PATH = str(Path.home() / ".local/share/backlog-steward/flow.duckdb")

ISSUE_RE = re.compile(r"#(\d+)")

# Edges persist into an INT32 ``session_edge.issue_number`` column. A GitHub
# issue number is a small positive int; a long numeric in a free-form title
# (e.g. ``#202611250001``) is not an issue and must never reach the store. We
# bound issue numbers to the signed INT32 range so a bogus reference is skipped
# at parse time rather than crashing the INSERT after the bucket committed
# (codex M16). Edges that survive this bound always fit the column.
MIN_ISSUE = 1
MAX_ISSUE = 2_147_483_647

# Edge sources that count as *verified* (passive, out-of-band) evidence, as
# opposed to a lower-confidence session title. Only verified evidence may
# promote an expressly-unmapped session or defend a mapped one against a
# later foreign-workspace reveal (codex B2 / M9).
VERIFIED_SOURCES = frozenset({*GIT_SOURCE.values(), SOURCE_STEWARD_SEED})

# --- session-liveness stall (B3) --------------------------------------------

# The funnel stage whose cards the liveness-stall signal watches. A dormant
# session behind a card in ANY other stage is not a stall (it is not the
# steward's active WIP).
IN_PROGRESS_STATUS = "In Progress"

# Labels that PAUSE the clock: a blocked / needs-info card is deliberately
# parked, so its backing session going quiet is NOT a stall. Mirrors the
# governor's ``PAUSE_LABELS`` (duplicated, not imported — the governor is a
# sibling skill and this module stays import-clean).
PAUSE_LABELS: frozenset[str] = frozenset({"blocked", "needs-info"})

# How long a session may go without a turn before it is dormant. A default for
# callers that do not pass one; the signal is fixture-tested with explicit
# windows.
DEFAULT_DORMANT_AFTER = timedelta(hours=24)

# The hard upper bound on the per-pass examine (get_info) queue — the #102 cost
# contract's structural ceiling (codex m-1 / astra). ``max_examine`` is clamped
# to this, and a negative / ``None`` budget is rejected, so no caller (or bug)
# can request an unbounded get_info sweep.
MAX_EXAMINE_CAP = 25

# Per-card liveness verdicts.
LIVENESS_LIVE = "live"
LIVENESS_DORMANT = "dormant"
LIVENESS_NO_SESSION = "no-session"


# --- data models -------------------------------------------------------------


class SessionRow(BaseModel):
    """A single cheap row from ``sys_session_list`` (plus optional workspace).

    ``workspace`` is NOT in the cheap list row; it is only present for the
    handful of sessions the agent chose to ``get_info`` (runner_online, or the
    bounded examine queue). Leaving it ``None`` is the common case.

    Input adapter (codex M7): the REAL ``sys_session_list`` producer keys rows
    on ``session_id`` (not ``conversation_id``) and may emit a *null*
    ``runner_online`` when runner connectivity is unknown. We accept either id
    key via an alias, coerce a null ``runner_online`` to ``False``, and still
    allow construction by field name (``populate_by_name``) so the internal
    callers that build ``SessionRow(conversation_id=...)`` keep working. This
    means one real-shaped row no longer raises and drops the whole batch.
    """

    model_config = ConfigDict(populate_by_name=True)

    conversation_id: str = Field(
        validation_alias=AliasChoices("conversation_id", "session_id")
    )
    title: str | None = None
    status: str | None = None
    runner_online: bool = False
    created_by_session_id: str | None = None
    workspace: str | None = None
    archived: bool = False
    # Wall-clock of the session's last turn. The liveness-stall signal (B3)
    # judges dormancy by THIS, never by ``status`` (which flips to idle between
    # turns — the stack-hygiene lesson). A cheap-row field; ``None`` when the
    # producer did not supply it.
    last_activity_at: datetime | None = None

    @field_validator("runner_online", mode="before")
    @classmethod
    def _null_runner_online_is_false(cls, v: object) -> object:
        """Unknown connectivity (null) is treated as offline, not an error."""
        return False if v is None else v


class GitSignal(BaseModel):
    """A passive git/gh signal: issue numbers referenced on a worktree.

    Gathered free from commits / branch name / PRs (which ``mm-change``
    requires to carry ``#N`` / ``Closes #N`` / ``Part of #N``). Never obtained
    by querying a session.

    ``dev_link`` is the native, human-visible GitHub dev-link anchor for a
    ``branch``/``pr`` signal — a branch ref or a PR URL/number. It is the
    durable, portable binding (the thing ``mm-change`` requires on real commits,
    branches, and PRs), as opposed to the local-only ``conversation_id``; a bare
    ``commit`` or a title match carries no dev-link.
    """

    workspace: str
    issue_numbers: frozenset[int]
    kind: str  # 'commit' | 'branch' | 'pr'
    dev_link: str | None = None


class Edge(BaseModel):
    """A many-to-many (session, issue) edge.

    ``dev_link`` records the native PR/branch dev-link this edge rode in on (a
    branch ref or PR URL/number), the public-surface anchor for the binding. It
    is NEVER the local-only ``conversation_id`` — that stays inside the DuckDB
    cache. ``source='title'`` and bare-commit edges have no dev-link.
    """

    conversation_id: str
    issue_number: int
    source: str
    dev_link: str | None = None

    @field_validator("dev_link", mode="after")
    @classmethod
    def _scrub_local_id_dev_link(cls, v: str | None) -> str | None:
        """B2: a dev_link that carries a local-session-id shape is dropped.

        This is the single chokepoint — it fires on every construction, including
        a reload from DuckDB, so a legacy-persisted leak is scrubbed on read too.
        The validator never raises (a wrong dev-link is an omission, not an error).
        """
        return _safe_dev_link(v)


class BucketAssignment(BaseModel):
    conversation_id: str
    bucket: str
    workspace: str | None = None
    title: str | None = None
    note: str = ""


class ExamineRequest(BaseModel):
    """A bounded, read-only metadata read. Kind is ALWAYS ``get_info``.

    This is the only action the classifier may ask for on an unclassified
    session, and it is cheap metadata, not a session interrogation. There is no
    code path that produces ``message`` / ``get_history`` / ``send``.
    """

    conversation_id: str
    kind: str = "get_info"


class Classification(BaseModel):
    buckets: list[BucketAssignment] = Field(default_factory=list)
    edges: list[Edge] = Field(default_factory=list)
    examine: list[ExamineRequest] = Field(default_factory=list)
    auto_unmapped: list[str] = Field(default_factory=list)
    promotions: list[str] = Field(default_factory=list)
    # conversation_ids examined this pass; persisted as the examined-at cursor
    # so a later sweep does not re-queue them for get_info (codex M8).
    examined: list[str] = Field(default_factory=list)


# --- pure helpers ------------------------------------------------------------


def extract_issue_refs(text: str | None) -> frozenset[int]:
    """Parse issue numbers from free text (``#45``, ``Closes #12``, ...).

    Out-of-range values (``#0``, or an absurd long numeric like
    ``#202611250001`` that overflows the INT32 edge column) are skipped, so a
    free-form title can never half-write the map (codex M16).
    """
    if not text:
        return frozenset()
    return frozenset(
        n
        for n in (int(m) for m in ISSUE_RE.findall(text))
        if MIN_ISSUE <= n <= MAX_ISSUE
    )


def is_ours(workspace: str, repo_roots: Sequence[str]) -> bool:
    """True iff the workspace is a make-magic worktree.

    Exact match or a path strictly under the root — never a mere string prefix,
    so a sibling like ``magic-tools-evil`` does not count as ``magic-tools``.
    """
    for raw in repo_roots:
        root = raw.rstrip("/")
        if workspace == root or workspace.startswith(root + "/"):
            return True
    return False


def _git_edges_for(
    conv: str, workspace: str | None, git_signals: Iterable[GitSignal]
) -> list[Edge]:
    if workspace is None:
        return []
    edges: list[Edge] = []
    for sig in git_signals:
        if sig.workspace == workspace:
            source = GIT_SOURCE.get(sig.kind, sig.kind)
            for issue in sig.issue_numbers:
                edges.append(
                    Edge(
                        conversation_id=conv,
                        issue_number=issue,
                        source=source,
                        dev_link=sig.dev_link,
                    )
                )
    return edges


def _title_edges_for(conv: str, title: str | None) -> list[Edge]:
    return [
        Edge(conversation_id=conv, issue_number=i, source=SOURCE_TITLE)
        for i in sorted(extract_issue_refs(title))
    ]


def _dedupe_edges(edges: Iterable[Edge]) -> list[Edge]:
    seen: set[tuple[str, int, str]] = set()
    out: list[Edge] = []
    for e in edges:
        key = (e.conversation_id, e.issue_number, e.source)
        if key not in seen:
            seen.add(key)
            out.append(e)
    return out


def _mapped_bucket(
    conv: str, workspace: str | None, title: str | None, note: str = ""
) -> BucketAssignment:
    return BucketAssignment(
        conversation_id=conv,
        bucket=MAPPED,
        workspace=workspace,
        title=title,
        note=note,
    )


# --- the classifier (pure) ---------------------------------------------------


def classify(
    rows: Sequence[SessionRow],
    git_signals: Sequence[GitSignal],
    prior_buckets: Sequence[BucketAssignment],
    prior_edges: Sequence[Edge],
    *,
    repo_roots: Sequence[str] = DEFAULT_REPO_ROOTS,
    steward_id: str | None = None,
    max_examine: int = 8,
    prior_examined: Sequence[str] = (),
    now: datetime | None = None,
) -> Classification:
    """Sort cheap-rows into the three sticky buckets and emit edges.

    Pure: no I/O, no MCP calls. ``prior_buckets`` / ``prior_edges`` carry the
    persisted state so buckets stay sticky across runs; ``prior_examined`` is
    the examined-at cursor (conversation_ids a prior sweep already probed).

    Ownership is decided BEFORE issue matching (codex B2): a known foreign
    workspace is ``not-ours`` with no issue edge even when its title says
    ``#N``. Promotion out of ``expressly-unmapped`` and defence of a title-only
    ``mapped`` guess both require *verified* (git/branch/pr/steward-seed)
    evidence, never a bare title (codex B2 / M9). The bounded examine queue
    holds only NEW, online, not-yet-examined candidates (codex M8): offline
    sessions are never queued for ``get_info``.
    """
    del now  # accepted for call-site symmetry with persist(); unused when pure
    # m-1 / astra: the examine queue is the #102 cost contract's hard ceiling. A
    # negative or None budget (which `candidates[:max_examine]` would read as an
    # unbounded / inverted slice) is rejected; a huge budget is clamped.
    if max_examine is None or max_examine < 0:
        msg = f"max_examine must be a non-negative int, got {max_examine!r}"
        raise ValueError(msg)
    max_examine = min(max_examine, MAX_EXAMINE_CAP)
    prior_by_id = {b.conversation_id: b for b in prior_buckets}
    examined_set = set(prior_examined)
    seed_issues_by_id: dict[str, set[int]] = {}
    carried_edges_by_id: dict[str, list[Edge]] = {}
    for e in prior_edges:
        carried_edges_by_id.setdefault(e.conversation_id, []).append(e)
        if e.source == SOURCE_STEWARD_SEED:
            seed_issues_by_id.setdefault(e.conversation_id, set()).add(e.issue_number)

    result = Classification()
    deferred: list[SessionRow] = []

    for r in rows:
        conv = r.conversation_id
        prior = prior_by_id.get(conv)
        workspace = r.workspace or (prior.workspace if prior else None)

        title_edges = _title_edges_for(conv, r.title)
        git_edges = _git_edges_for(conv, workspace, git_signals)
        # Verified issues drive promotion/routing; title issues are hints only.
        verified_issues = {e.issue_number for e in git_edges}
        carried = carried_edges_by_id.get(conv, [])
        has_verified = bool(verified_issues) or any(
            e.source in VERIFIED_SOURCES for e in carried
        )
        foreign = workspace is not None and not is_ours(workspace, repo_roots)
        steward_owned = (
            steward_id is not None and r.created_by_session_id == steward_id
        ) or bool(seed_issues_by_id.get(conv))

        # --- sticky prior buckets -------------------------------------------
        if prior is not None:
            if prior.bucket == NOT_OURS:
                result.buckets.append(prior)
                continue
            if prior.bucket == MAPPED:
                # B2: a title-only map must yield to later foreign-workspace
                # evidence; a verified edge keeps it mapped.
                if foreign and not has_verified:
                    result.buckets.append(
                        BucketAssignment(
                            conversation_id=conv,
                            bucket=NOT_OURS,
                            workspace=workspace,
                            title=r.title,
                            note="corrected: title-only map, workspace is foreign",
                        )
                    )
                    continue
                result.buckets.append(
                    _mapped_bucket(conv, workspace, r.title, prior.note)
                )
                result.edges.extend(carried)
                result.edges.extend(title_edges)
                result.edges.extend(git_edges)
                continue
            if prior.bucket == EXPRESSLY_UNMAPPED:
                # M9: promote ONLY on verified (git/branch/pr) evidence —
                # never on a title rename alone. Never interrogate the session.
                if verified_issues:
                    result.buckets.append(
                        _mapped_bucket(
                            conv,
                            workspace,
                            r.title,
                            note="promoted from expressly-unmapped via passive git signal",
                        )
                    )
                    result.edges.extend(git_edges)
                    result.promotions.append(conv)
                else:
                    result.buckets.append(prior)
                continue

        # --- new session: decide ownership FIRST (B2) -----------------------
        if foreign:
            # foreign workspace: not-ours, NO issue edge even with a #N title.
            result.buckets.append(
                BucketAssignment(
                    conversation_id=conv,
                    bucket=NOT_OURS,
                    workspace=workspace,
                    title=r.title,
                )
            )
            continue

        # workspace is ours, unknown, or the session is a steward-owned worker.
        issues = (
            {e.issue_number for e in title_edges}
            | verified_issues
            | seed_issues_by_id.get(conv, set())
        )
        owned = workspace is not None or steward_owned
        if issues and owned:
            result.buckets.append(_mapped_bucket(conv, workspace, r.title))
            result.edges.extend(title_edges)
            result.edges.extend(git_edges)
            # M7/SM-1: the steward titles its OWN workers with the issue # (comms.md),
            # so for a steward-created worker the title issues are steward-authored —
            # emit the documented `steward-seed` edge (a VERIFIED source), not just a
            # lower-confidence `title` edge. Without this a steward worker with no git
            # signal has only a `title` edge forever, so a real stall behind it reads
            # `no-session` and is never flagged. Prior explicit seeds are included.
            seed_for = set(seed_issues_by_id.get(conv, set()))
            if steward_owned:
                seed_for |= {e.issue_number for e in title_edges}
            result.edges.extend(
                Edge(conversation_id=conv, issue_number=i, source=SOURCE_STEWARD_SEED)
                for i in sorted(seed_for)
            )
        elif workspace is not None:  # in-repo, no issue signal
            result.buckets.append(
                BucketAssignment(
                    conversation_id=conv,
                    bucket=EXPRESSLY_UNMAPPED,
                    workspace=workspace,
                    title=r.title,
                    note="in-repo non-issue work",
                )
            )
            result.auto_unmapped.append(conv)
        elif steward_owned:
            # m5: a steward-created worker is KNOWN ours even with unknown
            # workspace — recognised from the cheap row, never get_info'd.
            result.buckets.append(
                BucketAssignment(
                    conversation_id=conv,
                    bucket=EXPRESSLY_UNMAPPED,
                    workspace=workspace,
                    title=r.title,
                    note="steward-created worker, awaiting issue signal",
                )
            )
            result.auto_unmapped.append(conv)
        else:
            # workspace unknown + no passive issue signal: needs one cheap,
            # read-only get_info. Deferred (bounded), never bucketed blind.
            deferred.append(r)

    # Bounded examine queue (cost contract, codex M8): only NEW, ONLINE,
    # not-yet-examined candidates. Offline sessions are NEVER get_info'd, and
    # the examined-at cursor keeps a later sweep from re-queuing the same ones.
    candidates = [
        r for r in deferred if r.runner_online and r.conversation_id not in examined_set
    ]
    for r in candidates[:max_examine]:
        result.examine.append(ExamineRequest(conversation_id=r.conversation_id))
    result.examined = [x.conversation_id for x in result.examine]

    result.edges = _dedupe_edges(result.edges)
    return result


# --- session-liveness stall signal (B3, pure) --------------------------------


class CardLiveness(BaseModel):
    """One In-Progress card's session-liveness verdict.

    ``liveness`` is ``live`` (>=1 mapped session with recent activity),
    ``dormant`` (mapped sessions exist but ALL are quiet past the window — the
    stall signal), or ``no-session`` (In-Progress with no mapped session at
    all). ``live_sessions`` / ``dormant_sessions`` carry the conversation_ids
    behind the verdict (for the roll-up; they stay inside the local cache).
    """

    issue_number: int
    status: str
    liveness: str
    live_sessions: list[str] = Field(default_factory=list)
    dormant_sessions: list[str] = Field(default_factory=list)


class LivenessReport(BaseModel):
    cards: list[CardLiveness] = Field(default_factory=list)

    @property
    def stalled(self) -> list[CardLiveness]:
        """The liveness-stall signal: In-Progress cards whose every mapped
        session has gone dormant. This is what the governor / roll-up surface."""
        return [c for c in self.cards if c.liveness == LIVENESS_DORMANT]


def _as_utc(dt: datetime) -> datetime:
    """Read a tz-naive timestamp as UTC so a comparison never raises."""
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def _normalize_source(source: str) -> str:
    """Canonicalise an edge source for the verified-source allowlist (m1/M7)."""
    return source.strip().lower()


def _label_names(raw: object) -> frozenset[str]:
    """Normalise a board row's `labels` to a set of lowercase name strings (m-4).

    Tolerates the shapes a producer may emit: a list of strings, a list of
    ``{"name": ...}`` dicts (so an unhashable dict never crashes the pause
    intersection), or a bare string. Case is folded so ``"Blocked"`` matches the
    canonical ``"blocked"`` pause label.
    """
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


def session_liveness(
    board_rows: Sequence[Mapping[str, object]],
    edges: Sequence[Edge],
    session_rows: Sequence[SessionRow],
    *,
    now: datetime,
    dormant_after: timedelta = DEFAULT_DORMANT_AFTER,
    in_progress_status: str = IN_PROGRESS_STATUS,
    pause_labels: frozenset[str] = PAUSE_LABELS,
) -> LivenessReport:
    """Derive the per-card session-liveness verdicts (the #131-deferred stall).

    PURE: no I/O, no MCP calls — it reads already-gathered board rows, the
    session<->issue edge map, and the cheap session rows (carrying
    ``last_activity_at``). ONE pass over the board (the edge- and
    activity-lookups are built once up front), so there is NO ``get_info`` loop.

    Rules (load-bearing):
      - Only ``in_progress_status`` cards are judged — a dormant session behind a
        card elsewhere in the funnel is not the steward's active WIP.
      - A paused card (``blocked`` / ``needs-info``) is NEVER aged and never even
        appears in the report — parity with the governor's clock pause, so the
        liveness signal does not re-add aging the governor deliberately stops.
      - Dormancy is judged by ``last_activity_at`` ONLY, never ``status`` (which
        flips to idle between turns). A session with no ``last_activity_at`` (or
        gone from the list) cannot prove liveness, so it counts as dormant.
      - A card is ``dormant`` (the stall) only when it has mapped sessions and
        EVERY one is dormant; a single live session keeps it ``live``.
      - Only a VERIFIED (non-``title``) edge counts a session toward a card (m1):
        a spurious title ``#N`` (``smell#2`` -> ``#2``) is provisional per the
        confidence model and must never attach a session to an unrelated card
        and surface a false stall. A card backed only by title edges reads as
        ``no-session`` — parity with ``finish_session``'s provisional treatment.
    """
    # M7/SM-3: an archived session cannot hold active work, and a session absent
    # from the gathered list (archived sessions drop out of the default list, or
    # the page was truncated) cannot be asserted as a live stall — a stall needs
    # a KNOWN, non-archived session. Only such sessions count toward a card.
    known_rows: dict[str, SessionRow] = {
        r.conversation_id: r for r in session_rows if not r.archived
    }
    # m1/M7: only a VERIFIED (allowlisted, normalised) edge counts a session
    # toward a card. A title `#N` (the spurious `smell#2` -> `#2`) is provisional;
    # a malformed source (`"Title"`, `""`, `"llm-guess"`) is NOT verified either.
    issue_to_convs: dict[int, list[str]] = {}
    for e in edges:
        if _normalize_source(e.source) not in VERIFIED_SOURCES:
            continue
        if e.conversation_id not in known_rows:
            continue  # archived / unseen session: cannot stall a card (SM-3)
        convs = issue_to_convs.setdefault(e.issue_number, [])
        if e.conversation_id not in convs:
            convs.append(e.conversation_id)
    activity_by_conv: dict[str, datetime | None] = {
        conv: r.last_activity_at for conv, r in known_rows.items()
    }
    cutoff = _as_utc(now) - dormant_after  # m-4: coerce a naive `now`, never raise

    report = LivenessReport()
    for row in board_rows:
        if row.get("status") != in_progress_status:
            continue
        if pause_labels & _label_names(row.get("labels")):
            continue  # paused: clock is stopped, never a liveness stall (m-4)

        issue = row.get("issue_number")
        if issue is None:
            continue  # m-4: a card with no issue number cannot be judged
        convs = issue_to_convs.get(issue, [])
        if not convs:
            report.cards.append(
                CardLiveness(
                    issue_number=issue,  # type: ignore[arg-type]
                    status=in_progress_status,
                    liveness=LIVENESS_NO_SESSION,
                )
            )
            continue

        live: list[str] = []
        dormant: list[str] = []
        for conv in convs:
            la = activity_by_conv.get(conv)
            if la is not None and _as_utc(la) >= cutoff:
                live.append(conv)
            else:
                dormant.append(conv)
        report.cards.append(
            CardLiveness(
                issue_number=issue,  # type: ignore[arg-type]
                status=in_progress_status,
                liveness=LIVENESS_LIVE if live else LIVENESS_DORMANT,
                live_sessions=live,
                dormant_sessions=dormant,
            )
        )
    return report


# --- persistence (DuckDB) ----------------------------------------------------


def connect(db_path: str = DEFAULT_DB_PATH) -> duckdb.DuckDBPyConnection:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(db_path)


def ensure_schema(con: duckdb.DuckDBPyConnection) -> None:
    """Create our own tables only. Never create/alter ``flow_event``."""
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS session_bucket (
            conversation_id  TEXT PRIMARY KEY,
            bucket           TEXT NOT NULL,
            workspace        TEXT,
            title            TEXT,
            note             TEXT,
            first_classified TIMESTAMP NOT NULL,
            last_seen        TIMESTAMP NOT NULL
        )
        """
    )
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS session_edge (
            conversation_id TEXT NOT NULL,
            issue_number    INTEGER NOT NULL,
            source          TEXT NOT NULL,
            dev_link        TEXT,
            first_seen      TIMESTAMP NOT NULL,
            last_seen       TIMESTAMP NOT NULL,
            PRIMARY KEY (conversation_id, issue_number, source)
        )
        """
    )
    # Additive migration for a store created before the dev-link column existed
    # (the edge map is a rebuildable cache, but this avoids a needless rebuild).
    con.execute("ALTER TABLE session_edge ADD COLUMN IF NOT EXISTS dev_link TEXT")
    # The examined-at cursor (codex M8): conversation_ids already probed with a
    # bounded get_info, so a later sweep does not re-queue them.
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS session_examined (
            conversation_id TEXT PRIMARY KEY,
            examined_at     TIMESTAMP NOT NULL
        )
        """
    )


def persist(
    con: duckdb.DuckDBPyConnection,
    classification: Classification,
    *,
    now: datetime | None = None,
) -> None:
    """Upsert buckets + edges atomically. Idempotent; keeps first_* columns.

    Buckets, edges and the examined cursor are written inside ONE transaction
    (codex M16): if any row fails — e.g. an out-of-range issue number the
    bounds check somehow missed — the whole pass rolls back, so the store never
    ends with a mapped bucket whose edge was dropped.
    """
    ts = now or datetime.now(UTC)
    con.execute("BEGIN TRANSACTION")
    try:
        for b in classification.buckets:
            con.execute(
                """
                INSERT INTO session_bucket
                    (conversation_id, bucket, workspace, title, note,
                     first_classified, last_seen)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (conversation_id) DO UPDATE SET
                    bucket    = excluded.bucket,
                    workspace = excluded.workspace,
                    title     = excluded.title,
                    note      = excluded.note,
                    last_seen = excluded.last_seen
                """,
                [b.conversation_id, b.bucket, b.workspace, b.title, b.note, ts, ts],
            )
        for e in classification.edges:
            con.execute(
                """
                INSERT INTO session_edge
                    (conversation_id, issue_number, source, dev_link,
                     first_seen, last_seen)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT (conversation_id, issue_number, source) DO UPDATE SET
                    dev_link  = COALESCE(excluded.dev_link, session_edge.dev_link),
                    last_seen = excluded.last_seen
                """,
                [e.conversation_id, e.issue_number, e.source, e.dev_link, ts, ts],
            )
        for conv in classification.examined:
            con.execute(
                """
                INSERT INTO session_examined (conversation_id, examined_at)
                VALUES (?, ?)
                ON CONFLICT (conversation_id) DO UPDATE SET
                    examined_at = excluded.examined_at
                """,
                [conv, ts],
            )
    except Exception:
        con.execute("ROLLBACK")
        raise
    con.execute("COMMIT")


def load_buckets(con: duckdb.DuckDBPyConnection) -> list[BucketAssignment]:
    rows = con.execute(
        "SELECT conversation_id, bucket, workspace, title, note FROM session_bucket"
    ).fetchall()
    return [
        BucketAssignment(
            conversation_id=r[0],
            bucket=r[1],
            workspace=r[2],
            title=r[3],
            note=r[4] or "",
        )
        for r in rows
    ]


def load_edges(con: duckdb.DuckDBPyConnection) -> list[Edge]:
    rows = con.execute(
        "SELECT conversation_id, issue_number, source, dev_link FROM session_edge"
    ).fetchall()
    return [
        Edge(conversation_id=r[0], issue_number=r[1], source=r[2], dev_link=r[3])
        for r in rows
    ]


def load_examined(con: duckdb.DuckDBPyConnection) -> list[str]:
    """The examined-at cursor: conversation_ids a prior sweep already probed."""
    rows = con.execute("SELECT conversation_id FROM session_examined").fetchall()
    return [r[0] for r in rows]


def bucket_counts(con: duckdb.DuckDBPyConnection) -> dict[str, int]:
    rows = con.execute(
        "SELECT bucket, count(*) FROM session_bucket GROUP BY bucket"
    ).fetchall()
    return {r[0]: r[1] for r in rows}


# --- CLI ---------------------------------------------------------------------

app = typer.Typer(add_completion=False, help=__doc__)


def _read_rows(path: Path) -> list[SessionRow]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [SessionRow.model_validate(d) for d in data]


def _read_git(path: Path | None) -> list[GitSignal]:
    if path is None:
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return [GitSignal.model_validate(d) for d in data]


@app.command("classify")
def classify_cmd(
    rows: Annotated[
        Path, typer.Option("--rows", help="JSON array of cheap session rows")
    ],
    git: Annotated[
        Path | None, typer.Option("--git", help="JSON array of git signals")
    ] = None,
    db: Annotated[
        str, typer.Option("--db", help="DuckDB store path")
    ] = DEFAULT_DB_PATH,
    steward_id: Annotated[
        str | None,
        typer.Option(
            "--steward-id",
            help="the steward's own conversation_id (for created_by worker discovery)",
        ),
    ] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="classify but do not persist")
    ] = False,
    as_json: Annotated[
        bool, typer.Option("--json", help="print the Classification JSON")
    ] = False,
) -> None:
    """Classify agent-gathered rows + git signals, persist, print bucket counts."""
    session_rows = _read_rows(rows)
    git_signals = _read_git(git)
    con = connect(db)
    ensure_schema(con)
    result = classify(
        session_rows,
        git_signals,
        load_buckets(con),
        load_edges(con),
        steward_id=steward_id,
        prior_examined=load_examined(con),
    )
    if not dry_run:
        persist(con, result)
    counts = {MAPPED: 0, EXPRESSLY_UNMAPPED: 0, NOT_OURS: 0}
    counts.update(bucket_counts(con) if not dry_run else _count(result))
    summary = (
        f"mapped={counts.get(MAPPED, 0)} "
        f"expressly-unmapped={counts.get(EXPRESSLY_UNMAPPED, 0)} "
        f"not-ours={counts.get(NOT_OURS, 0)} "
        f"deferred/examine={len(result.examine)} "
        f"promotions={len(result.promotions)} "
        f"new-auto-unmapped={len(result.auto_unmapped)}"
    )
    if as_json:
        # m4: stdout must be PURE JSON so a machine consumer can parse it; the
        # human-readable count summary goes to stderr.
        typer.echo(result.model_dump_json(indent=2))
        typer.echo(summary, err=True)
    else:
        typer.echo(summary)
    con.close()


def _count(result: Classification) -> dict[str, int]:
    out: dict[str, int] = {}
    for b in result.buckets:
        out[b.bucket] = out.get(b.bucket, 0) + 1
    return out


@app.command()
def counts(
    db: Annotated[
        str, typer.Option("--db", help="DuckDB store path")
    ] = DEFAULT_DB_PATH,
) -> None:
    """Print the persisted bucket counts (zero list/MCP calls)."""
    con = connect(db)
    ensure_schema(con)
    c = bucket_counts(con)
    typer.echo(
        f"mapped={c.get(MAPPED, 0)} "
        f"expressly-unmapped={c.get(EXPRESSLY_UNMAPPED, 0)} "
        f"not-ours={c.get(NOT_OURS, 0)}"
    )
    con.close()


if __name__ == "__main__":
    app()
