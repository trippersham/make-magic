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
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import duckdb
import typer
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator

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
    """

    workspace: str
    issue_numbers: frozenset[int]
    kind: str  # 'commit' | 'branch' | 'pr'


class Edge(BaseModel):
    """A many-to-many (session, issue) edge."""

    conversation_id: str
    issue_number: int
    source: str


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
                    Edge(conversation_id=conv, issue_number=issue, source=source)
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
            result.edges.extend(
                Edge(conversation_id=conv, issue_number=i, source=SOURCE_STEWARD_SEED)
                for i in sorted(seed_issues_by_id.get(conv, set()))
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
            first_seen      TIMESTAMP NOT NULL,
            last_seen       TIMESTAMP NOT NULL,
            PRIMARY KEY (conversation_id, issue_number, source)
        )
        """
    )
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
                    (conversation_id, issue_number, source, first_seen, last_seen)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT (conversation_id, issue_number, source) DO UPDATE SET
                    last_seen = excluded.last_seen
                """,
                [e.conversation_id, e.issue_number, e.source, ts, ts],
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
        "SELECT conversation_id, issue_number, source FROM session_edge"
    ).fetchall()
    return [Edge(conversation_id=r[0], issue_number=r[1], source=r[2]) for r in rows]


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
