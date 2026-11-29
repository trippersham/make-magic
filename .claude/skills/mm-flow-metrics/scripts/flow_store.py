#!/usr/bin/env -S uv run --python 3.12 --with duckdb --with pydantic --with typer --script
#
# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "duckdb",
#     "pydantic",
#     "typer",
# ]
# [tool.uv]
# exclude-newer = "2026-11-25T00:00:00Z"
# ///
"""
Backlog Steward — append-only `flow_event` store + derived interval views.

NO AGENT CLOCK. This module only *appends timestamped facts* (idempotent by
`raw_id`) and *derives* every duration at query time from the views in
`views.sql`. The store lives EXTERNALLY at
`~/.local/share/backlog-steward/flow.duckdb` — never in the repo tree and
never in make-magic's product lake (`MAKE_MAGIC_DATA_DIR`).

Two ingest feeds (GitHub exposes the two transition types unevenly):
  * label pause  — GraphQL timeline replay of LabeledEvent/UnlabeledEvent for
                   `blocked`/`needs-info` (robust, replayable, idempotent).
  * Status poll  — snapshot each issue's current Status + updatedAt as a
                   `status` event (poll-only for v1; the
                   `ProjectV2ItemStatusChangedEvent` timeline is regressed —
                   see `count_status_changed` canary).

Usage:
    ./flow_store.py init                      # create the external store
    ./flow_store.py view aging_wip            # print a derived view
    ./flow_store.py sql "SELECT * FROM throughput"

Maintenance:
    uv add --script flow_store.py 'duckdb'
    uvx ruff check flow_store.py
    uvx ruff format flow_store.py

References:
    - PEP 723: https://peps.python.org/pep-0723/
    - research/metrics-data-layer.md (schema + interval SQL, used verbatim)
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import typer
from pydantic import BaseModel

DEFAULT_DB = Path.home() / ".local" / "share" / "backlog-steward" / "flow.duckdb"
_VIEWS_SQL = Path(__file__).with_name("views.sql")

# Labels that pause the aging / time-in-state clock (design §2).
PAUSE_LABELS = ("blocked", "needs-info")

# Sentinel state for a verified departure (Status cleared / card removed from the
# board). It closes the previously-open interval so the item stops being a stall
# candidate, and — like 'Done' — is excluded from aging (M6).
DEPARTED = "(cleared)"
TERMINAL_STATES = ("Done", DEPARTED)

# Supported derived views for the read-only `view` CLI (M10: never splice an
# arbitrary caller identifier into the FROM clause).
ALLOWED_VIEWS = (
    "status_interval",
    "blocked_interval",
    "blocked_merged",
    "time_in_state",
    "aging_wip",
    "cycle_time",
    "lead_time",
    "throughput",
    "cfd",
)

# `ingest_seq` is a monotonic insert sequence. The interval views break
# event_ts ties by it so equal-timestamp facts keep source order (M2). It is
# auto-populated by the sequence default and never supplied by the inserter.
SCHEMA = """
CREATE SEQUENCE IF NOT EXISTS flow_event_seq START 1;
CREATE TABLE IF NOT EXISTS flow_event (
  ingest_seq BIGINT DEFAULT nextval('flow_event_seq'),
  card_id BIGINT,
  item_node_id TEXT,
  event_ts TIMESTAMP,
  kind TEXT,          -- 'status'|'label'|'created'|'done'
  from_state TEXT,
  to_state TEXT,
  label TEXT,
  label_action TEXT,  -- 'added'|'removed'
  source TEXT,        -- 'webhook'|'timeline_replay'|'poll'
  raw_id TEXT PRIMARY KEY  -- delivery guid / event node id -> idempotent upsert
);
"""

_COLS = (
    "card_id",
    "item_node_id",
    "event_ts",
    "kind",
    "from_state",
    "to_state",
    "label",
    "label_action",
    "source",
    "raw_id",
)


class FlowEvent(BaseModel):
    """One immutable, timestamped fact. `raw_id` makes upsert idempotent."""

    raw_id: str
    kind: str  # 'status' | 'label' | 'created' | 'done'
    event_ts: datetime
    item_node_id: str
    card_id: int | None = None
    from_state: str | None = None
    to_state: str | None = None
    label: str | None = None
    label_action: str | None = None  # 'added' | 'removed'
    source: str | None = None  # 'webhook' | 'timeline_replay' | 'poll'

    def row(self) -> tuple[Any, ...]:
        return (
            self.card_id,
            self.item_node_id,
            self.event_ts,
            self.kind,
            self.from_state,
            self.to_state,
            self.label,
            self.label_action,
            self.source,
            self.raw_id,
        )


def _parse_ts(s: str) -> datetime:
    """ISO8601 (GitHub '...Z') -> naive UTC datetime for a TIMESTAMP column."""
    dt = datetime.fromisoformat(s)  # py3.11+ parses the trailing 'Z'
    if dt.tzinfo is not None:
        dt = dt.astimezone(UTC).replace(tzinfo=None)
    return dt


def connect(db_path: str | Path = DEFAULT_DB) -> duckdb.DuckDBPyConnection:
    """Open (creating dir + table + views) the external flow store. WRITABLE."""
    if db_path != ":memory:":
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path))
    con.execute(SCHEMA)
    con.execute(_VIEWS_SQL.read_text())
    return con


def connect_readonly(db_path: str | Path = DEFAULT_DB) -> duckdb.DuckDBPyConnection:
    """Open the store READ-ONLY for queries (M10).

    The table, macro and views must already be persisted by a prior `connect()`
    (e.g. `init`); a read-only connection runs no DDL and refuses every write,
    so the append-only promise no longer rests on caller discipline.
    """
    return duckdb.connect(str(db_path), read_only=True)


def check_view_name(name: str) -> str:
    """Validate a view identifier against the supported set (M10)."""
    if name not in ALLOWED_VIEWS:
        raise ValueError(
            f"unknown view {name!r}; expected one of {', '.join(ALLOWED_VIEWS)}"
        )
    return name


def upsert_events(con: duckdb.DuckDBPyConnection, events: list[FlowEvent]) -> int:
    """Idempotent insert keyed by raw_id. Returns count attempted."""
    if not events:
        return 0
    placeholders = ", ".join(["?"] * len(_COLS))
    sql = (
        f"INSERT INTO flow_event ({', '.join(_COLS)}) VALUES ({placeholders}) "
        "ON CONFLICT (raw_id) DO NOTHING"
    )
    con.executemany(sql, [e.row() for e in events])
    return len(events)


def events_from_status_poll(board_rows: list[dict[str, Any]]) -> list[FlowEvent]:
    """Snapshot current Status per issue as a `status` event.

    The identity and interval start come from the Status single-select field's
    OWN `updatedAt` (`status_updated_at`), NOT the issue's `updated_at` (B1):
    raw_id = poll:<item>:<status_updated_at>. Re-polling an unchanged status —
    even after an unrelated issue edit — is therefore a no-op, while a real
    status move (new field updatedAt) appends a new fact.
    """
    out: list[FlowEvent] = []
    for r in board_rows:
        status = r.get("status")
        stamp = r.get("status_updated_at")
        item = r.get("item_node_id")
        if not status or not stamp or not item:
            continue  # unset Status / missing stamp: nothing reliable to append
        out.append(
            FlowEvent(
                raw_id=f"poll:{item}:{stamp}",
                kind="status",
                event_ts=_parse_ts(stamp),
                item_node_id=item,
                card_id=r.get("issue_number"),
                to_state=status,
                source="poll",
            )
        )
    return out


def open_item_ids(con: duckdb.DuckDBPyConnection) -> list[str]:
    """item_node_ids currently open (non-terminal) — the stall candidates (M6)."""
    rows = con.execute(
        "SELECT item_node_id FROM aging_wip ORDER BY item_node_id"
    ).fetchall()
    return [r[0] for r in rows]


def events_from_departures(
    prior_open_items: list[str],
    board_rows: list[dict[str, Any]],
    poll_ts: str,
) -> list[FlowEvent]:
    """Close intervals for items that left the board / had Status cleared (M6).

    Call this only after a VERIFIED complete poll. Any previously-open item no
    longer carrying a Status in `board_rows` gets one terminal `DEPARTED`
    status fact stamped at `poll_ts`, which closes its open interval so it stops
    aging. raw_id is poll-scoped, so it is idempotent and never re-fires once
    the item is closed.
    """
    present = {
        r.get("item_node_id")
        for r in board_rows
        if r.get("status") and r.get("item_node_id")
    }
    out: list[FlowEvent] = []
    for item in prior_open_items:
        if item in present:
            continue
        out.append(
            FlowEvent(
                raw_id=f"depart:{item}:{poll_ts}",
                kind="status",
                event_ts=_parse_ts(poll_ts),
                item_node_id=item,
                to_state=DEPARTED,
                source="poll",
            )
        )
    return out


def events_from_labels(
    timeline: dict[str, list[dict[str, Any]]],
    item_node_by_number: dict[int, str] | None = None,
) -> list[FlowEvent]:
    """Parse LabeledEvent/UnlabeledEvent for pause labels into label events.

    `timeline` maps issue-number (str) -> list of timeline nodes. raw_id = the
    event node id, so replay is idempotent and drift-proof.
    """
    item_node_by_number = item_node_by_number or {}
    out: list[FlowEvent] = []
    for num_str, nodes in timeline.items():
        num = int(num_str)
        item = item_node_by_number.get(num)
        if item is None:
            # m3: no project-item mapping -> skip rather than store under the
            # issue-number string, which raw_id idempotency would then lock in.
            continue
        for node in nodes:
            typ = node.get("__typename")
            if typ == "LabeledEvent":
                action = "added"
            elif typ == "UnlabeledEvent":
                action = "removed"
            else:
                continue
            label = (node.get("label") or {}).get("name")
            if label not in PAUSE_LABELS:
                continue
            out.append(
                FlowEvent(
                    raw_id=node["id"],
                    kind="label",
                    event_ts=_parse_ts(node["createdAt"]),
                    item_node_id=item,
                    card_id=num,
                    label=label,
                    label_action=action,
                    source="timeline_replay",
                )
            )
    return out


def count_status_changed(timeline: dict[str, list[dict[str, Any]]]) -> int:
    """Status-regression canary: count REAL status TRANSITIONS in the timeline.

    Only ProjectV2ItemStatusChangedEvent nodes with a non-empty
    `previousStatus` count. Initial board-placement also fires this event but
    with `previousStatus == ""` (observed live 2026-11-25) — counting raw
    presence is a false positive for "regression resolved".

    Zero today => transitions are still unwritten (community #209484, regressed
    since 2026-09-24); stay on Status polling. When this goes non-zero, Status
    can switch from poll to drift-proof timeline replay with no schema change
    (design §4, Phase 4.3).
    """
    return sum(
        1
        for nodes in timeline.values()
        for n in nodes
        if n.get("__typename") == "ProjectV2ItemStatusChangedEvent"
        and (n.get("previousStatus") or "")
    )


# --------------------------------------------------------------------------- CLI
app = typer.Typer(add_completion=False, help="Backlog Steward flow-event store.")


@app.command()
def init(db: str = str(DEFAULT_DB)) -> None:
    """Create the external store, table, and views."""
    con = connect(db)
    con.close()
    typer.echo(f"initialized {db}")


@app.command()
def view(name: str, db: str = str(DEFAULT_DB)) -> None:
    """Print a derived view (e.g. aging_wip, throughput, time_in_state)."""
    try:
        name = check_view_name(name)
    except ValueError as e:
        raise typer.BadParameter(str(e)) from e
    con = connect_readonly(db)
    try:
        con.sql(f"SELECT * FROM {name}").show()
    finally:
        con.close()


@app.command()
def sql(query: str, db: str = str(DEFAULT_DB)) -> None:
    """Run a read-only query and print the result."""
    con = connect_readonly(db)
    try:
        con.sql(query).show()
    finally:
        con.close()


if __name__ == "__main__":
    app()
