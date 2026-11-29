#!/usr/bin/env -S uv run --python 3.12 --with pytest --with duckdb --with pydantic --with typer --script
#
# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "pytest",
#     "duckdb",
#     "pydantic",
#     "typer",
# ]
# [tool.uv]
# exclude-newer = "2026-11-25T00:00:00Z"
# ///
"""
Offline, deterministic tests for the backlog-steward flow_event store and
its derived interval views.

The highest-value proof here is **time-in-state MINUS blocked**: a status
interval's active duration must subtract the union of overlapping
`blocked`/`needs-info` label intervals. Every test uses synthetic rows and a
pinned `steward_now()` macro so no clock and no network enter the suite.

Usage:
    uv run .../test_flow_store.py            # via the shebang / pytest
    uv run --with pytest --with duckdb --with pydantic --with typer \
        pytest .claude/skills/mm-flow-metrics/scripts/test_flow_store.py

Maintenance:
    uvx ruff check test_flow_store.py
    uvx ruff format test_flow_store.py

References:
    - PEP 723: https://peps.python.org/pep-0723/
    - research/metrics-data-layer.md (schema + interval SQL)
"""

from __future__ import annotations

from datetime import datetime

import duckdb
import pytest

import flow_store as fs

DAY = 86400.0

# A frozen "now" so open-interval / aging math is deterministic offline.
FROZEN_NOW = "2026-01-10 00:00:00"


def _ts(s: str) -> datetime:
    return datetime.fromisoformat(s)


@pytest.fixture
def con():
    """In-memory store with views loaded and a pinned steward_now()."""
    c = fs.connect(":memory:")
    c.execute(f"CREATE OR REPLACE MACRO steward_now() AS TIMESTAMP '{FROZEN_NOW}'")
    yield c
    c.close()


def _status(
    item: str, ts: str, to_state: str, raw_id: str, card_id: int = 1
) -> fs.FlowEvent:
    return fs.FlowEvent(
        card_id=card_id,
        item_node_id=item,
        event_ts=_ts(ts),
        kind="status",
        to_state=to_state,
        source="poll",
        raw_id=raw_id,
    )


def _label(item: str, ts: str, label: str, action: str, raw_id: str) -> fs.FlowEvent:
    return fs.FlowEvent(
        card_id=1,
        item_node_id=item,
        event_ts=_ts(ts),
        kind="label",
        label=label,
        label_action=action,
        source="timeline_replay",
        raw_id=raw_id,
    )


def _created(item: str, ts: str, raw_id: str) -> fs.FlowEvent:
    return fs.FlowEvent(
        card_id=1,
        item_node_id=item,
        event_ts=_ts(ts),
        kind="created",
        source="timeline_replay",
        raw_id=raw_id,
    )


def test_idempotent_upsert_same_raw_id_is_one_row(con):
    ev = _status("I1", "2026-01-02 00:00:00", "In Progress", raw_id="poll:I1:1")
    fs.upsert_events(con, [ev])
    fs.upsert_events(con, [ev])  # replay / re-poll
    n = con.execute("SELECT COUNT(*) FROM flow_event").fetchone()[0]
    assert n == 1


def test_time_in_state_subtracts_blocked_overlap(con):
    # In Progress Jan2 -> Done Jan6 = 4 days gross; blocked Jan3->Jan4 = 1 day.
    fs.upsert_events(
        con,
        [
            _created("I1", "2026-01-01 00:00:00", "c1"),
            _status("I1", "2026-01-02 00:00:00", "In Progress", "s1"),
            _label("I1", "2026-01-03 00:00:00", "blocked", "added", "l1"),
            _label("I1", "2026-01-04 00:00:00", "blocked", "removed", "l2"),
            _status("I1", "2026-01-06 00:00:00", "Done", "s2"),
        ],
    )
    row = con.execute(
        "SELECT gross_secs, net_secs FROM time_in_state "
        "WHERE item_node_id='I1' AND state='In Progress'"
    ).fetchone()
    gross, net = row
    assert gross == pytest.approx(4 * DAY)
    assert net == pytest.approx(3 * DAY)


def test_overlapping_blocked_and_needs_info_union_not_double_counted(con):
    # In Progress Jan2 -> Done Jan10; blocked Jan3-Jan5 overlaps needs-info Jan4-Jan6.
    # Union of the pause = Jan3 -> Jan6 = 3 days (NOT 2+2=4).
    fs.upsert_events(
        con,
        [
            _status("I2", "2026-01-02 00:00:00", "In Progress", "s1"),
            _label("I2", "2026-01-03 00:00:00", "blocked", "added", "l1"),
            _label("I2", "2026-01-05 00:00:00", "blocked", "removed", "l2"),
            _label("I2", "2026-01-04 00:00:00", "needs-info", "added", "l3"),
            _label("I2", "2026-01-06 00:00:00", "needs-info", "removed", "l4"),
            _status("I2", "2026-01-10 00:00:00", "Done", "s2"),
        ],
    )
    row = con.execute(
        "SELECT gross_secs, net_secs FROM time_in_state "
        "WHERE item_node_id='I2' AND state='In Progress'"
    ).fetchone()
    gross, net = row
    assert gross == pytest.approx(8 * DAY)
    assert net == pytest.approx(5 * DAY)  # 8 - 3 (union), not 8 - 4


def test_aging_wip_is_open_interval_active_secs(con):
    # Open In Progress since Jan5, frozen now Jan10 => 5 days gross.
    # blocked Jan6->Jan7 => 1 day; active aging = 4 days.
    fs.upsert_events(
        con,
        [
            _status("I3", "2026-01-05 00:00:00", "In Progress", "s1"),
            _label("I3", "2026-01-06 00:00:00", "blocked", "added", "l1"),
            _label("I3", "2026-01-07 00:00:00", "blocked", "removed", "l2"),
        ],
    )
    row = con.execute(
        "SELECT gross_secs, net_secs FROM aging_wip WHERE item_node_id='I3'"
    ).fetchone()
    gross, net = row
    assert gross == pytest.approx(5 * DAY)
    assert net == pytest.approx(4 * DAY)


def test_aging_wip_excludes_done_items(con):
    fs.upsert_events(
        con,
        [
            _status("I4", "2026-01-02 00:00:00", "In Progress", "s1"),
            _status("I4", "2026-01-03 00:00:00", "Done", "s2"),
        ],
    )
    rows = con.execute("SELECT * FROM aging_wip WHERE item_node_id='I4'").fetchall()
    assert rows == []


def test_cycle_time_first_active_to_done_minus_blocked(con):
    fs.upsert_events(
        con,
        [
            _created("I5", "2026-01-01 00:00:00", "c1"),
            _status("I5", "2026-01-02 00:00:00", "In Progress", "s1"),
            _label("I5", "2026-01-03 00:00:00", "blocked", "added", "l1"),
            _label("I5", "2026-01-04 00:00:00", "blocked", "removed", "l2"),
            _status("I5", "2026-01-06 00:00:00", "Done", "s2"),
        ],
    )
    row = con.execute(
        "SELECT gross_secs, net_secs FROM cycle_time WHERE item_node_id='I5'"
    ).fetchone()
    gross, net = row
    assert gross == pytest.approx(4 * DAY)
    assert net == pytest.approx(3 * DAY)


def test_lead_time_done_minus_created(con):
    fs.upsert_events(
        con,
        [
            _created("I6", "2026-01-01 00:00:00", "c1"),
            _status("I6", "2026-01-02 00:00:00", "In Progress", "s1"),
            _status("I6", "2026-01-06 00:00:00", "Done", "s2"),
        ],
    )
    (lead,) = con.execute(
        "SELECT lead_secs FROM lead_time WHERE item_node_id='I6'"
    ).fetchone()
    assert lead == pytest.approx(5 * DAY)


def test_throughput_counts_done_per_week(con):
    fs.upsert_events(
        con,
        [
            _status("A", "2026-01-05 00:00:00", "Done", "s1"),  # week of Jan5 (Mon)
            _status("B", "2026-01-06 00:00:00", "Done", "s2"),
            _status("C", "2026-01-13 00:00:00", "Done", "s3"),  # next week
        ],
    )
    rows = con.execute("SELECT done_count FROM throughput ORDER BY week").fetchall()
    assert [r[0] for r in rows] == [2, 1]


def test_status_regression_canary_counts_only_real_transitions():
    # The canary must count only REAL status transitions (non-empty
    # previousStatus). Initial board-placement fires a
    # ProjectV2ItemStatusChangedEvent with previousStatus="" — a false
    # positive for "regression resolved" (observed live 2026-11-25).
    empty = {"123": []}
    assert fs.count_status_changed(empty) == 0
    timeline = {
        "123": [
            # initial placement: Inbox from nothing -> NOT a transition
            {
                "__typename": "ProjectV2ItemStatusChangedEvent",
                "createdAt": "2026-01-01T00:00:00Z",
                "previousStatus": "",
                "status": "Inbox",
            },
            {"__typename": "LabeledEvent", "createdAt": "2026-01-02T00:00:00Z"},
        ],
        "124": [
            # a real move: Inbox -> In Progress
            {
                "__typename": "ProjectV2ItemStatusChangedEvent",
                "createdAt": "2026-01-03T00:00:00Z",
                "previousStatus": "Inbox",
                "status": "In Progress",
            },
        ],
    }
    assert fs.count_status_changed(timeline) == 1


def test_events_from_status_poll_is_idempotent_on_unchanged_updatedat(con):
    board_rows = [
        {
            "item_node_id": "N1",
            "issue_number": 10,
            "status": "Inbox",
            "status_updated_at": "2026-01-02T00:00:00Z",
            "updated_at": "2026-01-02T00:00:00Z",
        },
    ]
    evs1 = fs.events_from_status_poll(board_rows)
    evs2 = fs.events_from_status_poll(board_rows)
    fs.upsert_events(con, evs1)
    fs.upsert_events(con, evs2)  # same updatedAt => same raw_id => no new row
    n = con.execute("SELECT COUNT(*) FROM flow_event WHERE kind='status'").fetchone()[0]
    assert n == 1


def test_status_poll_identity_ignores_issue_updatedat(con):
    # B1: the poll identity + interval start must come from the Status field's
    # OWN updatedAt, NOT the issue's. An unrelated issue edit bumps the issue
    # updatedAt but leaves the status unchanged; it must NOT append a new event
    # nor reset aging.
    poll1 = [
        {
            "item_node_id": "N1",
            "issue_number": 10,
            "status": "In Progress",
            "status_updated_at": "2026-01-05T00:00:00Z",
            "updated_at": "2026-01-05T00:00:00Z",
        }
    ]
    # Same status, but the ISSUE was edited later (updated_at advances).
    poll2 = [
        {
            "item_node_id": "N1",
            "issue_number": 10,
            "status": "In Progress",
            "status_updated_at": "2026-01-05T00:00:00Z",
            "updated_at": "2026-01-09T00:00:00Z",
        }
    ]
    fs.upsert_events(con, fs.events_from_status_poll(poll1))
    fs.upsert_events(con, fs.events_from_status_poll(poll2))
    n = con.execute("SELECT COUNT(*) FROM flow_event WHERE kind='status'").fetchone()[0]
    assert n == 1  # the issue edit did not forge a second status fact
    (start, gross) = con.execute(
        "SELECT state_start, gross_secs FROM aging_wip WHERE item_node_id='N1'"
    ).fetchone()
    assert str(start) == "2026-01-05 00:00:00"  # aging anchored to the status move
    assert gross == pytest.approx(5 * DAY)  # Jan5 -> frozen now Jan10


def test_adjacent_unchanged_state_collapses_to_one_interval(con):
    # B1: re-stamping the SAME state (status field updatedAt moved, value did
    # not) must collapse into one interval starting at the FIRST observation,
    # not reset aging at the later one.
    fs.upsert_events(
        con,
        [
            _status("N1", "2026-01-05 00:00:00", "In Progress", "s1"),
            _status("N1", "2026-01-08 00:00:00", "In Progress", "s2"),
        ],
    )
    rows = con.execute(
        "SELECT state_start, gross_secs FROM aging_wip WHERE item_node_id='N1'"
    ).fetchall()
    assert len(rows) == 1  # one collapsed interval, not two
    start, gross = rows[0]
    assert str(start) == "2026-01-05 00:00:00"
    assert gross == pytest.approx(5 * DAY)  # Jan5 -> Jan10, NOT reset to Jan8


def test_aging_non_negative_on_non_utc_connection():
    # M1: steward_now() must use one UTC basis so a non-UTC DuckDB session does
    # not produce negative ages. No pinned macro here — exercise the default.
    from datetime import UTC, datetime, timedelta

    c = fs.connect(":memory:")
    try:
        c.execute("SET TimeZone='America/New_York'")
        start = (datetime.now(UTC) - timedelta(hours=1)).replace(tzinfo=None)
        fs.upsert_events(
            c,
            [
                fs.FlowEvent(
                    card_id=1,
                    item_node_id="N1",
                    event_ts=start,
                    kind="status",
                    to_state="In Progress",
                    source="poll",
                    raw_id="s1",
                )
            ],
        )
        (gross,) = c.execute(
            "SELECT gross_secs FROM aging_wip WHERE item_node_id='N1'"
        ).fetchone()
        assert gross >= 0
        assert gross == pytest.approx(3600, abs=120)  # ~1 hour, not 1h - 5h
    finally:
        c.close()


def test_tied_timestamp_status_events_preserve_insertion_order(con):
    # M2: two status facts with the SAME timestamp must resolve by source
    # insertion order (a monotonic sequence), not arbitrarily.
    fs.upsert_events(
        con,
        [
            _status("N1", "2026-01-05 00:00:00", "In Progress", "s1"),
            _status("N1", "2026-01-05 00:00:00", "Done", "s2"),
        ],
    )
    (state,) = con.execute(
        "SELECT state FROM status_interval WHERE item_node_id='N1' AND is_current"
    ).fetchone()
    assert state == "Done"  # last inserted wins


def test_tied_timestamp_reversed_insertion_is_stable(con):
    fs.upsert_events(
        con,
        [
            _status("N1", "2026-01-05 00:00:00", "Done", "s1"),
            _status("N1", "2026-01-05 00:00:00", "In Progress", "s2"),
        ],
    )
    (state,) = con.execute(
        "SELECT state FROM status_interval WHERE item_node_id='N1' AND is_current"
    ).fetchone()
    assert state == "In Progress"  # last inserted wins, stably


def test_throughput_counts_distinct_completion_not_reobservations(con):
    # M4: re-observing Done must not inflate throughput.
    fs.upsert_events(
        con,
        [
            _status("A", "2026-01-05 00:00:00", "In Progress", "s0"),
            _status("A", "2026-01-06 00:00:00", "Done", "s1"),
            # a later re-poll re-stamps Done with a new identity/timestamp
            _status("A", "2026-01-07 00:00:00", "Done", "s2"),
        ],
    )
    rows = con.execute("SELECT done_count FROM throughput").fetchall()
    assert sum(r[0] for r in rows) == 1  # one completed item, not two


def test_cycle_time_no_negative_on_reopen(con):
    # M5: an out-of-order first Done before the active start must not yield a
    # negative cycle; match completion to the corresponding (following) start.
    fs.upsert_events(
        con,
        [
            _status("R1", "2026-01-01 00:00:00", "Done", "s0"),  # stray early Done
            _status("R1", "2026-01-01 00:00:10", "In Progress", "s1"),
            _status("R1", "2026-01-01 00:01:20", "Done", "s2"),  # real completion
        ],
    )
    (gross,) = con.execute(
        "SELECT gross_secs FROM cycle_time WHERE item_node_id='R1'"
    ).fetchone()
    assert gross == pytest.approx(70.0)  # 00:00:10 -> 00:01:20, never negative


def test_cfd_samples_each_item_once_per_day(con):
    # M3: the CFD must sample each item once at a daily cutoff, not count every
    # interval touching a day (which double-counts a same-day move + re-poll).
    fs.upsert_events(
        con,
        [
            _status("C1", "2026-01-05 00:00:00", "Inbox", "s1"),
            _status("C1", "2026-01-06 00:00:00", "In Progress", "s2"),
            _status("C1", "2026-01-07 00:00:00", "Done", "s3"),
            _status("C1", "2026-01-07 06:00:00", "Done", "s4"),  # re-observation
        ],
    )
    per_day = con.execute(
        "SELECT day, SUM(cards) FROM cfd GROUP BY day ORDER BY day"
    ).fetchall()
    # exactly one item sampled on every day of the spine
    assert all(total == 1 for _, total in per_day)


def test_cleared_status_departure_closes_open_interval(con):
    # M6: when a verified poll shows a previously-open item cleared/removed, a
    # departure fact must close the interval so it stops being a stall candidate.
    fs.upsert_events(con, [_status("D1", "2026-01-05 00:00:00", "In Progress", "s1")])
    assert fs.open_item_ids(con) == ["D1"]
    # next complete poll no longer lists D1 (card removed / status cleared)
    deps = fs.events_from_departures(
        fs.open_item_ids(con), board_rows=[], poll_ts="2026-01-09T00:00:00Z"
    )
    fs.upsert_events(con, deps)
    assert (
        con.execute("SELECT * FROM aging_wip WHERE item_node_id='D1'").fetchall() == []
    )


def test_departure_not_emitted_while_item_still_present(con):
    fs.upsert_events(con, [_status("D2", "2026-01-05 00:00:00", "In Progress", "s1")])
    board = [{"item_node_id": "D2", "status": "In Progress"}]
    deps = fs.events_from_departures(
        fs.open_item_ids(con), board_rows=board, poll_ts="2026-01-09T00:00:00Z"
    )
    assert deps == []


def test_sql_and_view_connections_are_read_only(tmp_path):
    # M10: the query CLI claims read-only; its connection must refuse writes.
    db = str(tmp_path / "flow.duckdb")
    fs.connect(db).close()  # init writable once
    ro = fs.connect_readonly(db)
    try:
        with pytest.raises(duckdb.Error):
            ro.execute("CREATE TABLE review_canary(n INTEGER)")
    finally:
        ro.close()


def test_view_name_restricted_to_known_identifiers():
    # M10: `view` must only accept supported view identifiers, never arbitrary
    # SQL spliced into the FROM clause.
    with pytest.raises(ValueError):
        fs.check_view_name("flow_event; DROP TABLE flow_event")
    assert fs.check_view_name("aging_wip") == "aging_wip"


def test_events_from_labels_skips_unresolved_without_node_map(con):
    # m3: with no project-item mapping, a label must be skipped rather than
    # stored under the issue-number string (which raw_id idempotency then locks
    # in, blocking later repair).
    timeline = {
        "10": [
            {
                "__typename": "LabeledEvent",
                "id": "LE1",
                "createdAt": "2026-01-03T00:00:00Z",
                "label": {"name": "blocked"},
            }
        ]
    }
    evs = fs.events_from_labels(timeline, item_node_by_number={})
    assert evs == []


def test_events_from_labels_parses_blocked_only(con):
    timeline = {
        "10": [
            {
                "__typename": "LabeledEvent",
                "id": "LE1",
                "createdAt": "2026-01-03T00:00:00Z",
                "label": {"name": "blocked"},
            },
            {
                "__typename": "UnlabeledEvent",
                "id": "UE1",
                "createdAt": "2026-01-04T00:00:00Z",
                "label": {"name": "blocked"},
            },
            {
                "__typename": "LabeledEvent",
                "id": "LE2",
                "createdAt": "2026-01-05T00:00:00Z",
                "label": {"name": "enhancement"},  # not a pause label -> ignored
            },
        ]
    }
    evs = fs.events_from_labels(timeline, item_node_by_number={10: "N10"})
    assert len(evs) == 2
    assert {e.label_action for e in evs} == {"added", "removed"}
    assert all(e.label == "blocked" for e in evs)
    assert all(e.item_node_id == "N10" for e in evs)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
