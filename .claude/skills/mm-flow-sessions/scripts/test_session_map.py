#!/usr/bin/env -S uv run --python 3.12 --script
#
# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "pytest",
#     "pydantic",
#     "duckdb",
#     "typer",
# ]
# [tool.uv]
# exclude-newer = "2026-11-25T00:00:00Z"
# ///
"""Offline, deterministic tests for the session-map classifier + persistence.

These tests are the TDD unit for ``session_map.py``. They never call omnigent
MCP tools; they feed synthetic cheap-rows + synthetic git signals through the
pure classifier and assert the 3-bucket model, many-to-many edges, stickiness,
passive promotion, the never-query invariant, and a DuckDB round-trip that
coexists with the other agent's ``flow_event`` table.

Usage:
    ./test_session_map.py
    uv run test_session_map.py

Maintenance:
    uv add --script test_session_map.py 'package-name'
    uvx ruff format test_session_map.py
    uvx ruff check test_session_map.py

References:
    - PEP 723: https://peps.python.org/pep-0723/
    - uv scripts: https://docs.astral.sh/uv/guides/scripts/
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import duckdb
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import session_map as sm

NOW = datetime(2026, 11, 25, 12, 0, 0, tzinfo=UTC)
REPO_ROOTS = (
    "/Users/trippwickersham/Code/magic-tools",
    "/Users/trippwickersham/Code/magic-tools-worktrees",
)


def row(conv: str, **kw: object) -> sm.SessionRow:
    return sm.SessionRow(conversation_id=conv, **kw)  # type: ignore[arg-type]


def classify(rows, git_signals=(), prior_buckets=(), prior_edges=(), **kw):
    kw.setdefault("repo_roots", REPO_ROOTS)
    kw.setdefault("steward_id", "steward-conv")
    return sm.classify(
        list(rows),
        list(git_signals),
        list(prior_buckets),
        list(prior_edges),
        **kw,
    )


def bucket_of(result: sm.Classification, conv: str) -> str | None:
    for b in result.buckets:
        if b.conversation_id == conv:
            return b.bucket
    return None


# --- extract_issue_refs ------------------------------------------------------


def test_extract_bare_hash():
    assert sm.extract_issue_refs("work on #45") == frozenset({45})


def test_extract_closes_and_part_of():
    text = "Closes #12 and Part of #7"
    assert sm.extract_issue_refs(text) == frozenset({12, 7})


def test_extract_multiple_and_dedupe():
    assert sm.extract_issue_refs("#3 #3 #10") == frozenset({3, 10})


def test_extract_none_and_empty():
    assert sm.extract_issue_refs(None) == frozenset()
    assert sm.extract_issue_refs("no issues here") == frozenset()


# --- 3-bucket assignment -----------------------------------------------------


def test_mapped_from_title_issue():
    r = row("c1", title="feat/thing (#45)", workspace=f"{REPO_ROOTS[1]}/wt-a")
    result = classify([r], now=NOW)
    assert bucket_of(result, "c1") == sm.MAPPED
    assert any(e.issue_number == 45 for e in result.edges)


def test_not_ours_from_outside_workspace():
    r = row("c2", title="random project", workspace="/Users/trippwickersham/other/repo")
    result = classify([r], now=NOW)
    assert bucket_of(result, "c2") == sm.NOT_OURS


def test_expressly_unmapped_from_in_repo_no_issue():
    r = row("c3", title="exploring proxies", workspace=f"{REPO_ROOTS[0]}")
    result = classify([r], now=NOW)
    assert bucket_of(result, "c3") == sm.EXPRESSLY_UNMAPPED
    assert "c3" in result.auto_unmapped


def test_repo_root_prefix_is_not_confused_with_worktrees():
    # magic-tools is a string-prefix of magic-tools-worktrees; both are "ours"
    # but a sibling like magic-tools-evil must NOT count as ours.
    r = row("c4", title="t", workspace="/Users/trippwickersham/Code/magic-tools-evil/x")
    result = classify([r], now=NOW)
    assert bucket_of(result, "c4") == sm.NOT_OURS


def test_unknown_workspace_no_issue_online_is_deferred_not_bucketed():
    # An ONLINE unknown-workspace session with no issue signal is deferred to a
    # bounded read-only get_info (not bucketed blind). Offline unknowns are a
    # separate case (never examined — see the cost-contract regression below).
    r = row("c5", title="mystery", workspace=None, runner_online=True)
    result = classify([r], now=NOW)
    assert bucket_of(result, "c5") is None
    assert any(x.conversation_id == "c5" for x in result.examine)


# --- many-to-many edges ------------------------------------------------------


def test_one_session_two_issues():
    r = row("c6", title="combo #12 #13", workspace=f"{REPO_ROOTS[0]}")
    result = classify([r], now=NOW)
    issues = {e.issue_number for e in result.edges if e.conversation_id == "c6"}
    assert issues == {12, 13}


def test_two_sessions_one_issue():
    rows = [
        row("c7", title="part a #20", workspace=f"{REPO_ROOTS[0]}"),
        row("c8", title="part b #20", workspace=f"{REPO_ROOTS[0]}"),
    ]
    result = classify(rows, now=NOW)
    convs = {e.conversation_id for e in result.edges if e.issue_number == 20}
    assert convs == {"c7", "c8"}


# --- stickiness --------------------------------------------------------------


def test_rerun_does_not_reflag_expressly_unmapped():
    r = row("c9", title="design session", workspace=f"{REPO_ROOTS[0]}")
    first = classify([r], now=NOW)
    assert "c9" in first.auto_unmapped
    second = classify([r], prior_buckets=first.buckets, now=NOW)
    assert bucket_of(second, "c9") == sm.EXPRESSLY_UNMAPPED
    assert "c9" not in second.auto_unmapped


def test_sticky_unmapped_is_never_examined_again():
    r = row("c10", title="adhoc", workspace=f"{REPO_ROOTS[0]}")
    first = classify([r], now=NOW)
    second = classify([r], prior_buckets=first.buckets, now=NOW)
    assert not any(x.conversation_id == "c10" for x in second.examine)


def test_not_ours_stays_not_ours():
    r = row("c11", title="other", workspace="/tmp/elsewhere")
    first = classify([r], now=NOW)
    assert bucket_of(first, "c11") == sm.NOT_OURS
    second = classify([r], prior_buckets=first.buckets, now=NOW)
    assert bucket_of(second, "c11") == sm.NOT_OURS


# --- passive self-correction -------------------------------------------------


def test_promote_unmapped_via_git_commit_signal():
    ws = f"{REPO_ROOTS[1]}/wt-b"
    r = row("c12", title="ad-hoc build", workspace=ws)
    first = classify([r], now=NOW)
    assert bucket_of(first, "c12") == sm.EXPRESSLY_UNMAPPED

    signal = sm.GitSignal(workspace=ws, issue_numbers={88}, kind="commit")
    second = classify([r], git_signals=[signal], prior_buckets=first.buckets, now=NOW)
    assert bucket_of(second, "c12") == sm.MAPPED
    assert "c12" in second.promotions
    assert any(
        e.conversation_id == "c12" and e.issue_number == 88 for e in second.edges
    )


def test_promotion_uses_prior_workspace_when_row_workspace_absent():
    ws = f"{REPO_ROOTS[1]}/wt-c"
    r1 = row("c13", title="adhoc", workspace=ws)
    first = classify([r1], now=NOW)
    # later list pass row has no workspace (offline, cheap row); prior holds it
    r2 = row("c13", title="adhoc", workspace=None)
    signal = sm.GitSignal(workspace=ws, issue_numbers={5}, kind="branch")
    second = classify([r2], git_signals=[signal], prior_buckets=first.buckets, now=NOW)
    assert bucket_of(second, "c13") == sm.MAPPED


# --- the never-query invariant ----------------------------------------------


def test_classifier_never_emits_a_session_query_action():
    rows = [
        row("q1", title="mystery", workspace=None),
        row("q2", title="#9", workspace=f"{REPO_ROOTS[0]}"),
        row("q3", title="adhoc", workspace=f"{REPO_ROOTS[0]}"),
    ]
    result = classify(rows, now=NOW)
    # every examine request is a read-only get_info; nothing interrogates
    assert all(x.kind == "get_info" for x in result.examine)
    forbidden = {"message", "get_history", "send"}
    assert all(x.kind not in forbidden for x in result.examine)


def test_examine_budget_prioritises_online_sessions():
    rows = [
        row("off1", workspace=None, runner_online=False),
        row("on1", workspace=None, runner_online=True),
        row("off2", workspace=None, runner_online=False),
    ]
    result = classify(rows, max_examine=1, now=NOW)
    assert [x.conversation_id for x in result.examine] == ["on1"]


# --- steward-owned workers ---------------------------------------------------


def test_steward_seeded_edge_maps_without_title_or_git():
    # the steward created c14 seeded with issue 30 (a prior steward-seed edge)
    r = row("c14", title="worker", workspace=None, created_by_session_id="steward-conv")
    seed = sm.Edge(conversation_id="c14", issue_number=30, source="steward-seed")
    result = classify([r], prior_edges=[seed], now=NOW)
    assert bucket_of(result, "c14") == sm.MAPPED
    assert any(e.issue_number == 30 for e in result.edges if e.conversation_id == "c14")


# --- persistence round-trip --------------------------------------------------


def test_persist_and_reload_round_trip(tmp_path: Path):
    db = tmp_path / "flow.duckdb"
    rows = [
        row("p1", title="a #1 #2", workspace=f"{REPO_ROOTS[0]}"),
        row("p2", title="adhoc", workspace=f"{REPO_ROOTS[0]}"),
        row("p3", title="x", workspace="/tmp/outside"),
    ]
    result = classify(rows, now=NOW)
    con = sm.connect(str(db))
    sm.ensure_schema(con)
    sm.persist(con, result, now=NOW)

    counts = sm.bucket_counts(con)
    assert counts[sm.MAPPED] == 1
    assert counts[sm.EXPRESSLY_UNMAPPED] == 1
    assert counts[sm.NOT_OURS] == 1

    edges = sm.load_edges(con)
    p1_issues = {e.issue_number for e in edges if e.conversation_id == "p1"}
    assert p1_issues == {1, 2}
    con.close()


def test_persist_is_idempotent(tmp_path: Path):
    db = tmp_path / "flow.duckdb"
    r = row("i1", title="a #1", workspace=f"{REPO_ROOTS[0]}")
    result = classify([r], now=NOW)
    con = sm.connect(str(db))
    sm.ensure_schema(con)
    sm.persist(con, result, now=NOW)
    sm.persist(con, result, now=NOW)
    assert sm.bucket_counts(con)[sm.MAPPED] == 1
    assert len([e for e in sm.load_edges(con) if e.conversation_id == "i1"]) == 1
    con.close()


def test_persist_coexists_with_flow_event_table(tmp_path: Path):
    db = tmp_path / "flow.duckdb"
    con = duckdb.connect(str(db))
    # the other agent's table pre-exists
    con.execute("CREATE TABLE flow_event (raw_id TEXT PRIMARY KEY, kind TEXT)")
    con.execute("INSERT INTO flow_event VALUES ('r1', 'status')")
    con.close()

    r = row("x1", title="a #1", workspace=f"{REPO_ROOTS[0]}")
    result = classify([r], now=NOW)
    con = sm.connect(str(db))
    sm.ensure_schema(con)
    sm.persist(con, result, now=NOW)
    # our schema did not disturb flow_event
    assert con.execute("SELECT count(*) FROM flow_event").fetchone()[0] == 1
    assert sm.bucket_counts(con)[sm.MAPPED] == 1
    con.close()


def test_persist_promotion_updates_bucket_in_place(tmp_path: Path):
    db = tmp_path / "flow.duckdb"
    ws = f"{REPO_ROOTS[0]}"
    r = row("m1", title="adhoc", workspace=ws)
    first = classify([r], now=NOW)
    con = sm.connect(str(db))
    sm.ensure_schema(con)
    sm.persist(con, first, now=NOW)
    assert sm.bucket_counts(con)[sm.EXPRESSLY_UNMAPPED] == 1

    signal = sm.GitSignal(workspace=ws, issue_numbers={99}, kind="pr")
    prior = sm.load_buckets(con)
    second = classify([r], git_signals=[signal], prior_buckets=prior, now=NOW)
    sm.persist(con, second, now=NOW)
    counts = sm.bucket_counts(con)
    assert counts.get(sm.EXPRESSLY_UNMAPPED, 0) == 0
    assert counts[sm.MAPPED] == 1
    con.close()


# --- codex PR #125 regressions ----------------------------------------------
#
# Each test below reproduces exactly one bug the codex review found. They are
# the RED step of the TDD fix; the production change that makes each pass is
# named in the comment.


def test_b2_foreign_workspace_with_issue_title_is_not_ours_no_edge():
    # B2 (BLOCKER): a session whose workspace is OUTSIDE the repo must be
    # not-ours with NO issue edge, even when its title says "#42". Ownership is
    # decided BEFORE issue matching. Fails today: the `if issues:` branch runs
    # first and produces a sticky mapped edge to #42 on a foreign repo.
    r = row(
        "foreign",
        title="fix #42",
        workspace="/Users/trippwickersham/Code/some-other-project",
    )
    result = classify([r], now=NOW)
    assert bucket_of(result, "foreign") == sm.NOT_OURS
    assert not any(e.conversation_id == "foreign" for e in result.edges)


def test_b2_title_only_map_corrected_when_foreign_workspace_later_revealed():
    # B2 (second half): a prior title-only `mapped` guess must be CORRECTED to
    # not-ours once a foreign workspace is revealed — unverified (title) edges
    # must not keep driving routing. Stronger (git/pr/seed) evidence would be
    # allowed to keep it mapped; a bare title edge is not.
    prior = [
        sm.BucketAssignment(
            conversation_id="cf", bucket=sm.MAPPED, workspace=None, title="fix #42"
        )
    ]
    prior_edges = [
        sm.Edge(conversation_id="cf", issue_number=42, source=sm.SOURCE_TITLE)
    ]
    r = row(
        "cf",
        title="fix #42",
        workspace="/Users/trippwickersham/Code/some-other-project",
    )
    result = classify([r], prior_buckets=prior, prior_edges=prior_edges, now=NOW)
    assert bucket_of(result, "cf") == sm.NOT_OURS
    assert not any(e.conversation_id == "cf" for e in result.edges)


def test_m7_consumes_real_session_id_row_shape():
    # M7: the real sys_session_list rows key on `session_id`, not
    # `conversation_id`. The classifier must consume that shape.
    r = sm.SessionRow.model_validate(
        {
            "session_id": "sess-live-1",
            "title": "feat/strategy-engine (#5)",
            "status": "running",
            "runner_online": True,
            "created_by_session_id": "steward-conv",
            "workspace": "/Users/trippwickersham/Code/magic-tools",
        }
    )
    assert r.conversation_id == "sess-live-1"
    result = classify([r], now=NOW)
    assert bucket_of(result, "sess-live-1") == sm.MAPPED


def test_m7_tolerates_null_runner_online():
    # M7: `runner_online` can be null (connectivity unknown). A null must not
    # raise a bool_type validation error and drop the whole batch.
    r = sm.SessionRow.model_validate(
        {
            "session_id": "sess-live-2",
            "title": "exploration",
            "status": "idle",
            "runner_online": None,
            "created_by_session_id": None,
            "workspace": "/Users/trippwickersham/Code/magic-tools",
        }
    )
    assert r.runner_online is False
    result = classify([r], now=NOW)
    assert bucket_of(result, "sess-live-2") == sm.EXPRESSLY_UNMAPPED


def test_m8_offline_unknown_sessions_are_never_examined():
    # M8: the #102 cost contract — offline sessions are NEVER queued for
    # get_info. A long offline tail of unknown-workspace rows yields an EMPTY
    # examine queue. Fails today: the bounded queue is filled with offline rows.
    rows = [
        row(f"off-{i}", title="hygiene sweep", workspace=None, runner_online=False)
        for i in range(12)
    ]
    result = classify(rows, now=NOW)
    assert result.examine == []


def test_m8_examined_cursor_prevents_requeue():
    # M8: an examined_at cursor stops a later sweep re-queueing a session a
    # prior sweep already examined.
    r = row("on-x", title="mystery", workspace=None, runner_online=True)
    first = classify([r], now=NOW)
    assert [x.conversation_id for x in first.examine] == ["on-x"]
    second = classify([r], prior_examined=["on-x"], now=NOW)
    assert second.examine == []


def test_m9_rename_alone_does_not_promote_without_git_evidence():
    # M9: a title rename that introduces "#17" must NOT promote an
    # expressly-unmapped session to mapped. Promotion needs passive
    # git/branch/PR evidence. Fails today: title edges fold into signal_issues.
    ws = f"{REPO_ROOTS[0]}"
    r1 = row("sess-adhoc-1", title="exploring the proxy pipeline", workspace=ws)
    first = classify([r1], now=NOW)
    assert bucket_of(first, "sess-adhoc-1") == sm.EXPRESSLY_UNMAPPED

    r2 = row("sess-adhoc-1", title="discuss #17", workspace=ws)
    second = classify([r2], prior_buckets=first.buckets, now=NOW)
    assert bucket_of(second, "sess-adhoc-1") == sm.EXPRESSLY_UNMAPPED
    assert "sess-adhoc-1" not in second.promotions
    assert not any(
        e.conversation_id == "sess-adhoc-1" and e.issue_number == 17
        for e in second.edges
    )


def test_m16_overflow_issue_number_is_skipped_not_mapped():
    # M16: a long numeric in a free-form title overflows INT32. The reference's
    # bounds must be validated (skipped), so the session does not become a
    # mapped bucket whose edge then fails to persist.
    assert sm.extract_issue_refs("investigate order #202611250001") == frozenset()
    r = row(
        "sess-overflow-1",
        title="investigate order #202611250001",
        workspace=f"{REPO_ROOTS[0]}",
    )
    result = classify([r], now=NOW)
    assert bucket_of(result, "sess-overflow-1") == sm.EXPRESSLY_UNMAPPED
    assert not any(e.conversation_id == "sess-overflow-1" for e in result.edges)


def test_m16_persist_is_atomic_bucket_and_edge(tmp_path: Path):
    # M16: a bad edge insert must not leave a half-written map (bucket committed,
    # edge dropped). persist() commits bucket + edges in one transaction, so an
    # out-of-range edge rolls the whole thing back.
    db = tmp_path / "flow.duckdb"
    con = sm.connect(str(db))
    sm.ensure_schema(con)
    bad = sm.Classification(
        buckets=[
            sm.BucketAssignment(
                conversation_id="bad", bucket=sm.MAPPED, workspace=f"{REPO_ROOTS[0]}"
            )
        ],
        edges=[
            sm.Edge(conversation_id="bad", issue_number=202611250001, source="title")
        ],
    )
    with pytest.raises(duckdb.Error):
        sm.persist(con, bad, now=NOW)
    # the bucket must NOT have been committed on its own
    assert sm.bucket_counts(con).get(sm.MAPPED, 0) == 0
    con.close()


def test_m5_steward_created_session_is_owned_not_examined():
    # m5: the cheap `created_by_session_id` creator match identifies the
    # steward's own workers. A steward-created session (even with unknown
    # workspace and no title) is KNOWN ours, so it is not queued for get_info.
    r = row(
        "worker-1",
        title="worker",
        workspace=None,
        runner_online=True,
        created_by_session_id="steward-conv",
    )
    result = classify([r], steward_id="steward-conv", now=NOW)
    assert not any(x.conversation_id == "worker-1" for x in result.examine)


def test_m4_classify_json_stdout_is_pure_json(tmp_path: Path):
    # m4: `classify --json` must print pure JSON on stdout (the count summary
    # goes to stderr), so a machine consumer can json.loads() it.
    import json as _json
    import subprocess

    rows_path = tmp_path / "rows.json"
    rows_path.write_text(
        _json.dumps(
            [
                {
                    "conversation_id": "j1",
                    "title": "a #1",
                    "workspace": f"{REPO_ROOTS[0]}",
                }
            ]
        ),
        encoding="utf-8",
    )
    db = tmp_path / "flow.duckdb"
    script = Path(__file__).resolve().parent / "session_map.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "classify",
            "--rows",
            str(rows_path),
            "--db",
            str(db),
            "--json",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    # stdout must parse as JSON with nothing trailing
    parsed = _json.loads(proc.stdout)
    assert "buckets" in parsed


# --- B2: edges carry the native PR/branch dev-link --------------------------
#
# The durable, portable, human-visible binding is GitHub's native PR/branch <->
# issue dev-link, NEVER the local-only conversation_id. The edge records that
# dev-link (a PR URL / number or a branch ref) as its public-surface anchor; the
# conversation_id stays local to the DuckDB cache.


def test_pr_signal_carries_dev_link_onto_edge():
    ws = f"{REPO_ROOTS[1]}/wt-pr"
    r = row("d1", title="work", workspace=ws)
    sig = sm.GitSignal(
        workspace=ws,
        issue_numbers={41},
        kind="pr",
        dev_link="https://github.com/trippersham/make-magic/pull/41",
    )
    result = classify([r], git_signals=[sig], now=NOW)
    edge = next(
        e for e in result.edges if e.conversation_id == "d1" and e.issue_number == 41
    )
    assert edge.dev_link == "https://github.com/trippersham/make-magic/pull/41"


def test_branch_signal_carries_branch_ref_as_dev_link():
    ws = f"{REPO_ROOTS[1]}/wt-br"
    r = row("d2", title="work", workspace=ws)
    sig = sm.GitSignal(
        workspace=ws,
        issue_numbers={7},
        kind="branch",
        dev_link="feat/mm-steward-phase3",
    )
    result = classify([r], git_signals=[sig], now=NOW)
    edge = next(
        e for e in result.edges if e.conversation_id == "d2" and e.issue_number == 7
    )
    assert edge.dev_link == "feat/mm-steward-phase3"


def test_title_edge_has_no_dev_link():
    r = row("d3", title="feat/thing (#45)", workspace=f"{REPO_ROOTS[0]}")
    result = classify([r], now=NOW)
    edge = next(e for e in result.edges if e.issue_number == 45)
    assert edge.source == sm.SOURCE_TITLE
    assert edge.dev_link is None


def test_dev_link_persists_round_trip(tmp_path: Path):
    db = tmp_path / "flow.duckdb"
    ws = f"{REPO_ROOTS[0]}"
    r = row("d4", title="work", workspace=ws)
    sig = sm.GitSignal(workspace=ws, issue_numbers={88}, kind="pr", dev_link="PR#88")
    result = classify([r], git_signals=[sig], now=NOW)
    con = sm.connect(str(db))
    sm.ensure_schema(con)
    sm.persist(con, result, now=NOW)
    edges = sm.load_edges(con)
    edge = next(e for e in edges if e.conversation_id == "d4" and e.issue_number == 88)
    assert edge.dev_link == "PR#88"
    con.close()


def test_dev_link_not_clobbered_by_a_later_null_link(tmp_path: Path):
    # A known dev-link must survive a later re-classify that produces the same
    # (conversation, issue, source) edge without a link (COALESCE on upsert), so
    # the public binding is not lost on a sweep where the PR signal was absent.
    db = tmp_path / "flow.duckdb"
    ws = f"{REPO_ROOTS[0]}"
    r = row("d5", title="work", workspace=ws)
    con = sm.connect(str(db))
    sm.ensure_schema(con)
    first = classify(
        [r],
        git_signals=[
            sm.GitSignal(workspace=ws, issue_numbers={9}, kind="pr", dev_link="PR#9")
        ],
        now=NOW,
    )
    sm.persist(con, first, now=NOW)
    second = classify(
        [r],
        git_signals=[sm.GitSignal(workspace=ws, issue_numbers={9}, kind="pr")],
        now=NOW,
    )
    sm.persist(con, second, now=NOW)
    edge = next(e for e in sm.load_edges(con) if e.issue_number == 9)
    assert edge.dev_link == "PR#9"
    con.close()


# --- B3: session-liveness stall signal (pure; deferred from #131) ------------
#
# Given session rows (with last_activity_at), the session<->issue map (edges),
# and board rows, derive which In-Progress cards are backed by a DORMANT session
# vs a live one. Dormancy is judged by last_activity_at, NEVER by `status` (which
# flips to idle between turns — the stack-hygiene lesson). Paused cards
# (blocked/needs-info) are never aged. One list pass; no get_info loop.

IN_PROGRESS = "In Progress"


def board_card(number: int, status: str, labels: list[str] | None = None) -> dict:
    return {
        "issue_number": number,
        "item_node_id": f"ITEM_{number}",
        "status": status,
        "labels": labels or [],
    }


def sess(conv: str, last_activity: datetime | None, **kw: object) -> sm.SessionRow:
    return sm.SessionRow(conversation_id=conv, last_activity_at=last_activity, **kw)  # type: ignore[arg-type]


def edge(conv: str, issue: int) -> sm.Edge:
    return sm.Edge(conversation_id=conv, issue_number=issue, source="pr")


def test_liveness_dormant_session_in_progress_card_is_a_stall():
    board = [board_card(50, IN_PROGRESS)]
    edges = [edge("s50", 50)]
    rows = [sess("s50", NOW - timedelta(hours=48))]
    report = sm.session_liveness(
        board, edges, rows, now=NOW, dormant_after=timedelta(hours=24)
    )
    stalled = report.stalled
    assert [c.issue_number for c in stalled] == [50]
    assert stalled[0].liveness == sm.LIVENESS_DORMANT
    assert stalled[0].dormant_sessions == ["s50"]


def test_liveness_recently_active_session_is_not_a_stall():
    board = [board_card(51, IN_PROGRESS)]
    edges = [edge("s51", 51)]
    rows = [sess("s51", NOW - timedelta(hours=1))]
    report = sm.session_liveness(
        board, edges, rows, now=NOW, dormant_after=timedelta(hours=24)
    )
    assert report.stalled == []
    card = next(c for c in report.cards if c.issue_number == 51)
    assert card.liveness == sm.LIVENESS_LIVE
    assert card.live_sessions == ["s51"]


def test_liveness_blocked_card_is_never_a_stall():
    # A blocked In-Progress card with a long-dormant session must NOT be aged
    # and must not even appear in the report (parity with the governor's
    # PAUSE_LABELS clock pause).
    board = [board_card(52, IN_PROGRESS, labels=["blocked"])]
    edges = [edge("s52", 52)]
    rows = [sess("s52", NOW - timedelta(days=5))]
    report = sm.session_liveness(
        board, edges, rows, now=NOW, dormant_after=timedelta(hours=24)
    )
    assert report.stalled == []
    assert 52 not in [c.issue_number for c in report.cards]


def test_liveness_needs_info_card_is_never_a_stall():
    board = [board_card(53, IN_PROGRESS, labels=["needs-info"])]
    edges = [edge("s53", 53)]
    rows = [sess("s53", NOW - timedelta(days=5))]
    report = sm.session_liveness(
        board, edges, rows, now=NOW, dormant_after=timedelta(hours=24)
    )
    assert report.stalled == []
    assert 53 not in [c.issue_number for c in report.cards]


def test_liveness_judged_by_activity_not_status():
    # The session status reads "idle" (it flips idle between turns), but its
    # last_activity_at is recent -> live, NOT a stall. Dormancy must come from
    # last_activity_at alone.
    board = [board_card(54, IN_PROGRESS)]
    edges = [edge("s54", 54)]
    rows = [sess("s54", NOW - timedelta(minutes=5), status="idle")]
    report = sm.session_liveness(
        board, edges, rows, now=NOW, dormant_after=timedelta(hours=24)
    )
    assert report.stalled == []
    assert (
        next(c for c in report.cards if c.issue_number == 54).liveness
        == sm.LIVENESS_LIVE
    )


def test_liveness_one_live_session_keeps_a_multi_session_card_live():
    board = [board_card(55, IN_PROGRESS)]
    edges = [edge("a", 55), edge("b", 55)]
    rows = [
        sess("a", NOW - timedelta(days=3)),
        sess("b", NOW - timedelta(minutes=10)),
    ]
    report = sm.session_liveness(
        board, edges, rows, now=NOW, dormant_after=timedelta(hours=24)
    )
    assert report.stalled == []
    card = next(c for c in report.cards if c.issue_number == 55)
    assert card.liveness == sm.LIVENESS_LIVE
    assert card.live_sessions == ["b"]
    assert card.dormant_sessions == ["a"]


def test_liveness_in_progress_card_with_no_session_is_flagged_no_session():
    board = [board_card(56, IN_PROGRESS)]
    report = sm.session_liveness(
        board, [], [], now=NOW, dormant_after=timedelta(hours=24)
    )
    assert report.stalled == []
    assert (
        next(c for c in report.cards if c.issue_number == 56).liveness
        == sm.LIVENESS_NO_SESSION
    )


def test_liveness_only_considers_in_progress_cards():
    board = [
        board_card(57, "Ready for Execution"),
        board_card(58, "Done"),
        board_card(59, "In Review"),
    ]
    edges = [edge("s57", 57), edge("s58", 58), edge("s59", 59)]
    rows = [
        sess("s57", NOW - timedelta(days=9)),
        sess("s58", NOW - timedelta(days=9)),
        sess("s59", NOW - timedelta(days=9)),
    ]
    report = sm.session_liveness(
        board, edges, rows, now=NOW, dormant_after=timedelta(hours=24)
    )
    assert report.cards == []
    assert report.stalled == []


def test_liveness_session_missing_activity_is_treated_as_dormant():
    # A mapped session with no last_activity_at (unknown) cannot prove liveness,
    # so it is dormant — the conservative "flag for the human" choice.
    board = [board_card(60, IN_PROGRESS)]
    edges = [edge("s60", 60)]
    rows = [sess("s60", None)]
    report = sm.session_liveness(
        board, edges, rows, now=NOW, dormant_after=timedelta(hours=24)
    )
    assert [c.issue_number for c in report.stalled] == [60]


def test_liveness_title_only_edge_does_not_count_toward_a_card():
    # m1: session_liveness must require a VERIFIED (non-title) edge to count a
    # session toward a card. A spurious title `#N` (provisional per the module's
    # confidence model) must not attach a dormant session to an unrelated
    # In-Progress card and surface a FALSE stall. With only a title edge, the
    # card has no verified session -> no-session, never a dormant stall.
    board = [board_card(70, IN_PROGRESS)]
    edges = [sm.Edge(conversation_id="s70", issue_number=70, source=sm.SOURCE_TITLE)]
    rows = [sess("s70", NOW - timedelta(hours=48))]
    report = sm.session_liveness(
        board, edges, rows, now=NOW, dormant_after=timedelta(hours=24)
    )
    assert report.stalled == []
    assert (
        next(c for c in report.cards if c.issue_number == 70).liveness
        == sm.LIVENESS_NO_SESSION
    )


def test_liveness_verified_edge_still_counts_alongside_a_title_edge():
    # The complement: a verified (pr/branch/commit/steward-seed) edge still
    # drives the verdict even when a spurious title edge is also present.
    board = [board_card(71, IN_PROGRESS)]
    edges = [
        sm.Edge(conversation_id="s71", issue_number=71, source=sm.SOURCE_TITLE),
        edge("s71v", 71),  # source='pr' (verified)
    ]
    rows = [sess("s71v", NOW - timedelta(hours=48))]
    report = sm.session_liveness(
        board, edges, rows, now=NOW, dormant_after=timedelta(hours=24)
    )
    assert [c.issue_number for c in report.stalled] == [71]
    assert report.stalled[0].dormant_sessions == ["s71v"]


def test_liveness_naive_activity_timestamp_is_coerced_to_utc():
    # last_activity_at may arrive tz-naive from the producer; a naive timestamp
    # must not raise on comparison, it is read as UTC.
    board = [board_card(61, IN_PROGRESS)]
    edges = [edge("s61", 61)]
    rows = [sess("s61", datetime(2026, 11, 25, 11, 55, 0))]  # naive, 5 min before NOW
    report = sm.session_liveness(
        board, edges, rows, now=NOW, dormant_after=timedelta(hours=24)
    )
    assert report.stalled == []
    assert (
        next(c for c in report.cards if c.issue_number == 61).liveness
        == sm.LIVENESS_LIVE
    )


# --- cloud-review-132 fixes -------------------------------------------------
#
# Each reproduces one adversarial finding (SM-* / m-*) and asserts the fix.

STEWARD = "steward-conv"


# B2 — Edge.dev_link is scrubbed of local-session-id shapes (SM-5).
def test_dev_link_with_local_id_shape_is_dropped():
    # A session-named branch / worktree-hash ref that looks like a local id must
    # NOT ride onto the public-surface edge; it is omitted (fail-closed to None).
    ws = f"{REPO_ROOTS[1]}/wt-leak"
    r = row("leak", title="work", workspace=ws)
    sig = sm.GitSignal(
        workspace=ws,
        issue_numbers={9},
        kind="branch",
        dev_link="work/01JXABCDEFGHJKMNPQRSTVWXYZ",
    )
    result = classify([r], git_signals=[sig], now=NOW)
    e = next(x for x in result.edges if x.issue_number == 9)
    assert e.dev_link is None


def test_safe_public_dev_link_survives():
    # A canonical public PR URL carries no local-id shape and is kept.
    ws = f"{REPO_ROOTS[1]}/wt-safe"
    r = row("safe", title="work", workspace=ws)
    sig = sm.GitSignal(
        workspace=ws,
        issue_numbers={9},
        kind="pr",
        dev_link="https://github.com/trippersham/make-magic/pull/9",
    )
    result = classify([r], git_signals=[sig], now=NOW)
    e = next(x for x in result.edges if x.issue_number == 9)
    assert e.dev_link == "https://github.com/trippersham/make-magic/pull/9"


def test_edge_validator_scrubs_on_reload():
    # The chokepoint is the field validator, so a leak persisted by a legacy
    # writer is scrubbed on construction / DB reload too.
    e = sm.Edge(
        conversation_id="s", issue_number=1, source="branch",
        dev_link="omnigent-conversation-abc",
    )
    assert e.dev_link is None


# M7/SM-1 — a steward-titled worker gets a VERIFIED steward-seed edge, so a real
# stall behind it is detected instead of reading no-session.
def test_steward_titled_worker_gets_steward_seed_edge():
    r = row("W1", title="#45 fix the thing", created_by_session_id=STEWARD,
            runner_online=True, workspace=None)
    result = classify([r], steward_id=STEWARD, now=NOW)
    assert bucket_of(result, "W1") == sm.MAPPED
    seed = [e for e in result.edges if e.issue_number == 45
            and e.source == sm.SOURCE_STEWARD_SEED]
    assert seed, "steward-created worker's title issue must get a steward-seed edge"


def test_dormant_steward_worker_is_a_stall_not_no_session():
    # SM-1 end-to-end: a 9-days-dormant steward worker on an In-Progress card is
    # now flagged (its steward-seed edge is verified), never silently no-session.
    r = row("W1", title="#45 fix the thing", created_by_session_id=STEWARD,
            runner_online=True, last_activity_at=NOW - timedelta(days=9))
    c1 = classify([r], steward_id=STEWARD, now=NOW)
    c2 = classify([r], prior_buckets=c1.buckets, prior_edges=c1.edges,
                  steward_id=STEWARD, now=NOW)
    report = sm.session_liveness(
        [board_card(45, IN_PROGRESS)], c2.edges, [r], now=NOW
    )
    assert [c.issue_number for c in report.stalled] == [45]


# M7/SM-3 — an archived / paged-out session behind an In-Progress card cannot
# stall it permanently.
def test_archived_session_does_not_stall_a_card():
    board = [board_card(50, IN_PROGRESS)]
    edges = [edge("ARCHIVED-A", 50)]
    rows = [sess("ARCHIVED-A", NOW - timedelta(days=30), archived=True)]
    report = sm.session_liveness(board, edges, rows, now=NOW)
    assert report.stalled == []
    assert report.cards[0].liveness == sm.LIVENESS_NO_SESSION


def test_unseen_session_edge_does_not_stall_a_card():
    # The session dropped out of the gathered list (no row): it cannot be
    # asserted as a live stall.
    board = [board_card(50, IN_PROGRESS)]
    edges = [edge("GONE", 50)]
    report = sm.session_liveness(board, edges, [], now=NOW)
    assert report.stalled == []
    assert report.cards[0].liveness == sm.LIVENESS_NO_SESSION


# M7 — the verified-source test is an allowlist, normalised (not a title denylist).
@pytest.mark.parametrize("bad_source", ["Title", "title ", "", "llm-guess"])
def test_liveness_ignores_non_allowlisted_sources(bad_source: str):
    board = [board_card(80, IN_PROGRESS)]
    edges = [sm.Edge(conversation_id="s80", issue_number=80, source=bad_source)]
    rows = [sess("s80", NOW - timedelta(hours=48))]
    report = sm.session_liveness(board, edges, rows, now=NOW)
    assert report.stalled == []
    assert report.cards[0].liveness == sm.LIVENESS_NO_SESSION


# m-1 / SM-6 — the examine queue is bounded; None / negative are rejected.
def test_max_examine_none_is_rejected():
    online = [row(f"c{i}", runner_online=True) for i in range(5)]
    with pytest.raises(ValueError, match="max_examine"):
        sm.classify(list(online), [], [], [], max_examine=None)  # type: ignore[arg-type]


def test_max_examine_negative_is_rejected():
    online = [row(f"c{i}", runner_online=True) for i in range(5)]
    with pytest.raises(ValueError, match="max_examine"):
        classify(online, max_examine=-1, now=NOW)


def test_max_examine_is_clamped_to_the_cap():
    online = [row(f"c{i}", runner_online=True) for i in range(100)]
    result = classify(online, max_examine=10_000, now=NOW)
    assert len(result.examine) <= sm.MAX_EXAMINE_CAP


# m-4 / SM-4 — session_liveness is hardened against crash inputs.
def test_liveness_naive_now_does_not_raise():
    board = [board_card(8, IN_PROGRESS)]
    edges = [edge("s8", 8)]
    rows = [sess("s8", NOW - timedelta(minutes=2))]
    naive_now = datetime(2026, 11, 25, 12, 0, 0)  # tz-naive
    report = sm.session_liveness(board, edges, rows, now=naive_now)
    assert report.cards[0].liveness == sm.LIVENESS_LIVE


def test_liveness_dict_shaped_labels_do_not_crash():
    board = [{"issue_number": 8, "status": IN_PROGRESS, "labels": [{"name": "blocked"}]}]
    report = sm.session_liveness(board, [], [], now=NOW)
    # a blocked card is paused and never appears in the report
    assert report.cards == []


def test_liveness_pause_label_is_case_insensitive():
    board = [board_card(8, IN_PROGRESS, labels=["Blocked"])]
    edges = [edge("s8", 8)]
    rows = [sess("s8", NOW - timedelta(days=5))]
    report = sm.session_liveness(board, edges, rows, now=NOW)
    assert report.stalled == []
    assert 8 not in [c.issue_number for c in report.cards]


def test_liveness_string_labels_do_not_crash():
    board = [{"issue_number": 8, "status": IN_PROGRESS, "labels": "blocked"}]
    report = sm.session_liveness(board, [], [], now=NOW)
    assert report.cards == []


def test_liveness_issue_number_none_is_skipped():
    board = [
        {"issue_number": None, "status": IN_PROGRESS, "labels": []},
        board_card(8, IN_PROGRESS),
    ]
    edges = [edge("s8", 8)]
    rows = [sess("s8", NOW - timedelta(minutes=2))]
    report = sm.session_liveness(board, edges, rows, now=NOW)
    assert [c.issue_number for c in report.cards] == [8]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
