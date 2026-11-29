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
from datetime import UTC, datetime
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


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
