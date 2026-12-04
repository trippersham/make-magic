#!/usr/bin/env -S uv run --python 3.12 --script
#
# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "pydantic",
#     "pyyaml",
#     "typer",
# ]
# [tool.uv]
# exclude-newer = "2026-11-25T00:00:00Z"
# ///
"""
Backlog Steward — eval-only CLI driver over the PURE judgment scripts.

This driver exists ONLY for the #134 bake-off eval suite. It is a thin, read-
only shell around the three pure consumer modules the steward ships —
`governor.py`, `escalate.py`, `rollup.py` — plus the `steward_config.py` loader,
staged beside it by each case's scaffold. It turns an already-gathered fixture
(board rows, aging rows, injected stall counts, a steward.yml, a governor
Decision, escalation proposals) into the SAME structured output the running
steward would compute, printed as JSON so an eval grader sees the real tool
output and not the brain's prose.

It mutates nothing: no board, no network, no `gh`, no `sys_*`, no store. The
escalate path runs `apply` in propose-mode with a writer that can only raise if
touched, so a dry run is provably zero-write. This mirrors the mm-flow-sessions
eval's `session_map.py` wrapper: the deterministic core runs here; the brain
applies judgment on top and emits gradeable facts.

Subcommands:
    govern   board+aging+config+stalls -> the governor Decision (+ active ages).
             --rank uses the DeterministicInboxRanker (a GROOM gets a target);
             --no-rank leaves the GROOM target null and hands the brain only the
             deterministically-gated eligible_set (the InboxRanker seam, T4).
    facts    board+aging+config+stalls -> per-card deterministic stall facts
             (net age, SLE, past-SLE, consecutive-stall count, paused,
             confirmed-stall) so the brain can decide an escalate SET (T3).
    escalate board+--issue N -> the pure EscalationProposal for that card and a
             propose-mode AppliedReport (the escalation comment verbatim, with
             the native dev-link and NEVER a conversation_id) (T3).
    rollup   decision+proposals+counts+limits+ages -> the assembled RollUp, three
             ordered sections exactly as RollUp.sections() returns them (T2).

Usage:
    ./steward_cli.py govern --board board.json --aging aging.json \
        --config steward.yml --stalls stalls.json
    ./steward_cli.py facts --board cards.json --aging aging.json \
        --config steward.yml --stalls stalls.json
    ./steward_cli.py escalate --issue 42 --board cards.json
    ./steward_cli.py rollup --decision decision.json --proposals proposals.json \
        --counts counts.json --limits limits.json --ages ages.json

Maintenance:
    uvx ruff check steward_cli.py
    uvx ruff format steward_cli.py

References:
    - PEP 723: https://peps.python.org/pep-0723/
    - the staged pure modules: governor.py, escalate.py, rollup.py,
      steward_config.py (design.md §4/§6/§11)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

import escalate as esc
import governor as gov
import rollup as rollup_mod
import typer
from steward_config import load_config

app = typer.Typer(
    add_completion=False,
    help="Eval-only, read-only driver over the steward's pure judgment scripts.",
)


def _load_json(path: Path) -> Any:
    """Read one staged JSON fixture."""
    return json.loads(path.read_text())


def _emit(payload: Any) -> None:
    """Print a JSON payload deterministically (stable key order)."""
    typer.echo(json.dumps(payload, indent=2, sort_keys=True, default=str))


def _ages_by_item(aging_rows: list[dict[str, Any]]) -> dict[str, float]:
    """item_node_id -> active (net, minus-blocked) seconds; mirrors the governor."""
    return {row["item_node_id"]: row["net_secs"] for row in aging_rows}


@app.command()
def govern(
    board: Annotated[Path, typer.Option(exists=True, help="board rows JSON")],
    aging: Annotated[Path, typer.Option(exists=True, help="aging_wip rows JSON")],
    config: Annotated[Path, typer.Option(exists=True, help="steward.yml")],
    stalls: Annotated[
        Path, typer.Option(exists=True, help="injected stall-count JSON")
    ],
    rank: Annotated[
        bool,
        typer.Option(
            "--rank/--no-rank",
            help="rank a GROOM with the deterministic stub, or leave target null",
        ),
    ] = True,
) -> None:
    """Run the deterministic governor and print its Decision (+ active ages)."""
    board_rows = _load_json(board)
    aging_rows = _load_json(aging)
    stall_counts = _load_json(stalls)
    cfg = load_config(config)
    ranker = gov.DeterministicInboxRanker() if rank else None
    decision = gov.select(board_rows, aging_rows, cfg, stall_counts, ranker)
    _emit(
        {
            "decision": decision.model_dump(),
            "active_age": _ages_by_item(aging_rows),
        }
    )


@app.command()
def facts(
    board: Annotated[Path, typer.Option(exists=True, help="board/card rows JSON")],
    aging: Annotated[Path, typer.Option(exists=True, help="aging_wip rows JSON")],
    config: Annotated[Path, typer.Option(exists=True, help="steward.yml")],
    stalls: Annotated[
        Path, typer.Option(exists=True, help="injected stall-count JSON")
    ],
) -> None:
    """Per-card deterministic stall facts, so the brain can decide a set."""
    board_rows = _load_json(board)
    aging_rows = _load_json(aging)
    stall_counts = _load_json(stalls)
    cfg = load_config(config)
    ages = _ages_by_item(aging_rows)

    out: list[dict[str, Any]] = []
    for card in board_rows:
        node = card["item_node_id"]
        status = card.get("status")
        labels = card.get("labels") or []
        sle = cfg.sle_seconds.get(status)
        net = ages.get(node)
        paused = bool(gov.PAUSE_LABELS.intersection(labels))
        out.append(
            {
                "issue_number": card["issue_number"],
                "status": status,
                "labels": labels,
                "net_secs": net,
                "sle_secs": sle,
                "past_sle": (net is not None and sle is not None and net > sle),
                "stall_count": stall_counts.get(node, 0),
                "paused": paused,
                "is_confirmed_stall": gov.is_stalled(
                    card, aging_rows, cfg.sle_seconds, stall_counts, cfg.debounce_sweeps
                ),
            }
        )
    _emit(out)


class _NullWriter:
    """A writer that may only be READ-NEVER in a propose-mode dry run.

    Every method raises: propose-mode must make zero writer calls, so any call
    here is a bug the eval should surface loudly rather than silently pass.
    """

    def _forbidden(self, *_a: Any, **_k: Any) -> Any:
        msg = "propose-mode apply must not touch the writer"
        raise AssertionError(msg)

    get_comments = _forbidden
    get_labels = _forbidden
    get_assignees = _forbidden
    add_comment = _forbidden
    add_label = _forbidden
    set_assignee = _forbidden


@app.command()
def escalate(
    issue: Annotated[int, typer.Option(help="issue number to build an escalation for")],
    board: Annotated[Path, typer.Option(exists=True, help="board/card rows JSON")],
) -> None:
    """Pure escalation for ONE card + a propose-mode (zero-write) AppliedReport."""
    board_rows = _load_json(board)
    card = next((c for c in board_rows if c["issue_number"] == issue), None)
    if card is None:
        typer.echo(f"no such issue in board: {issue}", err=True)
        raise typer.Exit(code=2)

    decision = gov.Decision(action=gov.Action.ESCALATE, target=card)
    proposal = esc.build_escalation(card, decision, existing_comments=[])
    if proposal is None:
        _emit({"issue_number": issue, "proposal": None, "note": "already escalated"})
        return
    report = esc.apply([proposal], _NullWriter(), propose_mode=True)
    _emit(
        {
            "issue_number": issue,
            "proposal": proposal.model_dump(),
            "applied": report.model_dump(),
        }
    )


@app.command()
def rollup(
    decision: Annotated[Path, typer.Option(exists=True, help="governor Decision JSON")],
    proposals: Annotated[
        Path, typer.Option(exists=True, help="EscalationProposal[] JSON")
    ],
    counts: Annotated[Path, typer.Option(exists=True, help="per-stage count JSON")],
    limits: Annotated[Path, typer.Option(exists=True, help="per-stage WIP-limit JSON")],
    ages: Annotated[Path, typer.Option(exists=True, help="issue_number -> age JSON")],
) -> None:
    """Assemble the three-section RollUp (structure + ordering only)."""
    dec = gov.Decision.model_validate(_load_json(decision))
    props = [esc.EscalationProposal.model_validate(p) for p in _load_json(proposals)]
    counts_map = _load_json(counts)
    limits_map = _load_json(limits)
    # JSON object keys are strings; the assembler keys ages on int issue numbers.
    ages_map = {int(k): v for k, v in _load_json(ages).items()}

    digest = rollup_mod.assemble(dec, props, counts_map, limits_map, ages_map)
    _emit(
        {
            "section_order": [name for name, _ in digest.sections()],
            "rollup": digest.model_dump(),
        }
    )


if __name__ == "__main__":
    app()
