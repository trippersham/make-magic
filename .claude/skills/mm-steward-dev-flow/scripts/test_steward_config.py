#!/usr/bin/env -S uv run --python 3.12 --with pytest --with pydantic --with pyyaml --script
#
# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "pytest",
#     "pydantic",
#     "pyyaml",
# ]
# [tool.uv]
# exclude-newer = "2026-11-25T00:00:00Z"
# ///
"""
Offline tests for steward_config: the typed loader for `.claude/steward.yml`.

No network. Proves: a sample parses into the typed model; an empty/partial
config falls back to documented defaults; a negative WIP limit and an
out-of-[0,1] groom threshold are rejected; and the real checked-in
`.claude/steward.yml` that ships in the repo validates.

Usage:
    uv run --with pytest --with pydantic --with pyyaml \
        pytest .claude/skills/mm-steward-dev-flow/scripts/test_steward_config.py

Maintenance:
    uvx ruff check test_steward_config.py
    uvx ruff format test_steward_config.py
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

import steward_config as sc

# The six funnel stages, in order (design §2).
STAGES = [
    "Inbox",
    "Prioritized for Planning",
    "Ready for Execution",
    "In Progress",
    "In Review",
    "Done",
]

# The repo-root checked-in config this phase ships.
REPO_STEWARD_YML = Path(__file__).resolve().parents[4] / ".claude" / "steward.yml"

SAMPLE = {
    "wip_limits": {
        "Inbox": 0,
        "Prioritized for Planning": 5,
        "Ready for Execution": 3,
        "In Progress": 2,
        "In Review": 3,
        "Done": 0,
    },
    "sle_seconds": {
        "Inbox": 1209600,
        "Prioritized for Planning": 604800,
        "Ready for Execution": 432000,
        "In Progress": 259200,
        "In Review": 172800,
        "Done": 0,
    },
    "debounce_sweeps": 3,
    "groom_threshold": 0.7,
    "cadence": {"standups": ["09:00", "13:00", "17:00"], "interval_seconds": 3600},
    "autonomy": {"escalate": "propose", "groom": "propose", "move": "propose"},
    "cost": {"max_cost_usd": 2.0, "user_daily_cost_budget": 10.0},
}


def test_sample_parses_into_typed_model() -> None:
    cfg = sc.StewardConfig.model_validate(SAMPLE)
    assert cfg.wip_limits["In Progress"] == 2
    assert cfg.sle_seconds["In Review"] == 172800
    assert cfg.debounce_sweeps == 3
    assert cfg.groom_threshold == 0.7
    assert cfg.cadence.interval_seconds == 3600
    assert cfg.cadence.standups == ["09:00", "13:00", "17:00"]
    assert cfg.autonomy["escalate"] == "propose"
    assert cfg.cost.max_cost_usd == 2.0


def test_empty_config_supplies_documented_defaults() -> None:
    cfg = sc.StewardConfig.model_validate({})
    # Every funnel stage has a default WIP limit and SLE.
    for stage in STAGES:
        assert stage in cfg.wip_limits
        assert stage in cfg.sle_seconds
    # Documented scalar defaults.
    assert cfg.debounce_sweeps == 2
    assert 0.0 <= cfg.groom_threshold <= 1.0


def test_defaults_ship_all_autonomy_action_types_as_propose() -> None:
    cfg = sc.StewardConfig.model_validate({})
    assert cfg.autonomy, "defaults must declare at least one action type"
    assert all(mode == "propose" for mode in cfg.autonomy.values())


def test_negative_wip_limit_rejected() -> None:
    bad = {**SAMPLE, "wip_limits": {**SAMPLE["wip_limits"], "In Progress": -1}}
    with pytest.raises(ValidationError):
        sc.StewardConfig.model_validate(bad)


def test_groom_threshold_out_of_range_rejected() -> None:
    with pytest.raises(ValidationError):
        sc.StewardConfig.model_validate({**SAMPLE, "groom_threshold": 1.5})
    with pytest.raises(ValidationError):
        sc.StewardConfig.model_validate({**SAMPLE, "groom_threshold": -0.1})


def test_debounce_below_one_rejected() -> None:
    with pytest.raises(ValidationError):
        sc.StewardConfig.model_validate({**SAMPLE, "debounce_sweeps": 0})


def test_unknown_autonomy_mode_rejected() -> None:
    bad = {**SAMPLE, "autonomy": {"escalate": "yolo"}}
    with pytest.raises(ValidationError):
        sc.StewardConfig.model_validate(bad)


# ------------------------------------- M1: stage-completeness / typo rejection


def test_typod_wip_stage_rejected() -> None:
    # The confirmed repro: a typo'd stage key must be REJECTED, not silently
    # replace the defaults (which made select() groom into a jam). Unknown key.
    bad = {"wip_limits": {"In Progres": 2}}
    with pytest.raises(ValidationError):
        sc.StewardConfig.model_validate(bad)


def test_typod_sle_stage_rejected() -> None:
    bad = {"sle_seconds": {"In Progres": 100}}
    with pytest.raises(ValidationError):
        sc.StewardConfig.model_validate(bad)


def test_partial_wip_limits_merge_from_defaults() -> None:
    # A partial dict KEEPS the provided stage and FILLS the missing ones from
    # the safe defaults (merge, not replace). A missing middle-stage limit is
    # therefore the bounded default, never unbounded.
    cfg = sc.StewardConfig.model_validate({"wip_limits": {"In Progress": 1}})
    assert cfg.wip_limits["In Progress"] == 1  # provided value kept
    assert cfg.wip_limits["Ready for Execution"] == 3  # filled, bounded default
    for stage in STAGES:
        assert stage in cfg.wip_limits


def test_partial_sle_merge_from_defaults() -> None:
    cfg = sc.StewardConfig.model_validate({"sle_seconds": {"In Progress": 100}})
    assert cfg.sle_seconds["In Progress"] == 100  # provided value kept
    for stage in STAGES:
        assert stage in cfg.sle_seconds


# ------------------------------------- m6: autonomy action + assign:auto / cadence


def test_unknown_autonomy_action_rejected() -> None:
    bad = {**SAMPLE, "autonomy": {"teleport": "propose"}}
    with pytest.raises(ValidationError):
        sc.StewardConfig.model_validate(bad)


def test_assign_auto_rejected() -> None:
    # Assigning a person is permanently human-gated (design §8): `assign` never
    # graduates to auto.
    bad = {**SAMPLE, "autonomy": {"assign": "auto"}}
    with pytest.raises(ValidationError):
        sc.StewardConfig.model_validate(bad)


def test_assign_propose_allowed() -> None:
    cfg = sc.StewardConfig.model_validate({**SAMPLE, "autonomy": {"assign": "propose"}})
    assert cfg.autonomy["assign"] == "propose"


def test_non_assign_action_may_be_auto() -> None:
    # Graduation to auto is the whole point for non-person actions.
    cfg = sc.StewardConfig.model_validate({**SAMPLE, "autonomy": {"escalate": "auto"}})
    assert cfg.autonomy["escalate"] == "auto"


def test_bad_standup_time_rejected() -> None:
    bad = {**SAMPLE, "cadence": {"standups": ["9am"], "interval_seconds": 3600}}
    with pytest.raises(ValidationError):
        sc.StewardConfig.model_validate(bad)


def test_out_of_range_standup_time_rejected() -> None:
    bad = {**SAMPLE, "cadence": {"standups": ["25:00"], "interval_seconds": 3600}}
    with pytest.raises(ValidationError):
        sc.StewardConfig.model_validate(bad)


def test_valid_standup_times_accepted() -> None:
    cfg = sc.StewardConfig.model_validate(
        {**SAMPLE, "cadence": {"standups": ["00:00", "23:59"], "interval_seconds": 60}}
    )
    assert cfg.cadence.standups == ["00:00", "23:59"]


def test_load_config_reads_yaml(tmp_path: Path) -> None:
    import yaml

    p = tmp_path / "steward.yml"
    p.write_text(yaml.safe_dump(SAMPLE))
    cfg = sc.load_config(p)
    assert cfg.wip_limits["Ready for Execution"] == 3
    assert cfg.groom_threshold == 0.7


def test_shipped_steward_yml_validates() -> None:
    assert REPO_STEWARD_YML.exists(), f"missing {REPO_STEWARD_YML}"
    cfg = sc.load_config(REPO_STEWARD_YML)
    # Every funnel stage is configured in the shipped file.
    for stage in STAGES:
        assert stage in cfg.wip_limits
        assert stage in cfg.sle_seconds
    # Ships propose-only (staged autonomy, design §8).
    assert all(mode == "propose" for mode in cfg.autonomy.values())
