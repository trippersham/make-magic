#!/usr/bin/env -S uv run --python 3.12 --with pydantic --with pyyaml --script
#
# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "pydantic",
#     "pyyaml",
# ]
# [tool.uv]
# exclude-newer = "2026-11-25T00:00:00Z"
# ///
"""
Backlog Steward — typed loader for the checked-in `.claude/steward.yml` config.

One source of truth, PR-reviewable, visible (design §9). The steward's whole
deterministic control flow (WIP math, SLE aging, bottleneck, selection) reads
its numbers from here; flexibility lives in config so behavior is tuned by
editing the YAML, not the governor code.

This module is PURE config parsing: it maps a dict/YAML into a validated
pydantic model with documented defaults. It does not read the board, the
metrics store, or the network. Every field defaults, so a partial or empty
config still yields a complete, valid `StewardConfig`.

Usage:
    ./steward_config.py                       # print the shipped config as JSON
    ./steward_config.py path/to/steward.yml   # validate + print a specific file

Maintenance:
    uv add --script steward_config.py 'pyyaml'
    uvx ruff format steward_config.py
    uvx ruff check steward_config.py

References:
    - PEP 723: https://peps.python.org/pep-0723/
    - design.md §8 (safety / staged autonomy), §9 (configuration)
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# Standup times are wall-clock HH:MM in 24h form (00:00–23:59).
_HHMM = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")

# The six funnel stages, in order (design §2). The single select Status field.
STAGES: tuple[str, ...] = (
    "Inbox",
    "Prioritized for Planning",
    "Ready for Execution",
    "In Progress",
    "In Review",
    "Done",
)

# Action types whose autonomy graduates propose -> auto over time (design §8).
# Every one ships as "propose" (staged autonomy, Dependabot/Renovate model).
ACTION_TYPES: tuple[str, ...] = (
    "escalate",
    "groom",
    "move",
    "close",
    "assign",
    "prioritize",
)

AutonomyMode = Literal["propose", "auto"]


def _default_wip_limits() -> dict[str, int]:
    # Inbox/Done are unbounded in spirit (0 == no pull-limit enforced); the
    # in-flight middle stages carry small caps to keep flow fast (design §4).
    return {
        "Inbox": 0,
        "Prioritized for Planning": 5,
        "Ready for Execution": 3,
        "In Progress": 2,
        "In Review": 3,
        "Done": 0,
    }


def _default_sle_seconds() -> dict[str, int]:
    # Per-stage service-level expectations, in seconds (time-in-current-stage,
    # minus blocked). Terminal Done has none.
    return {
        "Inbox": 14 * 24 * 3600,  # 14d — raw intake may wait
        "Prioritized for Planning": 7 * 24 * 3600,  # 7d
        "Ready for Execution": 5 * 24 * 3600,  # 5d
        "In Progress": 3 * 24 * 3600,  # 3d
        "In Review": 2 * 24 * 3600,  # 2d — awaiting human merge
        "Done": 0,
    }


def _default_autonomy() -> dict[str, AutonomyMode]:
    return {action: "propose" for action in ACTION_TYPES}


def _merge_stage_map(
    field: str, provided: dict[str, int], defaults: dict[str, int]
) -> dict[str, int]:
    """Validate stage keys ⊆ STAGES, then fill missing stages from `defaults`.

    Rejects an unknown/typo'd stage (a config mistake) and guarantees every
    funnel stage is present, so the governor never reads an omitted stage as
    unbounded/healthy. Merge, not replace.
    """
    unknown = [stage for stage in provided if stage not in STAGES]
    if unknown:
        msg = (
            f"{field}: unknown stage(s) {sorted(unknown)}; valid stages: {list(STAGES)}"
        )
        raise ValueError(msg)
    return {stage: provided.get(stage, defaults[stage]) for stage in STAGES}


class Cadence(BaseModel):
    """Roll-up cadence: standup times + the background sweep interval."""

    model_config = ConfigDict(extra="forbid")

    standups: list[str] = Field(default_factory=lambda: ["09:00", "13:00", "17:00"])
    interval_seconds: int = Field(default=3600, ge=1)

    @field_validator("standups")
    @classmethod
    def _valid_hhmm(cls, value: list[str]) -> list[str]:
        for entry in value:
            if not _HHMM.match(entry):
                msg = f"standup time {entry!r} must be HH:MM (00:00–23:59)"
                raise ValueError(msg)
        return value


class Cost(BaseModel):
    """Steward cost caps — the #102 backstop at the policy layer."""

    model_config = ConfigDict(extra="forbid")

    max_cost_usd: float = Field(default=1.0, ge=0)
    user_daily_cost_budget: float | None = Field(default=None, ge=0)


class StewardConfig(BaseModel):
    """The whole steward config, fully defaulted and validated.

    Reject rules: WIP limits and SLEs must be non-negative; `groom_threshold`
    is a fill-ratio ceiling in [0, 1]; `debounce_sweeps` >= 1 (one noisy sample
    is never a stall); autonomy modes are propose|auto only.
    """

    model_config = ConfigDict(extra="forbid")

    wip_limits: dict[str, int] = Field(default_factory=_default_wip_limits)
    sle_seconds: dict[str, int] = Field(default_factory=_default_sle_seconds)
    debounce_sweeps: int = Field(default=2, ge=1)
    groom_threshold: float = Field(default=0.6, ge=0.0, le=1.0)
    cadence: Cadence = Field(default_factory=Cadence)
    autonomy: dict[str, AutonomyMode] = Field(default_factory=_default_autonomy)
    cost: Cost = Field(default_factory=Cost)

    @field_validator("wip_limits", "sle_seconds")
    @classmethod
    def _non_negative(cls, value: dict[str, int]) -> dict[str, int]:
        for stage, number in value.items():
            if number < 0:
                msg = f"{stage!r} must be non-negative, got {number}"
                raise ValueError(msg)
        return value

    @field_validator("autonomy")
    @classmethod
    def _known_actions(cls, value: dict[str, AutonomyMode]) -> dict[str, AutonomyMode]:
        # Reject typo'd/unknown action types (a silent unknown key would never
        # be read by the governor and masks a config mistake).
        for action, mode in value.items():
            if action not in ACTION_TYPES:
                msg = (
                    f"unknown autonomy action {action!r}; "
                    f"known actions: {sorted(ACTION_TYPES)}"
                )
                raise ValueError(msg)
            # Assigning a person is PERMANENTLY human-gated (design §8): the
            # `assign` action never graduates to auto.
            if action == "assign" and mode == "auto":
                msg = (
                    "autonomy.assign may not be 'auto' — assigning a person is "
                    "permanently human-gated (design §8)"
                )
                raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _merge_stage_maps(self) -> StewardConfig:
        # M1: WIP limits and SLEs are per-STAGE maps. A partial dict must MERGE
        # onto the documented defaults, not REPLACE them: pydantic's
        # default_factory only fires when a key is ABSENT, so a partial/typo'd
        # dict otherwise silently drops the omitted stages, which the governor's
        # tolerant `.get` then reads as unbounded/healthy/never-stalled (grooming
        # into a jam). Keys must be a subset of STAGES — an unknown/typo'd stage
        # is a config mistake, not a new stage — and missing stages are filled
        # from the safe (bounded for the in-flight middle stages) defaults.
        self.wip_limits = _merge_stage_map(
            "wip_limits", self.wip_limits, _default_wip_limits()
        )
        self.sle_seconds = _merge_stage_map(
            "sle_seconds", self.sle_seconds, _default_sle_seconds()
        )
        return self


def load_config(path: Path | str) -> StewardConfig:
    """Load + validate a steward config from a YAML file."""
    raw = yaml.safe_load(Path(path).read_text()) or {}
    return StewardConfig.model_validate(raw)


# Default location of the checked-in config, relative to this script
# (scripts -> mm-steward-dev-flow -> skills -> .claude -> repo root).
DEFAULT_STEWARD_YML = Path(__file__).resolve().parents[4] / ".claude" / "steward.yml"


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_STEWARD_YML
    cfg = load_config(path)
    print(json.dumps(cfg.model_dump(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
