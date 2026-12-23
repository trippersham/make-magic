"""Cited token definitions and the payments that belong to a particular ability.

The catalog contains nouns (ADR 0001). Extraction identifies the instruction.
A deck supplies participants. Neither step interprets the wording of another card.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from functools import cache
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator, model_validator

from pipeline.transforms.strategy.fragments import compile_fragment

_DATA = Path(__file__).parent / 'data'
RuleId = Annotated[str, Field(pattern=r'^[a-z][a-z0-9-]{0,60}$')]


class _Fact(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, frozen=True)


class Cost(_Fact):
    """Known requirements only. Missing payment evidence never implies a free action."""

    mana: str | None = Field(default=None, pattern=r'^(\{[A-Z0-9/]+\})+$')
    tap: bool = False
    tap_permanent: str | None = None
    remove_counter: str | None = Field(default=None, min_length=1)
    exile_self_from_hand: bool = False
    loyalty: int | None = None
    crew_power: int | None = Field(default=None, ge=0)
    sacrifice_self: bool = False
    discard: bool | Annotated[int, Field(gt=0)] = False
    sacrifice_token: bool | None = None
    sacrifice: str | None = None
    life: int | None = Field(default=None, gt=0)

    @model_validator(mode='after')
    def known(self) -> Self:
        if self.sacrifice_token is not None and self.sacrifice is None:
            raise ValueError('Token status requires a selected sacrifice')
        if not (
            self.mana
            or self.tap
            or self.discard
            or self.sacrifice_self
            or self.sacrifice is not None
            or self.life
            or self.tap_permanent is not None
            or self.remove_counter
            or self.exile_self_from_hand
            or self.loyalty is not None
            or self.crew_power is not None
        ):
            raise ValueError('An empty cost is not evidence of a payment')
        return self

    @field_validator('sacrifice', 'tap_permanent')
    @classmethod
    def eligible(cls, value: str | None) -> str | None:
        if value is None:
            return None
        compile_fragment(value)
        return value


class Mana(_Fact):
    """One activation. A restriction on spells never limits payment for abilities."""

    symbol: Literal['W', 'U', 'B', 'R', 'G', 'C', 'any-color']
    cost: Cost
    spell_filter: str = ''

    @field_validator('spell_filter')
    @classmethod
    def supported(cls, value: str) -> str:
        compile_fragment(value)
        return value

    def permits_generic(self, purpose: Literal['cast', 'activate'], subject: dict) -> bool | None:
        """Can this mana contribute one generic, assuming the activation resolved?"""
        if purpose == 'activate':
            return True
        if purpose != 'cast':
            raise ValueError('Unknown spending purpose')
        return compile_fragment(self.spell_filter)(subject)


class Life(_Fact):
    gain: int = Field(gt=0)
    cost: Cost


class Definition(_Fact):
    """One fixed token, a token selection or a modified copy of a trigger participant."""

    clauses: list[str] = Field(min_length=1)
    type_line: str | None = None
    keywords: list[str] = Field(default_factory=list)
    power: int | None = None
    toughness: int | None = None
    mana: Mana | None = None
    life: Life | None = None
    selection: str | None = None
    counter_kind: str | None = None
    controller: Literal['you'] | None = None
    trigger: Literal['permanent-dies', 'creature-enters-battlefield'] | None = None

    @model_validator(mode='after')
    def consistent(self) -> Self:
        if (self.selection is None) != (self.controller is None):
            raise ValueError('A selection needs both a predicate and a controller')
        if self.selection is not None:
            compile_fragment(self.selection)
            if self.type_line or self.trigger:
                raise ValueError('A chosen token supplies its own characteristics')
        elif not self.type_line and not self.trigger:
            raise ValueError('Missing copy source')
        if not self.type_line and (self.keywords or self.mana or self.life or self.power or self.toughness):
            raise ValueError('A copy instruction cannot assert intrinsic characteristics')
        return self


@cache
def definitions() -> Mapping[str, Definition]:
    """Load only definitions whose exact clauses are pinned in the offline source manifest."""
    sources = json.loads((_DATA / 'rule_sources.json').read_bytes())
    rows = json.loads((_DATA / 'token_rules.json').read_bytes())
    approved = {name: row.pop('verification', None) for name, row in rows.items()}
    rules = TypeAdapter(dict[RuleId, Definition]).validate_python(rows)
    for name, definition in rules.items():
        if missing := set(definition.clauses).difference(sources['clauses']):
            raise ValueError(f'Unpinned rule sources for {name}: {sorted(missing)}')
        if approved[name] != verification(name, rows[name], sources):
            raise ValueError(f'Rule verification required for {name}')
    return MappingProxyType(rules)


def verification(name: str, row: dict, sources: dict) -> str:
    """Bind review to the interpretation and the exact official clauses it used.

    A sync cannot approve a changed interpretation. Compare the new clauses
    and run the behavioral controls before replacing a review digest.
    """
    data = [name, sources['edition'], {key: sources['clauses'][key] for key in row['clauses']}, row]
    return sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
