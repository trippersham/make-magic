"""Cited token definitions and the payments that belong to a particular ability.

The catalog contains nouns (ADR 0001). Extraction identifies the instruction.
A deck supplies participants. Neither step interprets the wording of another card.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from functools import cache, cached_property
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator, model_validator

from pipeline.transforms.strategy.fragments import compile_fragment
from pipeline.transforms.strategy.graph_builder import CANONICAL, direct_enabled
from pipeline.transforms.strategy.payment_expressions import AdditionalPayment

_DATA = Path(__file__).parent / 'data'
RuleId = Annotated[str, Field(pattern=r'^[a-z][a-z0-9-]{0,60}$')]


def token_type_line(line: str) -> str:
    """Compare known tokens without their display marker, preserving types and subtypes."""
    types, separator, subtypes = line.partition(' — ')
    words = types.split()
    if 'Token' in words:
        words.remove('Token')
    return ' '.join(words) + separator + subtypes


class _Fact(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, frozen=True)


type LifeAmount = Annotated[int, Field(gt=0)] | Literal['commander-colors']


class Cost(_Fact):
    """Known requirements only. Missing payment evidence never implies a free action."""

    mana: str | None = Field(default=None, pattern=r'^(\{[A-Z0-9/]+\})+$')
    tap: bool = False
    tap_permanent: str | None = None
    tap_count: int | None = Field(
        default=None, gt=0, description='Number of selected permanents to tap, excluding {T}.'
    )
    remove_count: int | None = Field(default=None, gt=0, description='Counters removed from the holder as a price.')
    put_counter: str | None = Field(
        default=None,
        pattern=r'^(?:[A-Za-z][A-Za-z-]*|[+\u2212-]\d+/[+\u2212-]\d+)$',
        description='Printed kind of counter to place on this permanent as a cost.',
    )
    put_count: int | None = Field(default=None, gt=0, description='Exact number placed on the holder in one payment.')
    return_count: int | None = Field(default=None, gt=0, description='Number of permanents returned as a price.')
    remove_counter: str | None = Field(default=None, min_length=1)
    if TYPE_CHECKING or CANONICAL:
        # The historical price already means self. Only a different payer
        # needs an explicit field in persisted or compared evidence.
        remove_from: Literal['self', 'you'] = Field(default='self', exclude_if=lambda who: who == 'self')
    exile_self_from_hand: bool = False
    exile_self_from_graveyard: bool = False
    exile_from_graveyard: str | None = None
    exile_from_hand: str | None = None
    unattach: str | None = None
    return_permanent: str | None = None
    sacrifice_count: int | None = Field(default=None, gt=0)
    exile_count: int | None = Field(default=None, gt=0)
    loyalty: int | None = None
    crew_power: int | None = Field(default=None, ge=0)
    sacrifice_self: bool = False
    discard: bool | Annotated[int, Field(gt=0)] = False
    sacrifice_token: bool | None = None
    sacrifice: str | None = None
    if TYPE_CHECKING or CANONICAL:
        life: LifeAmount | None = None
    else:
        life: int | None = Field(default=None, gt=0)
    additional: AdditionalPayment | None = None

    @model_validator(mode='after')
    def known(self) -> Self:
        if self.additional:
            if self.model_dump(exclude={'additional'}, exclude_defaults=True):
                raise ValueError('An additional expression must describe the whole payment')
            return self
        if self.tap_count is not None and self.tap_permanent is None:
            raise ValueError('A counted tap requires a selection separate from the tap symbol')
        if self.return_count is not None and self.return_permanent is None:
            raise ValueError('A counted return needs a permanent selection')
        if self.remove_count is not None and self.remove_counter is None:
            raise ValueError('A counted removal needs a counter kind')
        if CANONICAL and self.remove_from == 'you' and (self.remove_counter != 'energy' or self.remove_count is None):
            raise ValueError('A player price requires a fixed number of energy counters')
        if (self.put_count is None) != (self.put_counter is None):
            raise ValueError('A placement price needs both counter kind and quantity')
        if self.put_counter and (self.exile_self_from_hand or self.exile_self_from_graveyard):
            raise ValueError('A self placement requires the source on the battlefield')
        if self.sacrifice_count and self.sacrifice is None:
            raise ValueError('A counted sacrifice needs a selection')
        if self.exile_count and (self.exile_from_hand is None) == (self.exile_from_graveyard is None):
            raise ValueError('A counted exile needs a single selection')
        if self.exile_self_from_hand and self.exile_self_from_graveyard:
            raise ValueError('The same card cannot be paid from two zones')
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
            or self.put_counter
            or self.exile_self_from_hand
            or self.exile_self_from_graveyard
            or self.exile_from_graveyard is not None
            or self.exile_from_hand is not None
            or self.unattach is not None
            or self.return_permanent is not None
            or self.loyalty is not None
            or self.crew_power is not None
        ):
            raise ValueError('An empty cost is not evidence of a payment')
        return self

    @field_validator(
        'sacrifice', 'tap_permanent', 'exile_from_hand', 'exile_from_graveyard', 'return_permanent', 'unattach'
    )
    @classmethod
    def eligible(cls, value: str | None) -> str | None:
        if value is None:
            return None
        compile_fragment(value)
        return value


class SelectedDiscardCost(Cost):
    """Carry the declared filter into price verification without changing the flat archive shape."""

    discard_fragment: str = Field(min_length=1)

    @model_validator(mode='after')
    def selection(self) -> Self:
        if not self.discard:
            raise ValueError('A discard filter requires a discard payment')
        compile_fragment(self.discard_fragment)
        return self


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


class TokenSpec(_Fact):
    """Intrinsic text of one created token. Its maker supplies the other characteristics."""

    name: str | None = Field(default=None, min_length=1)
    keywords: list[Annotated[str, Field(min_length=1)]] = Field(default_factory=list, max_length=64)
    lines: list[Annotated[str, Field(min_length=1)]] = Field(default_factory=list, max_length=128)
    # Stop the recursive wire schema here. Compile these rows as ordinary
    # Instructions only after excluding a second level of token definitions.
    instructions: list[dict] = Field(default_factory=list, max_length=128)

    @cached_property
    def compiled(self):
        from pipeline.transforms.strategy.token_card import compile_token

        return compile_token(self)

    @model_validator(mode='after')
    def complete(self) -> Self:
        for row in self.instructions:
            effects = row.get('effects', [])
            if not isinstance(effects, list) or any(
                isinstance(e, dict) and e.get('token_card') is not None for e in effects
            ):
                raise ValueError('Nested token_card definitions are unsupported')
        if self.instructions:
            _ = self.compiled
        return self

    @property
    def has_actions(self) -> bool:
        return bool(self.instructions)

    def validate_source(self, line: str, *, unsupported: bool) -> None:
        """A maker can cite text without an interpretation only on an explicit gap."""
        if any(not text.strip() or text not in line for text in self.lines):
            raise ValueError('Token text must appear on the cited maker line')
        if self.lines and not self.has_actions and not unsupported:
            raise ValueError('Unresolved token text requires an unsupported maker line')


class Definition(_Fact):
    """One fixed token, a token selection or a modified copy of a trigger participant."""

    clauses: list[str] = Field(min_length=1)
    type_line: str | None = None
    name: str | None = Field(default=None, min_length=1)
    colors: list[Literal['W', 'U', 'B', 'R', 'G']] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    power: int | None = None
    toughness: int | None = None
    mana: Mana | None = None
    life: Life | None = None
    text: str | None = Field(default=None, min_length=1)
    instruction: dict | None = None
    partial: bool = False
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
        abilities = sum(value is not None for value in (self.mana, self.life, self.instruction))
        if abilities > 1 or (abilities and not self.text) or (self.text and not abilities and not self.partial):
            raise ValueError('A predefined activation needs one instruction and its text')
        if self.partial and not self.text:
            raise ValueError('Partial token definitions must describe the unresolved effect')
        if self.instruction is not None and self.instruction.get('kind') != 'activated':
            raise ValueError('A predefined activation must identify its kind')
        if not self.type_line and (
            self.name
            or self.colors
            or self.keywords
            or self.text
            or self.power is not None
            or self.toughness is not None
        ):
            raise ValueError('A copy instruction cannot assert intrinsic characteristics')
        return self

    @property
    def token_card(self) -> TokenSpec:
        """Keep cached graph evidence separate from checked reader instructions."""
        return self._direct if direct_enabled() else self._reader

    @cached_property
    def _direct(self) -> TokenSpec:
        from pipeline.transforms.strategy.direct_tokens import DirectSpec

        return DirectSpec(
            name=self.name,
            keywords=self.keywords,
            lines=[self.text] if self.text else [],
            rows=tuple(self._instructions(exclude_defaults=True)),
        )

    @cached_property
    def _reader(self) -> TokenSpec:
        """Give the route and holder one source for a mana or life payment."""
        return TokenSpec(
            name=self.name,
            keywords=self.keywords,
            lines=[self.text] if self.text else [],
            instructions=self._instructions(),
        )

    def _instructions(self, *, exclude_defaults: bool = False) -> list[dict]:
        """Use the same cost and spell filter on each legacy route and its compiled branches."""
        if not (self.mana or self.life):
            return [self.instruction] if self.instruction is not None else []
        if self.mana:
            cost = self.mana.cost
            output = {'event': 'mana-produced', 'subject': 'self', 'actor': 'you', 'fragment': ''}
            effect = {'output': output, 'symbol': self.mana.symbol}
            if CANONICAL:
                # The compact catalog field represents one unit (CR 111.10a, c, h, w).
                # Other amounts use instruction.effects and keep their own quantity.
                effect['quantity'] = 1
            if self.mana.spell_filter or not exclude_defaults:
                effect['spell_filter'] = self.mana.spell_filter
        else:
            assert self.life
            cost = self.life.cost
            output = {'event': 'lifegain', 'subject': 'player', 'actor': 'you', 'fragment': ''}
            effect = {'output': output, 'quantity': self.life.gain}
        row = {
            'line': 1,
            'kind': 'activated',
            'targets': False,
            'moves_library': False,
            'cost': cost.model_dump(exclude_defaults=True),
            'effects': [effect],
        }
        return [row]


@cache
def _definitions(direct: bool) -> Mapping[str, Definition]:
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
        if definition.type_line:
            _ = definition._direct if direct else definition._reader
    return MappingProxyType(rules)


class _Catalog:
    """Validate each builder's catalog on first use. Invalidate both on source changes."""

    def __call__(self) -> Mapping[str, Definition]:
        return _definitions(direct_enabled())

    def cache_clear(self) -> None:
        _definitions.cache_clear()


definitions = _Catalog()


def verification(name: str, row: dict, sources: dict) -> str:
    """Bind review to the interpretation and the exact official clauses it used.

    A sync cannot approve a changed interpretation. Compare the new clauses
    and run the behavioral controls before replacing a review digest.
    """
    data = [name, sources['edition'], {key: sources['clauses'][key] for key in row['clauses']}, row]
    return sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
