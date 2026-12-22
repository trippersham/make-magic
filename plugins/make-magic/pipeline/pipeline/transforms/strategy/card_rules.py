"""Validate one card's source-bound Event branches before admitting them to the store."""

from __future__ import annotations

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from pipeline.transforms.strategy.bindings import Guard
from pipeline.transforms.strategy.fragments import compile_fragment


class _Record(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True, strict=True)


class Endpoint(_Record):
    """A query always concerns the participant. The source card owns the ability."""

    event: str = Field(min_length=1)
    subject: Literal['self', 'other', 'any', 'player', 'deck', 'created']
    fragment: str
    snapshot: Literal['objects', 'resolution'] = 'objects'
    guards: list[Guard] = Field(default_factory=list, max_length=8)
    actor: Literal['you', 'opponent', 'either']
    origin: Literal['hand', 'library', 'graveyard', 'exile', 'battlefield', 'stack'] | None = None
    ordinal: int | None = Field(default=None, ge=1)
    token: bool | None = None
    token_type: str | None = Field(default=None, min_length=1)
    token_power: int | None = None
    token_toughness: int | None = None
    token_colors: list[Literal['W', 'U', 'B', 'R', 'G']] | None = None

    @field_validator('fragment')
    @classmethod
    def supported(cls, text: str) -> str:
        compile_fragment(text)
        return text

    @model_validator(mode='after')
    def check_subject(self) -> Self:
        players = {'draw-a-card', 'lifegain', 'life-loss-drain', 'proliferate', 'extra-turn'}
        objects = {
            'creature-enters-battlefield',
            'creature-attacks',
            'land-enters-battlefield',
            'spell-cast',
            'spell-copied',
            'token-created',
            'artifact-enters',
            'became-tapped',
            'permanent-enters-battlefield',
        }
        if (self.event in players and self.subject != 'player') or (self.event in objects and self.subject == 'player'):
            raise ValueError('Event and participant kind disagree')
        if self.subject == 'player' and (self.fragment or self.token is not None):
            raise ValueError('A player has no card characteristics')
        if self.subject == 'created':
            if not self.token_type or self.token is False or '//' in self.token_type:
                raise ValueError('A created token needs its own effective type line')
        elif any(v is not None for v in (self.token_type, self.token_power, self.token_toughness, self.token_colors)):
            raise ValueError('Only a created token supplies token characteristics')
        return self


class Branch(_Record):
    """One pairing on a numbered Oracle line. Parallel branches can share that line."""

    line: int = Field(ge=1)
    branch: str = Field(pattern=r'^[a-z][a-z0-9-]{0,79}$')
    trigger: Endpoint | None
    output: Endpoint | None
    conditions: list[str] = Field(default_factory=list, max_length=16)

    @model_validator(mode='after')
    def check_direction(self) -> Self:
        if not self.trigger and not self.output:
            raise ValueError('A branch needs an input or an output')
        if self.trigger and self.trigger.subject in ('deck', 'created'):
            raise ValueError('A trigger filters an existing participant')
        if self.output and self.output.event == 'token-created' and self.output.subject != 'created':
            raise ValueError('A new token requires its effective characteristics')
        if self.output and self.output.subject in ('deck', 'self') and self.output.token:
            raise ValueError('A printed card cannot supply a token')
        if self.output and self.output.subject in ('any', 'other'):
            raise ValueError('Identify the actual output participant')
        return self


class Extraction(_Record):
    """A complete response includes explicit gaps. A failed request is never a negative cache entry."""

    branches: list[Branch] = Field(max_length=128)
    unsupported: list[int]
    ignored: list[int] = Field(default_factory=list)

    @model_validator(mode='after')
    def unique_branches(self) -> Self:
        if len({(b.line, b.branch) for b in self.branches}) != len(self.branches):
            raise ValueError('Duplicate branch on the same ability')
        return self

    def validate_source(self, lines: list[str], events: set[str]) -> None:
        claimed = {*self.unsupported, *(b.line for b in self.branches)}
        if claimed.intersection(self.ignored):
            raise ValueError('An ignored line cannot also be claimed')
        missing = set(range(1, len(lines) + 1)) - claimed - set(self.ignored)
        if missing:
            raise ValueError(f'Oracle lines unaccounted for: {sorted(missing)}')
        for line in claimed.union(self.ignored):
            if not 1 <= line <= len(lines):
                raise ValueError(f'Missing source line {line}')
        for branch in self.branches:
            for endpoint in (branch.trigger, branch.output):
                if endpoint and endpoint.event not in events:
                    raise ValueError(f'Unknown Event {endpoint.event!r}')


class CardRecord(_Record):
    """Cache the intrinsic extraction only. Each deck derives participation afresh."""

    oracle_id: str = Field(min_length=1)
    fingerprint: str
    extraction_version: int
    model_id: str = Field(min_length=1)
    lines: list[str]
    extraction: Extraction
