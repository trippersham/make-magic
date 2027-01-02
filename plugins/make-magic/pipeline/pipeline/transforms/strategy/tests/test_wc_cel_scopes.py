"""A regulation supplies only the evidence declared for that part of the action."""

from typing import Literal

import pytest
from pydantic import BaseModel, Field

from pipeline.transforms.strategy.cel_program import Program, compile_condition, compile_scoped, evaluate_scoped

type Origin = Literal['hand', 'graveyard']


class Cast(BaseModel, strict=True, extra='forbid', frozen=True):
    actor: str = Field(min_length=1, json_schema_extra={'domain': 'player'})
    controller: str = Field(min_length=1, json_schema_extra={'domain': 'player'})
    holder: str = Field(min_length=1, json_schema_extra={'domain': 'object'})
    origin: Origin
    permanent_spell: bool
    mana_value: int = Field(ge=0)


class Usage(BaseModel, strict=True):
    prior: int = Field(ge=0)
    maximum: int = Field(ge=1)


def test_scoped_program_keeps_proof_and_distinguishes_missing_from_false():
    source = 'actor == controller && origin in ["graveyard"] && permanent_spell && mana_value <= 2'
    program = compile_scoped(source, Cast)
    assert isinstance(program, Program)
    assert program.requires_same('actor', 'controller')
    assert program.names == {'actor', 'controller', 'origin', 'permanent_spell', 'mana_value'}
    facts = {'actor': 'A', 'controller': 'A', 'origin': 'graveyard', 'permanent_spell': True}
    assert evaluate_scoped(source, Cast, facts) is None
    assert evaluate_scoped(source, Cast, facts | {'mana_value': 0}) is True
    assert evaluate_scoped(source, Cast, facts | {'mana_value': 2}) is True
    assert evaluate_scoped(source, Cast, facts | {'mana_value': 3}) is False
    assert evaluate_scoped(source, Cast, facts | {'origin': 'hand'}) is False
    assert evaluate_scoped(source, Cast, facts | {'controller': 'B'}) is False
    assert evaluate_scoped('permanent_spell || mana_value > 2', Cast, facts) is True
    assert evaluate_scoped('actor == controller', Cast, {'actor': 'A', 'controller': 'A\0B'}) is False


@pytest.mark.parametrize(
    'source',
    [
        'true || event.token',
        'false && prior < 1',
        'true ? permanent_spell : history.cast',
        'actor == holder',
        'actor == (true ? controller : holder)',
        'actor < controller',
        'actor in ["A", ""]',
        'actor == origin',
        'origin == "library"',
        '"library" != origin',
        'true || origin in ["hand", "library"]',
        '(true ? "hand" : origin) == "library"',
        'mana_value < 2.5',
        'true || dyn(permanent_spell)',
        'true',
    ],
)
def test_invalid_bindings_fail_even_on_skipped_branches(source):
    with pytest.raises(ValueError):
        compile_scoped(source, Cast)


@pytest.mark.parametrize(
    'invalid',
    [
        {'actor': ''},
        {'holder': 1},
        {'mana_value': None},
        {'mana_value': True},
        {'mana_value': 1.0},
        {'mana_value': '2'},
        {'mana_value': -1},
        {'origin': 'library'},
        {'prior': 0},
        {'permanent_spell': 1},
    ],
)
def test_invalid_evidence_is_an_error_even_when_unused(invalid):
    assert evaluate_scoped('permanent_spell', Cast, {}) is None
    with pytest.raises(ValueError):
        evaluate_scoped('permanent_spell', Cast, {'permanent_spell': True, **invalid})


def test_usage_compares_wide_counts_and_literal_bounds_without_changing_cached_expression():
    source = 'prior < maximum && prior > 1'
    big = 2**100
    assert evaluate_scoped(source, Usage, {'prior': big, 'maximum': big + 1}) is True
    assert evaluate_scoped(source, Usage, {'prior': big, 'maximum': big}) is False
    assert evaluate_scoped(source, Usage, {'prior': big}) is None
    assert evaluate_scoped(source, Usage, {'prior': 1, 'maximum': 2}) is False
    assert evaluate_scoped('prior < maximum', Usage, {'prior': 0, 'maximum': 1}) is True
    with pytest.raises(ValueError):
        evaluate_scoped('prior < maximum', Usage, {'maximum': 0})


def test_model_class_separates_same_named_fields_and_legacy_guards():
    class Offer(BaseModel, strict=True):
        origin: Literal['command']

    source = 'origin == "hand"'
    assert evaluate_scoped(source, Cast, {'origin': 'hand'}) is True
    with pytest.raises(ValueError):
        compile_scoped(source, Offer)
    assert evaluate_scoped('origin == "command"', Offer, {'origin': 'command'}) is True
    with pytest.raises(ValueError):
        compile_condition(source)
    assert compile_condition('event.token').names == {'event.token'}
    with pytest.raises(ValueError):
        compile_scoped('event.token', Cast)
    assert evaluate_scoped(source, Cast, {'origin': 'hand'}) is True


def test_scope_declarations_cannot_encode_absence_or_supply_defaults():
    class Nullable(BaseModel, strict=True):
        active: bool
        optional: int | None

    class Defaulted(BaseModel, strict=True):
        active: bool = False

    for scope in (Nullable, Defaulted):
        with pytest.raises(ValueError):
            compile_scoped('active', scope)


def test_integer_operand_needs_a_declared_bound():
    class Unbounded(BaseModel, strict=True):
        prior: int

    with pytest.raises(ValueError):
        compile_scoped('prior < 1', Unbounded)
