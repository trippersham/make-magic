"""A proposed Improvise payment can tap distinct eligible artifacts for the same price."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import CastPaymentTotal, Observation
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, card, packet
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_payment_components import activation
from pipeline.transforms.strategy.tests.test_wc_action_values import whir
from pipeline.transforms.strategy.token_rules import Cost


@pytest.fixture
def payment(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    graph = deck(whir(), whir())
    assert not graph.gaps
    (cast,) = graph.select(Selector(0, 'spell-cast'))
    (tap,) = graph.select(Selector(0, 'became-tapped'))
    spell = Observation('spell-cast', {'actor': 'you', 'object': cast.object_id}, {})
    return graph, cast, spell, tap


def proposal(tap, obj, kind='Artifact', **changes):
    facts = {'object': obj, 'actor': 'you', 'object_controller': 'you', 'origin': 'battlefield'}
    return Observation('became-tapped', facts | changes, {obj: {'type_line': kind}}, producer_key=tap.key)


def test_one_component_accepts_distinct_contributions_only_on_its_own_price(payment):
    graph, cast, spell, tap = payment
    (other,) = graph.select(Selector(1, 'became-tapped'))
    token = proposal(tap, 'a', token=True, tapped=False)
    creature = proposal(tap, 'b', 'Artifact Creature', tapped=False, object_owner='opponent')

    def permits(*taps):
        return graph.replace_pending(cast, spell, (), payments=taps).permitted

    assert permits() is True
    assert permits(token) is permits(creature) is True
    assert permits(token, creature) is permits(creature, token) is True
    assert permits(token, proposal(tap, 'a', tapped=False)) is False
    assert permits(token, replace(creature, producer_key=other.key)) is False
    assert permits(token, replace(creature, producer_key=None)) is False
    assert permits(token, replace(creature, completed=True)) is False
    unknown = proposal(tap, 'c')
    assert permits(token, unknown) is None
    assert permits(unknown, proposal(tap, 'd', tapped=True)) is False
    assert permits(token, creature) is True


def test_an_equal_component_key_cannot_join_taps_from_different_casts(payment):
    graph, cast, spell, tap = payment
    first = proposal(tap, 'a', tapped=False, cast_id='first')
    other = proposal(tap, 'b', tapped=False, cast_id='second')
    pending = replace(spell, facts=dict(spell.facts, cast_id='first'))
    assert graph.replace_pending(cast, pending, (), payments=[first]).permitted is True
    assert graph.replace_pending(cast, pending, (), payments=[other]).permitted is False
    assert graph.replace_pending(cast, spell, (), payments=[first, other]).permitted is False
    same = proposal(tap, 'b', tapped=False, cast_id='first')
    assert graph.replace_pending(cast, pending, (), payments=[first, same]).permitted is True


def test_improvise_tap_cannot_cross_the_cast_receipt(payment):
    graph, cast, spell, tap = payment
    total = CastPaymentTotal('first', cast.object_id, 'you', 4)
    pending = replace(spell, cast_payment=total)
    first = proposal(tap, 'relic', tapped=False, cast_id='first')
    other = proposal(tap, 'relic', tapped=False, cast_id='second')
    unnamed = proposal(tap, 'token', tapped=False)

    def permits(*taps):
        return graph.replace_pending(cast, pending, (), payments=taps).permitted

    assert permits(first) is True
    assert permits(other) is False
    assert permits(first) is True
    assert permits(unnamed, other) is permits(other, unnamed) is False
    assert permits(unnamed, first) is permits(first, unnamed) is True
    assert permits(unnamed) is permits() is True


def test_pending_cast_id_cannot_override_its_receipt(payment):
    graph, cast, spell, tap = payment
    total = CastPaymentTotal('first', cast.object_id, 'you', 4)
    pending = replace(spell, cast_payment=total, facts=dict(spell.facts, cast_id='second'))
    restored = replace(pending, cast_payment=replace(total, cast_id='second'))
    other = proposal(tap, 'relic', tapped=False, cast_id='second')
    unnamed = proposal(tap, 'relic', tapped=False)
    for taps in ([other], [unnamed], []):
        rejected = graph.replace_pending(cast, pending, (), payments=taps)
        assert rejected.permitted is False and rejected.observed is None
        assert graph.replace_pending(cast, restored, (), payments=taps).permitted is True


@pytest.mark.parametrize(
    'kind, facts, expected',
    [
        ('Artifact', {'tapped': False}, True),
        ('Artifact', {'tapped': True}, False),
        ('Artifact', {}, None),
        ('Artifact', {'tapped': 0}, None),
        ('Artifact', {'tapped': False, 'object_controller': 'opponent'}, False),
        ('Artifact', {'tapped': False, 'controller': 'opponent'}, False),
        ('Artifact', {'tapped': False, 'object_controller': None}, None),
        ('Artifact', {'tapped': False, 'actor': 'opponent', 'object_controller': 'opponent'}, False),
        ('Artifact', {'tapped': False, 'origin': 'hand'}, False),
        ('Artifact', {'tapped': False, 'amount': 2}, False),
        ('Creature', {}, False),
    ],
)
def test_pending_tap_and_its_cast_need_the_same_eligible_artifact(payment, kind, facts, expected):
    graph, cast, spell, tap = payment
    candidate = proposal(tap, 'relic', kind, **facts)
    assert graph.bind_pending(tap, candidate)[0] is expected
    assert graph.replace_pending(cast, spell, (), payments=[candidate]).permitted is expected


def test_a_fixed_tap_price_cannot_repeat_just_because_the_artifacts_differ(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    device = card('Device', 'Artifact', 'Tap an untapped artifact you control: Draw a card.')
    graph = deck((device, packet(activation(Cost(tap_permanent='t:artifact'), DRAW))))
    assert not graph.gaps
    tap, draw = graph.abilities
    effect = Observation('draw-a-card', {'actor': 'you', 'object': 'you'}, {})
    first, second = (proposal(tap, obj, tapped=False) for obj in ('a', 'b'))
    assert graph.replace_pending(draw, effect, (), payments=[first]).permitted is True
    assert graph.replace_pending(draw, effect, (), payments=[first, second]).permitted is False


@pytest.mark.parametrize(
    'changed',
    [
        {'spell': 'sibling'},
        {'caster': 'opponent'},
        {'cast_id': 'second'},
        {'cast_id': ''},
        {'mana_spent': -1},
        {'mana_spent': False},
    ],
)
def test_entire_cast_receipt_precedes_contribution_checks(payment, changed):
    graph, cast, spell, tap = payment
    total = CastPaymentTotal('first', cast.object_id, 'you', 4)
    pending = replace(spell, facts=dict(spell.facts, caster='you', cast_id='first'))
    artifact = proposal(tap, 'relic', tapped=False, cast_id='first')
    for receipt, want in [(total, True), (replace(total, **changed), False), (total, True)]:
        hit = replace(pending, cast_payment=receipt)
        assert graph.bind_pending(cast, hit)[0] is want
        for group in ((), (artifact,)):
            result = graph.replace_pending(cast, hit, (), payments=group)
            assert result.permitted is want
            assert (result.observed is not None) is want


def test_concrete_caster_is_distinct_from_relative_actor(payment):
    graph, cast, spell, _ = payment
    total = CastPaymentTotal('first', cast.object_id, 'ada', None)
    pending = replace(spell, facts=dict(spell.facts, caster='ada'), cast_payment=total)
    result = graph.replace_pending(cast, pending, ())
    assert result.permitted is True and result.observed is not None
    assert result.observed.cast_payment == total
