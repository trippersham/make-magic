"""Retain the producing ability when allocating one completed mana unit to a spell."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.casting_payments import assess
from pipeline.transforms.strategy.event_evidence import CastPaymentTotal, Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import card, packet
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_direct_siblings import ADD, LIMIT
from pipeline.transforms.strategy.tests.test_wc_grant_shapes import ACTIVATE
from pipeline.transforms.strategy.tests.test_wc_mana_quantity import mana
from pipeline.transforms.strategy.tests.test_wc_regulate_routes import cast

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical production receipts')


@pytest.fixture(scope='module')
def graph():
    source = card('Delighted Halfling', 'Creature — Halfling Citizen', f'{{T}}: Add {{C}}.\n{ADD} {LIMIT}')
    first = dict(ACTIVATE, participants=[], effects=[mana('C', 1)])
    second = dict(
        ACTIVATE,
        participants=[],
        line=2,
        effects=[dict(mana('any-color', 1), conditions=[LIMIT], spell_filter='t:legendary')],
    )
    gap = {'line': 2, 'reason': 'No separate result for this operation.'}
    legendary = dict(card('Myrel, Shield of Argive', 'Legendary Creature — Human Soldier', mana_cost='{3}{W}'), cmc=4)
    ordinary = dict(card('Hill Giant', 'Creature — Giant', mana_cost='{3}{R}'), cmc=4)
    return deck((source, packet(first, second, unsupported=[gap])), (legendary, packet()), (ordinary, packet()))


def production(graph, total, line=2, symbol='G', *, position=0):
    (producer,) = graph.select(Selector(position, 'mana-produced', line=line))
    (tap,) = graph.select(Selector(position, 'became-tapped', line=line))
    holder = str(position)
    actor = {'source': holder, 'object': holder, 'actor': 'you', 'activation_id': 'tap', 'token': False}
    face = {holder: graph.cards[position]}
    cost = dict(actor, origin='battlefield', object_controller='you', tapped=False, entered_this_turn=False)
    payment = Observation('became-tapped', cost, face, producer_key=tap.key)
    unit = Observation('mana-produced', dict(actor, mana_symbol=symbol), face, cast_payment=total)
    result = graph.replace_pending(producer, unit, (), payments=(payment,))
    assert result.permitted is True and result.observed and result.observed.completed
    return result.observed


def allocate(graph, total, units):
    action = cast(subject=total.spell, mana_value=4, origin='hand')
    facts = {'actor': 'you', 'object': total.spell, 'cast_id': total.cast_id, 'caster': action.actor}
    spell = Observation('spell-cast', facts, {total.spell: graph.cards[int(total.spell)]}, cast_payment=total)
    return assess(graph, action, (), spell, units, timing=True).paid


def test_legendary_filter_belongs_to_the_selected_mana_ability(graph):
    for subject, color, permitted in (('1', 'W', True), ('2', 'R', False)):
        total = CastPaymentTotal('S', subject, 'a', 4)
        unit = production(graph, total)
        base = production(graph, total, line=1, symbol='C')
        assert allocate(graph, total, (unit, 'G', 'G', color)) is permitted
        assert allocate(graph, total, (base, 'G', 'G', color)) is True
        assert allocate(graph, total, ('G', 'G', 'G', color)) is True
        assert allocate(graph, total, ('G', 'G', 'G', unit)) is False


def test_production_requires_one_completed_unit_on_the_same_cast(graph):
    total = CastPaymentTotal('S', '1', 'a', 4)
    unit = production(graph, total)
    units = (unit, 'G', 'G', 'W')
    assert allocate(graph, total, units) is True
    assert allocate(graph, total, (unit, unit, 'G', 'W')) is False
    assert allocate(graph, replace(total, cast_id='other'), units) is False
    assert allocate(graph, replace(total, mana_spent=3), units) is False
    for wrong in (
        replace(unit, completed=False),
        replace(unit, facts=dict(unit.facts, mana_symbol='C')),
        replace(unit, facts=dict(unit.facts, actor='opponent')),
        replace(unit, facts=dict(unit.facts, amount=2)),
        replace(unit, facts=dict(unit.facts, source='1')),
        replace(unit, producer_key=graph.payment_components[0].key),
    ):
        assert allocate(graph, total, (wrong, 'G', 'G', 'W')) is False
    for missing in (
        replace(unit, facts=dict(unit.facts, mana_symbol=None)),
        replace(unit, facts=dict(unit.facts, activation_id=None)),
        replace(unit, cast_payment=None),
    ):
        assert allocate(graph, total, (missing, 'G', 'G', 'W')) is None
    assert allocate(graph, total, units) is True


def test_receipt_requires_surviving_source_and_identified_cast(graph):
    total = CastPaymentTotal('S', '1', 'a', 4)
    unit = production(graph, total, symbol='W')
    units = ('G', 'G', 'G', unit)
    missing = replace(graph, abilities=tuple(e for e in graph.abilities if e.key != unit.producer_key))
    assert allocate(missing, total, units) is None
    assert allocate(missing, total, ('G', 'G', 'G', 'W')) is True
    assert allocate(graph, total, units) is True

    action = cast(subject=total.spell, mana_value=4, origin='hand')
    anonymous = Observation('spell-cast', {'actor': 'you', 'object': total.spell}, {total.spell: graph.cards[1]})
    assert assess(graph, action, (), anonymous, units, timing=True).paid is None
    named = replace(anonymous, facts=dict(anonymous.facts, cast_id='S'))
    assert assess(graph, action, (), named, units, timing=True).paid is True
