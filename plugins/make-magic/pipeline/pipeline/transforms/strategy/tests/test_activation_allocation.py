"""A proposed activation must cover this price, with this payer's events and mana."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import casting_payments
from pipeline.transforms.strategy.ability_restrictions import RestrictionFacts
from pipeline.transforms.strategy.action_values import action_values
from pipeline.transforms.strategy.event_evidence import CastPaymentTotal, Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import card, packet
from pipeline.transforms.strategy.tests.test_cost_events import BASE, TAP
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_produced_mana_allocation import production
from pipeline.transforms.strategy.tests.test_wc_grant_shapes import ACTIVATE
from pipeline.transforms.strategy.tests.test_wc_mana_quantity import mana
from pipeline.transforms.strategy.tests.test_wc_payment_contract import activate
from pipeline.transforms.strategy.tests.test_wc_quantity_binding import CHANGE, PRICE, activation, upgrade

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical activation prices')


def propose(graph, edge, units, *payments, choice=None, window=None, **changes):
    facts = {'actor': 'you', 'object': edge.object_id, 'activation_id': 'use'}
    event = Observation('ability-activated', facts | changes, {}, action=edge.source_id, announcement=choice)
    window = window or RestrictionFacts(edge.source_id, edge.object_id, 'you', 'you', 'you', True, True)
    return casting_payments.assess_activation(graph, edge, event, units, window=window, payments=payments)


def tome(price):
    source = card('Tome', 'Artifact', f'{price}, {{T}}: Draw a card.')
    graph = deck((source, packet(activate(dict(BASE, mana=price, events=[TAP])))))
    (tap,) = graph.payment_components
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    common = {'activation_id': 'use', 'source': '0', 'object': '0', 'actor': 'you'}
    payment = Observation(
        'became-tapped',
        dict(common, object_controller='you', origin='battlefield', tapped=False),
        {'0': source},
        producer_key=tap.key,
    )
    return graph, draw, payment


def test_exact_slots_and_restrictions_are_independent_of_the_pool():
    graph, draw, tap = tome('{3}{U}{U}')
    window = RestrictionFacts(draw.source_id, '0', 'you', 'you', 'you', True, True, unspent=('C', 'C', 'C', 'U', 'U'))
    for units, want in (
        ('GBCUU', True),
        ('CCCU', False),
        ('CCCCU', False),
        ('CCCCUU', False),
        ('UUCCC', False),
        (('C', 'C', 'C', None, 'U'), None),
        (None, None),
        ('CCCUU', True),
    ):
        assert propose(graph, draw, units, tap, window=window) is want
    for priority, want in [('opponent', False), (None, None), ('you', True)]:
        assert propose(graph, draw, 'CCCUU', tap, window=replace(window, priority=priority)) is want


def test_activated_payment_checks_spent_unit_and_tap_together():
    graph, draw, tap = tome('{U}')
    for changes, want in (
        ({}, True),
        ({'mana_spent': 0}, False),
        ({'mana_spent': True}, False),
        ({'actor': 'opponent'}, False),
        ({'source_controller': 'opponent'}, False),
        ({'object_controller': 'opponent'}, False),
        ({'activation_id': 'other'}, False),
        ({'activation_id': None}, None),
        ({'object': 'other'}, False),
        ({'object': None}, None),
        ({'source': 'other'}, False),
    ):
        assert propose(graph, draw, 'U', tap, **changes) is want
    assert propose(graph, draw, 'C', tap) is False
    assert propose(graph, draw, '', tap) is False
    assert propose(graph, draw, 'U') is False
    assert propose(graph, draw, 'U', tap, tap) is False
    for changes, want in (
        ({'tapped': True}, False),
        ({'actor': 'opponent'}, False),
        ({'source_controller': 'opponent'}, False),
        ({'object_controller': 'opponent'}, False),
        ({'activation_id': None}, None),
        ({'activation_id': 'foreign'}, False),
        ({'tapped': None}, None),
    ):
        assert propose(graph, draw, 'U', replace(tap, facts=tap.facts | changes)) is want
    assert propose(replace(graph, payments=()), draw, 'U') is None
    assert propose(graph, draw, 'U', tap) is True


def test_chosen_x_supplies_each_generic_slot_on_this_occurrence():
    graph, draw, tap = tome('{X}{X}{U}')
    use = action_values(graph, draw, actor='you', identity='use', chosen_x=1)
    assert propose(graph, draw, 'CCU', tap, choice=use) is True
    assert propose(graph, draw, 'CU', tap, choice=use) is False
    foreign_graph, foreign, _ = tome('{X}{X}{U}')
    unrelated = action_values(foreign_graph, foreign, actor='you', identity='use', chosen_x=1)
    assert propose(graph, draw, 'CCU', replace(tap, announcement=unrelated), choice=use) is False
    assert propose(graph, draw, 'CCU', tap) is None
    assert propose(graph, draw, 'CCU', tap, choice=replace(use, identity='other')) is False
    assert propose(graph, draw, 'U', tap, choice=replace(use, chosen_x=0)) is True


def test_zero_treasures_require_a_choice_and_the_black_mana():
    source = card('Grim Hireling', 'Creature — Tiefling Rogue', f'{{B}}, {PRICE}: {CHANGE}')
    graph = deck((source, packet(upgrade(activation()))))
    (fee,) = graph.payment_components
    (effect,) = graph.select(Selector(0, 'power-toughness-changed'))
    use = action_values(graph, fee, actor='you', identity='use', chosen_x=0)
    facts = {'activation_id': 'use', 'object': 'a', 'actor': 'you', 'object_controller': 'you', 'origin': 'battlefield'}
    fee_event = Observation(
        'permanent-sacrificed', facts, {'a': {'type_line': 'Artifact — Treasure'}}, producer_key=fee.key
    )
    assert propose(graph, effect, 'B', choice=use) is True
    assert propose(graph, effect, '', choice=use) is False
    assert propose(graph, effect, 'B') is None
    assert propose(graph, effect, 'B', choice=replace(use, chosen_x=1)) is False
    assert propose(graph, effect, 'B', fee_event, choice=use) is False
    assert propose(graph, effect, 'B', fee_event, choice=replace(use, chosen_x=1)) is True
    assert propose(graph, effect, 'B', choice=replace(use, actor='opponent')) is False


def test_completed_units_keep_their_source_and_cannot_pay_twice():
    source = card('Island', 'Land', '{T}: Add {U}.')
    target = card('Tome', 'Artifact', '{1}{U}: Draw a card.')
    graph = deck(
        (source, packet(dict(ACTIVATE, participants=[], effects=[mana('U', 1)]))),
        (target, packet(activate(dict(BASE, mana='{1}{U}')))),
    )
    (draw,) = graph.select(Selector(1, 'draw-a-card'))
    unit = production(graph, None, line=1, symbol='U')
    assert propose(graph, draw, ('C', unit)) is True
    assert propose(graph, draw, (unit, unit)) is False
    other = RestrictionFacts(draw.source_id, '1', 'opponent', 'opponent', 'opponent', True, True)
    assert propose(graph, draw, ('C', unit), window=other, actor='opponent') is False
    for wrong in (
        replace(unit, completed=False),
        replace(unit, facts=dict(unit.facts, actor='opponent')),
        replace(unit, facts=dict(unit.facts, amount=2)),
        replace(unit, facts=dict(unit.facts, source='1')),
        replace(unit, cast_payment=CastPaymentTotal('cast', '1', 'you', 2)),
    ):
        assert propose(graph, draw, ('C', wrong)) is False
    assert propose(graph, draw, ('C', replace(unit, facts=dict(unit.facts, activation_id=None)))) is None
    assert propose(graph, draw, ('C', unit)) is True
