"""Allocation of concrete mana and event-only prices on the selected ability."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.ability_restrictions import RestrictionFacts
from pipeline.transforms.strategy.casting_payments import assess_activation
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import card, packet
from pipeline.transforms.strategy.tests.test_activation_allocation import propose, tome
from pipeline.transforms.strategy.tests.test_cost_events import BASE, PUT, TAP
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_payment_contract import activate

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical activation prices')


def test_colored_route_preserves_the_other_symbols_and_the_tap():
    graph, draw, tap = tome('{1}{G/P}{W/P}')
    window = RestrictionFacts(draw.source_id, '0', controller='you', priority='you')

    def spend(units, *events, route: str | None = 'mana'):
        facts = {'actor': 'you', 'object': '0', 'activation_id': 'use', 'choice': route}
        offer = Observation('ability-activated', facts, {}, action=draw.source_id)
        return assess_activation(graph, draw, offer, units, window=window, payments=events)

    assert spend('CGW', tap, route='life') is None
    assert spend('CGW', tap, route=None) is None
    assert spend('CGW', replace(tap, facts=dict(tap.facts, activation_id='other'))) is False
    assert spend('CGW', tap) is True
    assert spend('CRW', tap) is False
    assert spend('CG', tap) is False
    assert spend('CGW') is False
    assert spend(('C', None, 'W'), tap) is None
    assert spend(None, tap) is None
    assert spend('CGW', tap) is True


def test_event_only_payment_is_separate_from_permission():
    source = card('Ledger', 'Artifact', '{T}, Put a -1/-1 counter on Ledger: Draw a card.')
    graph = deck((source, packet(activate(dict(BASE, events=[TAP, PUT])))))
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    facts = {'activation_id': 'use', 'actor': 'you', 'object': '0', 'object_controller': 'you', 'origin': 'battlefield'}
    tap, put = (
        Observation(part.output.event, dict(facts, tapped=False), {'0': source}, producer_key=part.key)
        for part in graph.payment_components
        if part.output
    )
    assert graph.replace_pending(draw, Observation('draw-a-card', {'actor': 'you', 'object': 'you'}, {}), ()).permitted
    assert propose(graph, draw, (), tap, put) is True
    assert propose(graph, draw, (), tap) is False
    assert propose(graph, draw, (), put) is False
    assert propose(graph, draw, (), tap, tap) is False
    assert propose(graph, draw, (), tap, replace(put, facts=dict(facts, actor='opponent'))) is False
    assert propose(graph, draw, (), tap, replace(put, facts=dict(facts, activation_id='prior'))) is False
    assert propose(graph, draw, (), tap, replace(put, completed=True)) is False
    assert propose(graph, draw, 'U', tap, put) is False
    assert propose(replace(graph, payments=()), draw, ()) is None
    assert propose(graph, draw, (), tap, put) is True


def test_explicit_no_priority_excludes_ordinary_mana_use_and_nonmana_use():
    from pipeline.transforms.strategy.tests.test_wc_grant_shapes import ACTIVATE
    from pipeline.transforms.strategy.tests.test_wc_mana_quantity import mana

    source = card('Pool', 'Land', '{T}: Add {U}.')
    graph = deck((source, packet(dict(ACTIVATE, participants=[], effects=[mana('U', 1)]))))
    (unit,) = graph.select(Selector(0, 'mana-produced'))
    (tap,) = graph.payment_components
    facts = {'activation_id': 'use', 'actor': 'you', 'object': '0', 'priority': False, 'origin': 'battlefield'}
    payment = Observation(
        'became-tapped', dict(facts, object_controller='you', tapped=False), {'0': source}, producer_key=tap.key
    )
    request = RestrictionFacts(unit.source_id, '0', controller='you', empty_stack=False)
    ordinary = replace(request, outside_payment=True)
    assert propose(graph, unit, (), payment, window=request, priority=False) is True
    assert propose(graph, unit, (), payment, window=ordinary, priority=False) is False
    assert propose(graph, unit, (), payment, window=ordinary) is None
    graph, draw, tap_offer = tome('{U}')
    use = replace(request, source=draw.source_id)
    assert propose(graph, draw, 'U', tap_offer, window=use, priority=False) is False
