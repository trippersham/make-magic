"""A listener needs a compatible dealer and recipient on the actual damage occurrence."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import lifelink
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import watcher
from pipeline.transforms.strategy.tests.test_damage_prevention import guard
from pipeline.transforms.strategy.tests.test_damage_rules import damage, events, shield
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_pending_replacement import modifier
from pipeline.transforms.strategy.tests.test_wc_lifelink import hit, printed, shield_one


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


@pytest.mark.parametrize(
    'changes, expected',
    [
        ({'amount': 0}, False),
        ({'amount': True}, False),
        ({'amount': -1}, False),
        ({'quantity': 2}, False),
        ({'combat': False}, False),
        ({'object': None, 'victim_type': None}, None),
        ({'victim_type': None}, None),
        ({'object': None}, None),
        ({'object': 'dealer'}, False),
        ({'object': 'you'}, False),
        ({'dealer_controller_id': 'seat'}, False),
        ({'dealer_controller_id': 'dealer'}, False),
        ({'dealer_controller': 'opponent'}, False),
        ({'victim_type': 'planeswalker'}, False),
    ],
)
def test_combat_listener_requires_a_positive_hit_to_the_player(changes, expected):
    source = guard('event.controller == "you"', slot='source')
    graph = deck(watcher('combat-damage-dealt', subject='player', actor='either', guards=[source]))
    (edge,) = graph.select(Selector(0, 'draw-a-card'))
    facts = {
        'dealer': 'dealer',
        'dealer_controller': 'you',
        'actor': 'opponent',
        'object': 'seat',
        'victim_type': 'player',
        'combat': True,
        'occurrence': 'step',
        'amount': 1,
    }
    contact = Observation('combat-damage-dealt', facts, {'dealer': {'type_line': 'Creature'}}, action=edge.source_id)
    assert graph.damage_listener(edge, contact) is True
    assert graph.damage_listener(edge, replace(contact, facts=facts | changes)) is expected
    assert graph.damage_listener(edge, contact) is True


def test_only_surviving_combat_damage_can_supply_a_general_listener():
    wall = modifier('Wall', 'Prevent all damage that would be dealt to players.', damage('either', 'player'), shield())
    graph = deck(wall, watcher('damage-dealt', subject='player', actor='either', amount=None))
    (edge,) = graph.select(Selector(1, 'draw-a-card'))
    pending = replace(hit(object='seat', victim_type='player', combat=True), event='combat-damage-dealt')
    for modifiers, heard in (([], True), (graph.modifiers, False), ([], True)):
        result = graph.external_damage(pending, modifiers)
        assert graph.matches_outcome(edge, result) is heard
        assert graph.damage_listener(edge, result.proposed) is False
    for changes in ({'amount': 0}, {'combat': False}, {'object': '0'}):
        assert graph.damage_listener(edge, replace(pending, facts=pending.facts | changes)) is False


def test_uncontrolled_lifelink_keeps_owner_gain_separate_from_counter_placement():
    graph = deck(printed(), shield_one())
    (keyword,) = graph.traverse().with_property('lifelink')
    pending = hit(dealer_controller=None, infect=True, wither=True)
    result = lifelink.resolve(graph, keyword, pending, graph.modifiers, uncontrolled=True)
    assert events(result) == [('damage-prevented', None, 1), ('counter-placed', '-1/-1', 1), ('lifegain', None, 1)]
    _, counters, gain = result.consequences
    assert counters.facts['placer'] is None
    assert gain.facts['object'] == 'opponent'
    assert counters.trigger is gain.trigger is result.observed
