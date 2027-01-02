"""Exercise both player counter declarations through the direct graph and its listeners."""

import pytest

from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.graph_observation import Selector, compile_graph, observe
from pipeline.transforms.strategy.tests.test_ability_bindings import SOURCE
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    RESULT,
    SLOT,
    TRIGGER,
    card,
    packet,
    ref,
    trigger,
    watcher,
)
from pipeline.transforms.strategy.tests.test_direct_graph import disable_reader
from pipeline.transforms.strategy.tests.test_trigger_links import record


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    disable_reader(monkeypatch)


def guard(condition):
    return dict(SOURCE, slot='object', fragment='', condition=condition)


def placement(kind):
    return dict(RESULT, event='counter-placed', subject=ref('recipient'), counter_kind=kind, quantity=4, placer=None)


def snapshot(result, *, recipient='either'):
    """Use a targeted player and independent listeners for each spelling and restriction."""
    kind = result.get('counter_kind', result['event']) or 'rad'
    text = f'When this creature enters, target player gets four {kind} counters.'
    source = card('Source', 'Creature', text)
    choice = dict(SLOT, id='recipient', kind='player', player=recipient, guards=[])
    entry = trigger('creature-enters-battlefield', subject='self')
    doc = packet(dict(TRIGGER, targets=[choice], triggers=[entry], effects=[result]))
    cards = [source]
    records = {source['oracle_id']: record(source, doc)}
    for event, kind in (
        ('rad', None),
        ('experience', None),
        ('energy', None),
        ('poisoned', None),
        ('counter-placed', None),
        ('counter-placed', 'rad'),
        ('counter-placed', 'poison'),
    ):
        guards = [guard(f'event.counter_kind == "{kind}"')] if kind else []
        _, listener = watcher(event, subject='player', actor='either', guards=guards)
        resource = kind or (event if event != 'counter-placed' else '')
        noun = f'{resource} counter' if resource else 'counter'
        target = card(kind or event, 'Enchantment', f'Whenever a player gets a {noun}, draw a card.')
        target['oracle_id'] = f'{event}-{kind}'
        cards.append(target)
        records[target['oracle_id']] = record(target, listener)
    graph = compile_graph(cards, records, set(load_assets().events))
    assert not graph.gaps
    return graph


def heard(graph):
    return [(p.event, p.target.card) for p in graph.traverse().paths if p.target.position]


@pytest.mark.parametrize('kind', ['rad', 'experience', 'energy'])
@pytest.mark.parametrize('named', [True, False])
def test_one_player_result_supplies_named_and_generic_listeners(kind, named):
    result = dict(RESULT, event=kind, subject=ref('recipient')) if named else placement(kind)
    graph = snapshot(result)
    (ability,) = graph.select(Selector(0, line=1))
    assert ability.output and ability.output.event == result['event']
    assert ability.quantity == (None if named else 4)
    ports = [(a, p) for a, p in graph.supplies if a.position == 0 and a.line]
    assert sorted(p.event for _, p in ports) == sorted([kind, 'counter-placed'])
    assert all(a is ability and p.guards == ability.output.guards for a, p in ports)
    assert ability.counter_kind == kind
    expected = [(kind, kind), ('counter-placed', 'counter-placed')]
    if kind == 'rad':
        expected.append(('counter-placed', 'rad'))
    walk = graph.traverse()
    (incoming,) = [p for p in walk.paths if p.target is ability]
    assert sorted((p.event, p.target.card) for p in walk.downstream(incoming)) == sorted(expected)
    assert not walk.unresolved


def test_player_identity_applies_to_both_supply_ports():
    graph = snapshot(placement('rad'), recipient='opponent')
    for event, target in [('rad', 1), ('counter-placed', 6)]:
        source = Selector(0, event)
        listener = Selector(target, 'draw-a-card', trigger=event)
        assert observe(graph, source, listener, participant='opponent').status == 'supported'
        assert observe(graph, source, listener, participant='you').status == 'incompatible'


def test_guards_constrain_both_views_and_cannot_create_a_missing_kind():
    blocked = dict(placement('rad'), guards=[guard('event.counter_kind == "poison"')])
    assert not heard(snapshot(blocked))
    assert heard(snapshot(placement(None))) == [('counter-placed', 'counter-placed')]
    assert not heard(snapshot(dict(placement(None), guards=[guard('event.counter_kind == "rad"')])))


def test_poison_placement_does_not_establish_a_loss():
    assert heard(snapshot(placement('poison'))) == [('counter-placed', 'counter-placed'), ('counter-placed', 'poison')]
    assert heard(snapshot(dict(RESULT, event='poisoned', subject=ref('recipient')))) == [('poisoned', 'poisoned')]


@pytest.mark.parametrize('kind', ['+1/+1', 'stun', 'rad'])
def test_object_placement_supplies_its_kind_without_becoming_a_player_event(kind):
    source = card('Host', 'Creature', f'When this creature enters, put four {kind} counters on it.')
    effect = dict(placement(kind), subject=ref('self'))
    entry = trigger('creature-enters-battlefield', subject='self')
    doc = packet(dict(TRIGGER, triggers=[entry], effects=[effect]))
    for required, expected in [(kind, 'supported'), ('charge', 'incompatible')]:
        target, listener = watcher('counter-placed', guards=[guard(f'event.counter_kind == "{required}"')])
        graph = compile_graph(
            [source, target],
            {source['oracle_id']: record(source, doc), target['oracle_id']: record(target, listener)},
            set(load_assets().events),
        )
        assert not graph.gaps
        assert [p.event for a, p in graph.supplies if a.position == 0 and a.line] == ['counter-placed']
        verdict = observe(graph, Selector(0, 'counter-placed'), Selector(1, 'draw-a-card'), participant=0)
        assert verdict.status == expected
