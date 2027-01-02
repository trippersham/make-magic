"""The controller on a damage source belongs to that participant alone."""

import pytest

from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_attacking_players import guard
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_grouped_combat import DAMAGED, HIT, hit, listener


@pytest.mark.parametrize('event', [HIT, DAMAGED])
@pytest.mark.parametrize('fact', ['controller', 'source_controller', 'dealer_controller'])
def test_damage_controller_is_bound_to_the_damage_source(monkeypatch, event, fact):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    source = dict(guard('objects', f'event.{fact} == "you"'), slot='source', fragment='t:creature')
    graph = deck(
        listener(event, 'creatures you control deal combat damage to a player', subject='player', guards=[source])
    )
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, 'draw-a-card', trigger=event))
    read = graph.combat_triggers
    assert len(read(edge, [hit(), hit('b')]).triggers) == (1 if event == DAMAGED else 2)
    assert not read(edge, [hit(controller='opponent')]).triggers
    assert read(edge, [hit(controller=None, source_controller='you')]).unresolved
    assert not read(edge, [hit(controller='opponent', source_controller='you')]).triggers
    # Another ability can cause the damage. Its own controller is independent.
    assert read(edge, [hit(controller='you', source_controller='opponent')]).triggers


def test_damage_source_alias_cannot_erase_an_existing_restriction(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    source = dict(
        guard('objects', 'event.source_controller == "you" && event.dealer_controller == "opponent"'), slot='source'
    )
    graph = deck(listener(DAMAGED, 'creatures deal combat damage to a player', subject='player', guards=[source]))
    assert graph.gaps
    assert not graph.select(Selector(0, 'draw-a-card', trigger=DAMAGED))


def test_selecting_action_cannot_supply_the_target_controller(monkeypatch):
    from pipeline.transforms.strategy.event_evidence import Observation

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    target = dict(guard('objects', 'event.controller == "you"'), slot='target')
    graph = deck(listener('became-target', 'something you control becomes a target', subject='any', guards=[target]))
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, 'draw-a-card', trigger='became-target'))
    trigger = edge.trigger
    assert trigger

    def read(**facts):
        return Observation('became-target', {'object': 'piece', **facts}, {'piece': {'type_line': 'Creature'}}).check(
            trigger, holder=edge.object_id
        )

    assert read(object_controller='you', controller='opponent', targeting_controller='opponent') is True
    assert read(object_controller='opponent', controller='you') is False
    assert read(targeting_controller='you', controller='you') is None


@pytest.mark.parametrize('kind', ['spell', 'ability'])
@pytest.mark.parametrize('redirected', [True, False])
def test_targeting_actor_is_the_controller_of_the_cause(kind, redirected):
    """Battle Mammoth cares who controls the targeting action, even after redirection."""
    from pipeline.transforms.strategy.bindings import Guard
    from pipeline.transforms.strategy.card_rules import Endpoint
    from pipeline.transforms.strategy.event_evidence import Observation

    trigger = Endpoint(
        event='became-target',
        subject='any',
        actor='opponent',
        fragment='',
        guards=[Guard.equals('object_controller', 'you')],
    )
    facts = {
        'object': 'body',
        'actor': 'opponent',
        'targeting_kind': kind,
        'object_controller': 'you',
        'targeting_controller': 'opponent',
        'redirected': redirected,
    }

    def read(**change):
        return Observation('became-target', facts | change, {}).check(trigger, holder='holder')

    assert read() is True
    assert read(object_controller='opponent') is False
    assert read(actor=None) is None
    assert read(actor='you') is False
    assert read(targeting_controller=None) is True
    assert read(targeting_controller='you') is False
    assert read() is True
