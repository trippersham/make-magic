"""A damage observer may refer back to its source, independently of its recipient."""

import pytest

from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    CREATURE,
    RESULT,
    SPELL,
    TRIGGER,
    card,
    packet,
    ref,
    trigger,
    watcher,
)
from pipeline.transforms.strategy.tests.test_direct_graph import disable_reader
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

DAMAGE = 'damage-dealt'
RETURN = 'permanent-returned'
DESTROY = 'permanent-destroyed'
EXIT = 'permanent-leaves-battlefield'


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    disable_reader(monkeypatch)


def response(event, role='source', *, explicit_player=False):
    guard = {'slot': 'source', 'fragment': 't:human', 'bind': [], 'snapshot': 'objects', 'mv_above': None}
    input_port = trigger(DAMAGE, subject='player', actor='you', amount=None, guards=[guard])
    if explicit_player:
        input_port['match']['guards'].append(
            dict(guard, slot='recipient', fragment='', bind=[{'fact': 'kind', 'op': 'eq', 'value': 'player'}])
        )
    input_port['role'] = 'recipient'
    effect = dict(RESULT, event=event, subject=ref('trigger', role))
    text = "return it to its owner's hand" if event == RETURN else 'destroy it'
    return card('Field', 'Enchantment', f'Whenever a Human deals damage to you, {text}.'), packet(
        dict(TRIGGER, triggers=[input_port], effects=[effect])
    )


def directed():
    damage = dict(RESULT, event=DAMAGE, source=ref('body'), recipient=ref('you'), amount=1)
    spell = dict(SPELL, targets=[dict(CREATURE, controller='opponent')], effects=[damage])
    return card('Command', 'Instant', 'Target creature an opponent controls deals 1 damage to you.'), packet(spell)


def body(name, subtype):
    return card(name, 'Creature — ' + subtype), packet()


@pytest.mark.parametrize('event', [RETURN, DESTROY])
@pytest.mark.parametrize('explicit_player', [False, True])
def test_only_the_actual_damage_source_can_leave(event, explicit_player):
    pairs = [
        response(event, explicit_player=explicit_player),
        watcher(EXIT, actor='opponent', origin='battlefield'),
        body('Witness', 'Human'),
        body('Other', 'Ogre'),
    ]
    g = deck(*pairs, directed())
    assert not g.gaps
    reached = g.traverse()
    hits = [
        p
        for p in reached.paths
        if p.target.position == 0 and p.event == DAMAGE and p.target.output and p.target.output.event == EXIT
    ]
    assert [p.linked.card for p in hits if p.linked] == ['Witness']
    steps = [p for p in reached.paths if p.event == EXIT and p.source.position == 0]
    assert [p.subject for p in steps] == ['Witness']
    assert hits[0].continues_to(steps[0])
    changed = [pairs[0], watcher(EXIT, actor='you', origin='battlefield'), *pairs[2:], directed()]
    assert not any(p.source.position == 0 and p.event == EXIT for p in deck(*changed).traverse().paths)
    for reduced in (pairs, [*pairs[:2], pairs[3], directed()]):
        assert not any(p.source.position == 0 and p.event == EXIT for p in deck(*reduced).traverse().paths)


@pytest.mark.parametrize('role', [None, 'recipient'])
def test_damage_recipient_is_not_an_implicit_source(role):
    graph = deck(response(DESTROY, role), directed(), body('Witness', 'Human'))
    assert graph.gaps
    assert not graph.select(Selector(0, DESTROY))


def test_two_possible_sources_cannot_swap_identity_across_the_trigger():
    graph = deck(
        directed(),
        response(RETURN),
        watcher(EXIT, actor='opponent', origin='battlefield'),
        body('First', 'Human'),
        body('Second', 'Human'),
    )
    routes = graph.traverse()
    pairs = [
        (incoming.linked.card, departure.subject)
        for incoming in routes.paths
        if incoming.event == DAMAGE and incoming.linked
        for departure in routes.downstream(incoming)
        if departure.event == EXIT
    ]
    assert sorted(pairs) == [('First', 'First'), ('Second', 'Second')]
