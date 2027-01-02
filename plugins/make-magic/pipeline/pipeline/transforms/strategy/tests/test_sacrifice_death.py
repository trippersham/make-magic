"""Sacrifices supply conditional battlefield departures on the very same permanent (CR 700.4, 701.21a)."""

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector, observe
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACT,
    DRAW,
    MAKE,
    RESULT,
    SPELL,
    SPIRIT,
    TOKEN,
    TRIGGER,
    archived_packet,
    card,
    packet,
    ref,
    trigger,
)
from pipeline.transforms.strategy.tests.test_cost_events import BASE
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_payment_contract import SAC, sacrifice

DIES = 'permanent-dies'


def outlet(fragment, amount, mana=None):
    cost = dict(BASE, mana=mana, events=[sacrifice(fragment=fragment)])
    gain = dict(RESULT, event='lifegain', quantity=amount, subject=ref('you'))
    return archived_packet(dict(ACT, cost=cost, effects=[gain]))


def listener(fragment, result, *, actor='you', **fields):
    match = trigger(DIES, fragment=fragment, actor=actor, origin='battlefield')
    return archived_packet(dict(TRIGGER, triggers=[match], effects=[result]), **fields)


@pytest.fixture
def graph(monkeypatch):
    """Isolate the relevant printed abilities, including Titania's second line."""
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    orb = card('Zuran Orb', 'Artifact', 'Sacrifice a land: You gain 2 life.')
    claws = card('Claws of Gix', 'Artifact', '{1}, Sacrifice a permanent: You gain 1 life.')
    titania = card(
        'Titania, Protector of Argoth',
        'Legendary Creature — Elemental',
        'Whenever a land you control is put into a graveyard from the battlefield, '
        'create a 5/3 green Elemental creature token.',
    )
    elemental = dict(SPIRIT, type_line='Token Creature — Elemental', colors=['G'], power=5, toughness=3)
    make = dict(MAKE, definition='elemental', subject=dict(TOKEN, controller='you'), result_id=None, quantity=1)
    land = listener('t:land', make, tokens=[{'definition': 'elemental', 'token': elemental}])
    liliana = card(
        'Liliana, Dreadhorde General',
        'Legendary Planeswalker — Liliana',
        'Whenever a creature you control dies, draw a card.',
    )
    marauder = card(
        'Fangren Marauder',
        'Creature — Beast',
        'Whenever an artifact is put into a graveyard from the battlefield, you may gain 5 life.',
    )
    gain = dict(
        RESULT, event='lifegain', subject=ref('you'), quantity=5, optional=True, conditions=['you may gain 5 life.']
    )
    treasure = dict(make, definition=None, rule='treasure')
    rich = card('Strike It Rich', 'Sorcery', 'Create a Treasure token.')
    quest = card(
        'Quest for Ancient Secrets',
        'Enchantment',
        'Whenever a card is put into your graveyard from anywhere, you may put a quest counter on this enchantment.',
    )
    counter = dict(
        RESULT,
        event='counter-placed',
        subject=ref('self'),
        quantity=1,
        placer=None,
        counter_kind='quest',
        optional=True,
        conditions=['you may put a quest counter on this enchantment.'],
    )
    arrival = dict(TRIGGER, triggers=[trigger('card-enters-graveyard', token=False)], effects=[counter])
    result = deck(
        (orb, outlet('t:land', 2)),
        (claws, outlet('', 1, '{1}')),
        (titania, land),
        (liliana, listener('t:creature', DRAW)),
        (marauder, listener('t:artifact', gain, actor='either')),
        (card('Swamp', 'Basic Land — Swamp'), packet()),
        (card('Dryad Arbor', 'Land Creature — Forest Dryad'), packet()),
        (card('Aftermath Analyst', 'Creature — Elf Detective'), packet()),
        (rich, archived_packet(dict(SPELL, effects=[treasure]))),
        (quest, archived_packet(arrival)),
    )
    assert not result.gaps
    return result


def test_each_sacrifice_retains_both_restrictions(graph):
    def hits(source, listener):
        return {
            p.position
            for p in paths
            if p.source.position == source and p.target.position == listener and p.position is not None
        }

    paths = [p for p in graph.traverse().paths if p.event == DIES and p.producer.event == SAC]
    assert hits(0, 3) == {6}  # Only Dryad Arbor is both land and creature.
    assert hits(1, 3) == {2, 4, 6, 7}
    assert hits(0, 2) == hits(1, 2) == {5, 6}
    assert hits(1, 4) == {0, 1}
    (hit,) = observe(graph, Selector(0, SAC), Selector(2, 'token-created'), participant=5).witnesses
    assert hit.event == DIES and hit.target.quantity == 1
    assert 'The sacrificed permanent must reach the graveyard.' in hit.conditions


def test_treasure_is_an_artifact_but_neither_a_creature_nor_a_card(graph):
    (treasure,) = graph.select(Selector(8, 'token-created'))
    walk = graph.traverse()
    assert any(p.source.position == 1 and p.position == 0 and p.target.position == 9 for p in walk.paths)
    paths = [
        p
        for p in walk.paths
        if p.source.position == 1 and p.producer.event == SAC and p.participant == ('token', treasure.key)
    ]
    assert [(p.event, p.target.position) for p in paths] == [(DIES, 4)]


def test_completed_sacrifice_requires_the_matching_move(graph):
    (price,) = graph.select(Selector(1, SAC))
    (land,) = graph.select(Selector(2, 'token-created'))
    (creature,) = graph.select(Selector(3, 'draw-a-card'))
    facts = {
        'actor': 'you',
        'origin': 'battlefield',
        'destination': 'graveyard',
        'token': False,
        'object_controller': 'you',
    }
    unknown = Observation(SAC, dict(facts, object='5'), {'5': {}})
    assert graph.matches_outcome(land, graph.replace_pending(price, unknown, ())) is None
    for position, changes, expected in (
        (5, {'destination': 'exile'}, (False, False)),
        (5, {'object_controller': 'opponent'}, (False, False)),
        (5, {'origin': 'hand'}, (False, False)),
        (7, {}, (False, True)),
        (6, {}, (True, True)),
        (5, {}, (True, False)),
    ):
        key = str(position)
        proposal = Observation(SAC, dict(facts, object=key) | changes, {key: graph.cards[position]})
        outcome = graph.replace_pending(price, proposal, ())
        assert tuple(graph.matches_outcome(watcher, outcome) for watcher in (land, creature)) == expected
