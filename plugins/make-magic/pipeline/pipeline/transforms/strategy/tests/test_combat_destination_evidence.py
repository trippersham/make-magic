"""Check attack destination guards and the entrant's independent selection snapshot."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, TRIGGER, card, packet, trigger
from pipeline.transforms.strategy.tests.test_attacking_players import guard
from pipeline.transforms.strategy.tests.test_combat_entry import attack, placement, scout, unblocked
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


@pytest.mark.parametrize('event', ['creature-attacks', 'creature-unblocked'])
def test_destination_kind_uses_only_the_attacked_participant(event):
    condition = dict(guard('objects', 'event.kind == "player"'), slot='destination')
    heard = trigger(event, subject='self', guards=[condition])
    ending = " and isn't blocked" if event == 'creature-unblocked' else ''
    source = card('Rider', 'Creature', f'Whenever this creature attacks a player{ending}, draw a card.')
    graph = deck((source, packet(dict(TRIGGER, triggers=[heard], effects=[DRAW]))))
    (edge,) = graph.select(Selector(0, 'draw-a-card', trigger=event))
    assert edge.trigger
    observation = attack() if event == 'creature-attacks' else unblocked(object='0')
    for fields, expected in [
        ({}, True),
        ({'kind': 'creature'}, True),
        ({'attack_target_kind': 'battle', 'kind': 'player'}, False),
        ({'attack_target_kind': 'planeswalker'}, False),
        ({'attack_target_kind': None, 'kind': 'player'}, None),
    ]:
        member = replace(observation, facts=observation.facts | fields, objects={'0': source})
        assert member.check(edge.trigger, holder='0') is expected
        matches = graph.combat_triggers(edge, [member])
        assert len(matches.triggers) == int(expected is True)
        assert bool(matches.unresolved) == (expected is None)


def test_symbolic_entry_checks_the_selected_object_without_inventing_resolution_or_control():
    action = placement()
    action['targets'][0]['eligible'].update(snapshot='objects', controller='you')
    graph = deck((scout(), packet(action)), (card('Rider', 'Creature — Demon'), packet()))
    (edge,) = graph.select(Selector(0, 'creature-enters-battlefield'))
    entrant = Member('body', 'object', 1, controller='you', owner='you', zone='hand', token=False)
    assert graph.attacking_entry(edge, entrant).attacking is True
    for changes, expected in [
        ({'controller': None}, None),
        ({'controller': 'p2'}, False),
        ({'owner': 'p2'}, False),
        ({'token': True}, False),
        ({'position': None, 'resolution': graph.cards[1]}, None),
        ({'position': 0, 'resolution': graph.cards[1]}, False),
    ]:
        assert graph.attacking_entry(edge, replace(entrant, **changes)).attacking is expected


def test_destination_kind_survives_player_projection():
    condition = dict(guard('objects', 'event.kind == "player"'), slot='destination')
    heard = trigger('player-is-attacked', subject='player', actor='either', guards=[condition])
    source = card('Watch', 'Enchantment', 'Whenever a player is attacked, draw a card.')
    graph = deck((source, packet(dict(TRIGGER, triggers=[heard], effects=[DRAW]))))
    (edge,) = graph.select(Selector(0, 'draw-a-card'))
    (hit,) = graph.combat_triggers(edge, [attack(kind='creature')]).triggers
    assert hit.player == 'p2'
    rejected = graph.combat_triggers(edge, [attack(attack_target_kind='battle', kind='player')])
    assert not rejected.triggers and not rejected.unresolved


def test_inconsistent_destination_aliases_leave_an_independent_listener_intact():
    condition = dict(
        guard('objects', 'event.kind == "player" && event.attack_target_kind == "battle"'), slot='destination'
    )
    bad = trigger('creature-attacks', subject='self', guards=[condition])
    good = trigger('creature-attacks', subject='self')
    source = card(
        'Rider',
        'Creature',
        'Whenever this creature attacks a player, draw a card.\nWhenever this creature attacks, draw a card.',
    )
    first = dict(TRIGGER, triggers=[bad], effects=[DRAW])
    second = dict(TRIGGER, line=2, triggers=[good], effects=[DRAW])
    graph = deck((source, packet(first, second)))
    assert graph.gaps and not graph.select(Selector(0, 'draw-a-card', line=1))
    (edge,) = graph.select(Selector(0, 'draw-a-card', line=2))
    assert graph.combat_triggers(edge, [attack()]).triggers


@pytest.mark.parametrize('side', ['you', 'opponent'])
def test_a_player_restriction_on_the_destination_uses_the_defenders_side(side):
    condition = dict(guard('objects', f'event.kind == "player" && event.player == "{side}"'), slot='destination')
    heard = trigger('creature-attacks', subject='any', actor='either', guards=[condition])
    target = 'you' if side == 'you' else 'an opponent'
    source = card('Watch', 'Enchantment', f'Whenever a creature attacks {target}, draw a card.')
    graph = deck((source, packet(dict(TRIGGER, triggers=[heard], effects=[DRAW]))))
    (edge,) = graph.select(Selector(0, 'draw-a-card'))
    other = 'opponent' if side == 'you' else 'you'
    for defender, expected in [(side, True), (other, False), (None, None)]:
        member = attack(actor='opponent', object_controller='p3', attack_target_actor=defender, player=other)
        matches = graph.combat_triggers(edge, [member])
        assert len(matches.triggers) == int(expected is True)
        assert bool(matches.unresolved) == (expected is None)
