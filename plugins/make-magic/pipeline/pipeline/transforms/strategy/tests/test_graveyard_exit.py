"""A movement into exile must be discoverable from both ends of the same edge."""

import pytest

from pipeline.transforms.strategy.graph_observation import Selector, observe
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACT,
    CREATURE,
    RESULT,
    card,
    packet,
    ref,
    watcher,
)
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.token_rules import Cost


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def graveyard_choice(destination='exile', mana='{1}', origin='graveyard'):
    text = (
        'Exile target creature card from your graveyard.'
        if destination == 'exile'
        else 'Return target creature card from your graveyard to your hand.'
    )
    source = card('Vessel', 'Artifact', '{1}, {T}: ' + text)
    slot = dict(CREATURE, controller='you', zone=origin)
    move = dict(RESULT, event='recursion-from-graveyard', subject=ref('body'), destination=destination, tapped=None)
    action = dict(ACT, targets=[slot], cost=Cost(mana=mana, tap=True).model_dump(), effects=[move])
    return deck(
        (source, packet(action)),
        watcher('card-exiled', origin='graveyard'),
        (card('Body', 'Creature'), packet()),
        (card('Land', 'Land'), packet()),
        (
            card('Observer', 'Enchantment', 'Whenever a permanent is exiled, draw a card.'),
            watcher('card-exiled', origin='battlefield')[1],
        ),
    )


def test_one_paid_graveyard_exit_reaches_an_exile_listener():
    view = graveyard_choice()
    (original,) = view.select(Selector(0, 'recursion-from-graveyard'))
    (alias,) = [(a, p) for a, p in view.secondary if a.position == 0 and p.event == 'card-exiled']
    action, event = alias
    assert action is original and action.cost == Cost(mana='{1}', tap=True)
    assert event.origin == 'graveyard' and event.fragment == 't:creature'
    issued = Selector(0, 'card-exiled')
    assert observe(view, issued, Selector(1, 'draw-a-card'), participant=2).status == 'supported'
    assert observe(view, issued, Selector(1, 'draw-a-card'), participant=3).status == 'incompatible'
    assert observe(view, issued, Selector(4, 'draw-a-card'), participant=2).status != 'supported'


@pytest.mark.parametrize('change', [{'destination': 'hand'}, {'origin': 'hand'}, {'mana': '{2}'}])
def test_a_different_move_or_unproven_price_cannot_emit_the_alias(change):
    view = graveyard_choice(**change)
    assert not any(a.position == 0 and p.event == 'card-exiled' for a, p in view.supplies)


def test_exit_keeps_the_original_discard_filter_on_every_route():
    from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ, SPELL
    from pipeline.transforms.strategy.tests.test_executable_events import discard

    choose = dict(
        discard(),
        result_id='earlier',
        subject=dict(OBJ, zone='hand', destination='graveyard', controller='you', fragment='t:creature'),
    )
    exile = dict(RESULT, event='recursion-from-graveyard', subject=ref('earlier'), destination='exile', tapped=None)
    view = deck(
        (
            card('Relay', 'Sorcery', 'Discard a creature card, then exile that card from your graveyard.'),
            packet(dict(SPELL, effects=[choose, exile])),
        ),
        watcher('card-exiled', actor='either', origin='graveyard'),
        (card('Body', 'Creature'), packet()),
        (card('Rock', 'Artifact'), packet()),
    )
    result = Selector(0, 'card-exiled')
    draw = Selector(1, 'draw-a-card')
    assert observe(view, result, draw, participant=2).status == 'supported'
    assert observe(view, result, draw, participant=3).status == 'incompatible'


@pytest.mark.parametrize(
    'before,after',
    [
        ('', ''),
        ('Exile the top card of your library. ', ''),
        ('', ' Exile this spell.'),
    ],
)
def test_an_authored_destination_cannot_reverse_a_printed_return_to_hand(before, after):
    from pipeline.transforms.strategy.tests.test_ability_compiler import SPELL

    source = card(
        'Recover', 'Instant', before + 'Return target creature card from your graveyard to your hand.' + after
    )
    move = dict(RESULT, event='recursion-from-graveyard', subject=ref('body'), destination='exile', tapped=None)
    doc = packet(dict(SPELL, targets=[dict(CREATURE, zone='graveyard', controller='you')], effects=[move]))
    view = deck((source, doc), watcher('card-exiled', origin='graveyard'), (card('Body', 'Creature'), packet()))
    assert view.gaps
    assert not view.select(Selector(0, 'recursion-from-graveyard'))
    assert not observe(view, Selector(0, 'card-exiled'), Selector(1, 'draw-a-card'), participant=2).witnesses


def test_a_trigger_bound_exit_cannot_exile_an_unrelated_card():
    from pipeline.transforms.strategy.tests.test_ability_compiler import TRIGGER, trigger

    source = card('Toll', 'Enchantment', 'Whenever you discard a creature card, exile that card from your graveyard.')
    move = dict(RESULT, event='recursion-from-graveyard', subject=ref('trigger'), destination='exile', tapped=None)
    action = dict(TRIGGER, triggers=[trigger('discard', fragment='t:creature', origin='hand')], effects=[move])
    view = deck(
        (source, packet(action)),
        watcher('card-exiled', actor='either', origin='graveyard'),
        (card('Body', 'Creature'), packet()),
        (card('Stone', 'Artifact'), packet()),
    )
    draw = Selector(1, 'draw-a-card')
    exile = Selector(0, 'card-exiled')
    assert observe(view, exile, draw, participant=2).witnesses
    assert not observe(view, exile, draw, participant=3).witnesses


@pytest.mark.parametrize('modifier,fragment', [('', ''), ('creature ', 't:creature'), ('land ', 't:land')])
def test_an_exit_alias_cannot_hide_an_unrelated_missing_exile(modifier, fragment):
    from pipeline.transforms.strategy.graph_observation import check_absence
    from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ, SPELL

    source = card('Purge', 'Sorcery', f'Exile a {modifier}card from your graveyard. Exile target creature.')
    first = dict(
        RESULT,
        event='recursion-from-graveyard',
        subject=dict(OBJ, zone='graveyard', controller='you', fragment=fragment),
        destination='exile',
        tapped=None,
    )
    view = deck((source, packet(dict(SPELL, targets=[CREATURE], effects=[first]))))
    result = check_absence(
        view,
        Selector(0, 'card-exiled', line=1, origin='battlefield'),
        required=(Selector(0, 'became-target', line=1, origin='battlefield'),),
    )
    result.verify()
    assert result.status == 'unknown'


def test_a_player_exiling_cards_is_the_same_exit_with_the_original_filter():
    from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ, SPELL

    source = card('Passage', 'Sorcery', 'Each player exiles all creature cards from their graveyard.')
    exit_result = dict(
        RESULT,
        event='recursion-from-graveyard',
        subject=dict(OBJ, zone='graveyard', controller='either', fragment='t:creature'),
        destination='exile',
        tapped=None,
    )
    view = deck(
        (source, packet(dict(SPELL, effects=[exit_result]))),
        watcher('card-exiled', actor='either', origin='graveyard'),
        (card('Body', 'Creature'), packet()),
        (card('Stone', 'Artifact'), packet()),
    )
    draw = Selector(1, 'draw-a-card')
    exit_view = Selector(0, 'card-exiled')
    assert observe(view, exit_view, draw, participant=2).witnesses
    assert not observe(view, exit_view, draw, participant=3).witnesses


def test_a_library_exile_cannot_supply_the_destination_of_a_graveyard_move():
    from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ, SPELL

    text = 'Exile the top card of your library, then put target creature card from your graveyard into your hand.'
    top = dict(RESULT, event='card-exiled', subject=dict(OBJ, controller='you', zone='library', destination='exile'))
    move = dict(RESULT, event='recursion-from-graveyard', subject=ref('body'), destination='exile', tapped=None)
    action = dict(
        SPELL, moves_library=True, targets=[dict(CREATURE, zone='graveyard', controller='you')], effects=[top, move]
    )
    view = deck((card('Recovery', 'Sorcery', text), packet(action)))
    assert view.select(Selector(0, 'card-exiled', origin='library'))
    assert view.gaps and not view.select(Selector(0, 'recursion-from-graveyard'))


@pytest.mark.parametrize(('destination', 'expected'), [('exile', 'supported'), ('battlefield', 'incompatible')])
def test_exile_listener_has_the_same_destination_as_the_underlying_move(destination, expected):
    from pipeline.transforms.strategy.tests.test_trigger_links import EXILE, activation

    guard = {
        'fragment': '',
        'slot': 'object',
        'snapshot': 'objects',
        'condition': f'event.destination == "{destination}"',
    }
    graph = deck(
        (card("Agatha's Soul Cauldron", 'Legendary Artifact', EXILE), packet(activation())),
        (card('Devoted Druid', 'Creature — Elf Druid'), packet()),
        watcher('card-exiled', actor='either', origin='graveyard', guards=[guard]),
    )
    (exile,) = graph.select(Selector(0, 'card-exiled'))
    assert exile.output and exile.output.origin == 'graveyard'
    link = observe(graph, Selector(0, 'card-exiled'), Selector(2, 'draw-a-card'), participant=1)
    assert link.status == expected
