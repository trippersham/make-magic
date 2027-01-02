"""A reveal needs its own participant even when the source mentions the library."""

import pytest

from pipeline.transforms.strategy.graph_observation import Selector, observe
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACT,
    OBJ,
    RESULT,
    SPELL,
    TRIGGER,
    card,
    packet,
    ref,
    trigger,
    watcher,
)
from pipeline.transforms.strategy.tests.test_ability_permissions import SHOW, STATIC
from pipeline.transforms.strategy.tests.test_direct_graph import disable_reader
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_named_reveals import REST
from pipeline.transforms.strategy.token_rules import Cost

SHOWN = Selector(0, 'card-revealed')
DRAW = Selector(1, 'draw-a-card')
SELF = dict(SHOW, from_top=None, subject=ref('self'))


@pytest.fixture(autouse=True, params=['reader', 'direct'])
def builder(request, monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', request.param)
    if request.param == 'direct':
        disable_reader(monkeypatch)


@pytest.mark.parametrize(
    'source,action,effect',
    [
        (
            card(
                'Narset, Parter of Veils',
                'Legendary Planeswalker — Narset',
                '\u22122: Look at the top four cards of your library. You may reveal a noncreature, nonland card '
                f'from among them and put it into your hand. {REST}',
            ),
            dict(ACT, cost=Cost(loyalty=-2).model_dump()),
            dict(SELF, result_id='pick'),
        ),
        (
            card(
                'Heirloom Blade',
                'Artifact — Equipment',
                'Whenever equipped creature dies, you may reveal cards from the top of your library until you reveal '
                'a creature card that shares a creature type with it. Put that card into your hand and the rest on '
                'the bottom of your library in a random order.',
            ),
            dict(
                TRIGGER,
                triggers=[
                    dict(
                        trigger('permanent-dies', actor='either', origin='battlefield', fragment='t:creature'),
                        same_as=ref('self', via='equipped'),
                    )
                ],
            ),
            SELF,
        ),
        (
            card(
                "Herald's Horn",
                'Artifact',
                "At the beginning of your upkeep, look at the top card of your library. If it's a creature card "
                'of the chosen type, you may reveal it and put it into your hand.',
            ),
            dict(TRIGGER, triggers=[trigger('upkeep-begins', subject='player')]),
            dict(SELF, subject=ref('self', 'subject'), result_id='shown'),
        ),
        (
            card(
                'Demonic Consultation',
                'Instant',
                'Choose a card name. Exile the top six cards of your library, then reveal cards from the top of '
                'your library until you reveal a card with the chosen name. Put that card into your hand and '
                'exile all other cards revealed this way.',
            ),
            SPELL,
            dict(SELF, result_id='pool', conditions=['until you reveal a card with the chosen name']),
        ),
    ],
    ids=['loyalty', 'attachment', 'upkeep', 'spell'],
)
def test_source_cannot_replace_a_library_selection(source, action, effect):
    doc = packet(dict(action, moves_library=True, effects=[effect]))
    view = deck((source, doc), watcher('card-revealed', actor='either'))
    assert observe(view, SHOWN, DRAW, participant=0).status == 'missing'
    assert view.gaps and not view.select(SHOWN)


def test_named_card_from_a_previous_move_can_be_revealed_but_the_source_cannot():
    source = card('Study', 'Sorcery', 'Exile the top card of your library face down. Reveal it.')
    move = dict(RESULT, event='card-exiled', result_id='picked', subject=dict(OBJ, zone='library', destination='exile'))

    def read(subject):
        action = dict(SPELL, moves_library=True, effects=[move, dict(SELF, subject=subject)])
        return deck(
            (source, packet(action)), watcher('card-revealed', actor='either'), (card('Page', 'Land'), packet())
        )

    for subject in (ref('self'), ref('self', 'subject'), ref(['picked', 'self']), ref('missing')):
        broken = read(subject)
        assert broken.gaps and not broken.select(SHOWN)
        assert len(broken.select(Selector(0, 'card-exiled'))) == 1
    intact = read(ref('picked'))
    (shown,) = intact.select(SHOWN)
    assert shown.output and shown.output.origin == 'exile'
    (moved,) = intact.select(Selector(0, 'card-exiled'))
    assert intact.dependencies(shown) == (moved,)
    assert observe(intact, SHOWN, DRAW, participant=2).status == 'supported'


def test_found_card_keeps_its_search_when_top_is_the_destination():
    source = card(
        'Mystical Tutor',
        'Instant',
        'Search your library for an instant or sorcery card, reveal it, then shuffle and put that card on top.',
    )
    search = dict(
        RESULT,
        event='search-library',
        subject=ref('you'),
        library_owner=None,
        maximum=1,
        result_id='pick',
        found=dict(OBJ, zone='library', fragment='(t:instant or t:sorcery)'),
    )
    show = dict(SELF, subject=ref('pick', 'found'))
    action = dict(SPELL, moves_library=True, effects=[search, show])
    view = deck((source, packet(action)), watcher('card-revealed', actor='either'), (card('Page', 'Sorcery'), packet()))
    (shown,) = view.select(SHOWN)
    (searched,) = view.select(Selector(0, 'search-library'))
    assert view.dependencies(shown) == (searched,)
    assert observe(view, SHOWN, DRAW, participant=2).status == 'supported'


def test_a_source_can_reveal_itself_before_a_library_shuffle():
    source = card(
        'Blightsteel Colossus',
        'Artifact Creature — Phyrexian Golem',
        'If Blightsteel Colossus would be put into a graveyard from anywhere, reveal Blightsteel Colossus '
        "and shuffle it into its owner's library instead.",
    )
    replaces = trigger('card-enters-graveyard', actor='either', subject='self')
    action = dict(STATIC, modifies=replaces, moves_library=True, effects=[SELF])
    view = deck((source, packet(action)), watcher('card-revealed', actor='either'))
    (shown,) = view.select(SHOWN)
    assert shown.output and shown.output.subject == 'self'
    assert observe(view, SHOWN, DRAW, participant=0).status == 'supported'


def test_an_unrelated_move_cannot_supply_a_library_reveal():
    source = card(
        'Study', 'Sorcery', 'Exile a card from your hand. Look at the top card of your library. You may reveal it.'
    )
    move = dict(RESULT, event='card-exiled', result_id='picked', subject=dict(OBJ, zone='hand', destination='exile'))
    action = dict(SPELL, moves_library=True, effects=[move, dict(SELF, subject=ref('picked'))])
    view = deck((source, packet(action)), watcher('card-revealed', actor='either'), (card('Page', 'Land'), packet()))
    assert view.gaps and not view.select(SHOWN)
    assert view.select(Selector(0, 'card-exiled'))


def test_an_attacker_is_not_the_top_card():
    source = card(
        'Scout', 'Creature', 'Whenever this creature attacks, look at the top card of your library. You may reveal it.'
    )
    match = trigger('creature-attacks', subject='self')
    action = dict(TRIGGER, triggers=[match], moves_library=True, effects=[dict(SELF, subject=ref('trigger'))])
    view = deck((source, packet(action)), watcher('card-revealed', actor='either'))
    assert view.gaps and not view.select(SHOWN)


def test_a_new_selection_from_the_top_cannot_reveal_a_prior_exile():
    source = card(
        'Study',
        'Sorcery',
        'Exile the top two cards of your library, then reveal cards from the top of your library '
        'until you reveal a land card.',
    )
    move = dict(
        RESULT, event='card-exiled', result_id='removed', subject=dict(OBJ, zone='library', destination='exile')
    )
    action = dict(SPELL, moves_library=True, effects=[move, dict(SELF, subject=ref('removed'))])
    view = deck((source, packet(action)))
    assert view.gaps and not view.select(SHOWN)
    assert view.select(Selector(0, 'card-exiled'))
