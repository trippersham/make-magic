"""Printed self triggers and replacement uncertainty on completed face-down entries."""

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import BASE, OBJ, card, packet, ref, trigger
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_library_contract import library_slot
from pipeline.transforms.strategy.tests.test_named_counters import guard
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_movement import CLAUSE
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, effect, spell

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical participant declarations')
ENTER = 'creature-enters-battlefield'


def triggered(condition, result, **kw):
    return dict(
        ACTION,
        kind='triggered',
        created_by=None,
        missing_trigger=None,
        participants=[],
        triggers=[condition],
        effects=[result],
        **kw,
    )


def build(event, *, own_entry=ENTER):
    """Use the top-card instruction of each source and the same two entry listeners."""
    slot = library_slot(top=1)
    slot['eligible']['destination'] = 'battlefield'
    move = effect(event=event, subject=ref('selected'))
    if event == 'card-manifested':
        source = card('Soul Summons', 'Sorcery', 'Manifest the top card of your library.')
        action = spell([slot], move)
    elif event == 'recursion-from-graveyard':
        source = card('Zombify', 'Sorcery', 'Return target creature card from your graveyard to the battlefield.')
        target = named(
            'body',
            targeting=True,
            eligible=dict(OBJ, zone='graveyard', token=False, controller='you', fragment='t:creature'),
        )
        action = spell(
            [target],
            effect(
                event=event,
                subject=ref('body'),
                destination='battlefield',
                entry_controller='you',
                tapped=None,
                optional=False,
            ),
        )
    else:
        source = card(
            'Cryptic Coat',
            'Artifact — Equipment',
            'When this Equipment enters, cloak the top card of your library, then attach this Equipment to it.',
        )
        action = triggered(trigger('permanent-enters-battlefield', subject='self'), move)
        action['participants'] = [slot]
    player = {'kind': 'player', 'player': 'you', 'guards': []}
    draw = triggered(trigger(own_entry, subject='self'), effect(event='draw-a-card', subject=player, quantity=1))
    life = triggered(
        trigger(ENTER, subject='other', actor='either'), effect(event='lifegain', subject=player, quantity=1)
    )
    match = trigger(ENTER, actor='either', snapshot='resolution', guards=[guard('!event.token && !event.cast')])[
        'match'
    ]
    exile = effect(event='card-exiled', subject=ref('trigger', 'subject'), optional=False)
    rule = {'kind': 'pending', 'match': match, 'clause': CLAUSE, 'disposition': {'kind': 'substitute', 'result': exile}}
    replace = dict(ACTION, kind='static', line=2, effects=[effect(replace=rule)])
    flash = dict(BASE, keyword={'name': 'flash', 'clause': 'Flash'})
    graph = deck(
        (source, packet(action)),
        (card('Elvish Visionary', 'Creature — Elf Shaman', 'When this creature enters, draw a card.'), packet(draw)),
        (
            card('Soul Warden', 'Creature — Human Cleric', 'Whenever another creature enters, you gain 1 life.'),
            packet(life),
        ),
        (
            card('Containment Priest', 'Creature — Human Cleric', 'Flash\n' + CLAUSE, keywords=['Flash']),
            packet(replace, keywords=[flash]),
        ),
    )
    assert not graph.gaps
    return graph


def propose(graph, event, zone, *, entrant=None):
    (producer,) = graph.select(Selector(0, event))
    facts = {
        'object': '1',
        'actor': 'you',
        'object_owner': 'you',
        'origin': 'library',
        'destination': 'battlefield',
        'token': False,
        'cast': False,
        'library_rank': 1,
    }
    if event == 'recursion-from-graveyard':
        facts['origin'] = 'graveyard'
        del facts['library_rank']
    objects = {'1': graph.cards[1], '3': dict(graph.cards[3], zone=zone)}
    resolution = objects if entrant is None else {**objects, '1': entrant}
    return graph.replace_pending(producer, Observation(event, facts, objects, resolution), graph.modifiers)


@pytest.mark.parametrize('event', ['card-manifested', 'card-cloaked'])
def test_only_external_creature_listener_hears_face_down_entry(event):
    graph = build(event)
    (printed,) = graph.select(Selector(1, 'draw-a-card'))
    (external,) = graph.select(Selector(2, 'lifegain'))
    outcome = propose(graph, event, 'graveyard')
    assert outcome.observed and outcome.observed.event == event
    assert graph.matches_outcome(external, outcome) is True
    assert graph.matches_outcome(printed, outcome) is False


def test_face_up_return_keeps_the_printed_listener():
    event = 'recursion-from-graveyard'
    graph = build(event)
    (printed,) = graph.select(Selector(1, 'draw-a-card'))
    assert graph.matches_outcome(printed, propose(graph, event, 'graveyard')) is True


def test_priest_presence_changes_surviving_event_independently_of_permission():
    graph = build('card-manifested')
    for zone, status, event in [
        ('battlefield', 'substituted', 'card-exiled'),
        ('graveyard', 'unchanged', 'card-manifested'),
        (None, 'unknown', None),
    ]:
        result = propose(graph, 'card-manifested', zone)
        assert result.permitted is True
        assert result.status == status
        assert (result.observed.event if result.observed else None) == event


@pytest.mark.parametrize('declared,wanted', [('permanent-enters-battlefield', True), (ENTER, False)])
def test_an_entry_index_must_not_become_a_creature_requirement(declared, wanted):
    event = 'recursion-from-graveyard'
    graph = build(event, own_entry=declared)
    (printed,) = graph.select(Selector(1, 'draw-a-card', trigger=ENTER))
    (external,) = graph.select(Selector(2, 'lifegain'))
    # A creature card from the graveyard can enter as a noncreature artifact.
    moved = propose(graph, event, 'graveyard', entrant={'type_line': 'Artifact'})
    assert moved.observed
    assert graph.matches_outcome(printed, moved) is wanted
    assert graph.matches_outcome(external, moved) is False
