"""Cast targets and noncast enchant choices stay with their own occurrences."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member, ParticipantEvidence
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    DRAW,
    OBJ,
    RESULT,
    SPELL,
    TRIGGER,
    card,
    packet,
    ref,
    trigger,
)
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_guard_traversal import authored_guard
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_default_roles import declaration
from pipeline.transforms.strategy.tests.test_wc_target_eligibility import property_card

MOVE = 'recursion-from-graveyard'
ENTER = 'permanent-enters-battlefield'
ATTACH = 'permanent-attached'


@pytest.fixture
def graph(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    source = card(
        'Repair and Recharge',
        'Sorcery',
        'Return target artifact, enchantment, or planeswalker card from your graveyard to the battlefield.',
    )
    target = dict(
        OBJ,
        zone='graveyard',
        fragment='(t:artifact or t:enchantment or t:planeswalker)',
        controller='either',
        token=False,
        guards=[authored_guard('event.object_owner == event.actor')],
    )
    move = dict(RESULT, event=MOVE, subject=ref('chosen'), destination='battlefield', tapped=None)
    action = dict(SPELL, targets=[named(targeting=True, eligible=target)], effects=[move])
    listener = card(
        'Eidolon of Blossoms', 'Enchantment Creature', 'Whenever an enchantment you control enters, draw a card.'
    )
    draw = dict(TRIGGER, triggers=[trigger(ENTER, fragment='t:enchantment')], effects=[DRAW])
    board = deck(
        (source, declaration(action)),
        property_card('Rancor', 'Enchant creature', 'Enchantment — Aura'),
        (card('Grizzly Bears', 'Creature — Bear'), packet()),
        (card('Runeclaw Bear', 'Creature — Bear'), packet()),
        property_card('Nimble Mongoose', 'Shroud'),
        property_card('Animate Dead', 'Enchant creature card in a graveyard', 'Enchantment — Aura'),
        (card('Island', 'Basic Land — Island'), packet()),
        (listener, declaration(draw)),
    )
    assert not board.gaps
    return board


@pytest.mark.parametrize('alias', ['attached_to', 'recipient'])
@pytest.mark.parametrize(('source', 'zone'), [('1', 'battlefield'), ('5', 'graveyard')])
def test_cast_keeps_the_selected_creature(graph, alias, source, zone):
    rows = {str(i): c for i, c in enumerate(graph.cards)}
    (entry,) = [p for a, p in graph.native if a.object_id == source and p.event == ENTER]
    (attach,) = [p for a, p in graph.secondary if a.object_id == source and p.event == ATTACH]
    selection = Observation(
        'became-target',
        {
            'object': '2',
            'origin': zone,
            'token': False,
            'targeting_kind': 'spell',
            'targeting_source': source,
            'targeting_cast': True,
            'actor': 'you',
            'targeting_controller': 'you',
            'target_count': 1,
        },
        rows,
    )
    for who, expected in [('2', True), ('3', False), ('2', True)]:
        facts = {'object': source, 'source': source, 'actor': 'you', 'origin': 'stack', 'cast': True}
        proposal = Observation(ENTER, facts | {alias: who}, rows, rows, trigger=selection)
        attached = Observation(
            ATTACH, {'attachment': source, 'object': who, 'actor': 'you', 'origin': zone}, rows, rows, trigger=selection
        )
        assert proposal.check(entry, holder=source, producer=True) is expected
        assert attached.check(attach, holder=source, producer=True) is expected


@pytest.mark.parametrize('alias', ['attached_to', 'recipient'])
@pytest.mark.parametrize('identity', ['5', 'returning'])
def test_return_checks_the_chosen_aura_before_entry_and_at_listener(graph, alias, identity):
    (edge,) = graph.select(Selector(0, MOVE))
    (listener,) = graph.select(Selector(7, 'draw-a-card'))
    rows = {str(i): c for i, c in enumerate(graph.cards)}
    rows[identity] = rows['5']
    member = Member(identity, 'object', 5, owner='you', zone='graveyard', token=False)
    evidence = ParticipantEvidence(edge, {'chosen': (member,)}, {}, 'you')
    facts = {
        'object': identity,
        'origin': 'graveyard',
        'destination': 'battlefield',
        'actor': 'you',
        'object_owner': 'you',
        'token': False,
        'cast': False,
    }
    for who, zone, token, expected in [
        ('2', 'graveyard', False, True),
        ('2', 'battlefield', False, False),
        ('6', 'graveyard', False, False),
        ('2', 'graveyard', True, False),
        ('2', None, False, None),
        (None, None, None, None),
        ('2', 'graveyard', False, True),
    ]:
        current = rows | ({who: dict(rows[who], zone=zone, token=token)} if who else {})
        pending = Observation(MOVE, facts | {alias: who}, rows, current, participants=evidence)
        outcome = graph.replace_pending(edge, pending, ())
        assert outcome.permitted is expected
        assert bool(outcome.observed) is (expected is True)
        assert graph.matches_outcome(listener, outcome) is expected
    assert outcome.observed
    changed = replace(
        outcome.observed, facts=facts | {alias: '6'}, resolution=rows | {'6': dict(rows['6'], zone='battlefield')}
    )
    assert graph.matches_outcome(listener, replace(outcome, observed=changed)) is False
    conflict = replace(pending, facts=facts | {'recipient': '2', 'attached_to': '3'})
    assert graph.bind_pending(edge, conflict)[0] is False


def test_linked_attachment_respects_original_graveyard_target(monkeypatch):
    from pipeline.transforms.strategy.graph_builder import CANONICAL
    from pipeline.transforms.strategy.tests.test_reanimation_evidence import choice, edge, linked

    if not CANONICAL:
        pytest.skip('Canonical assignments')
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    board, rows, entry = linked(False)
    attach = edge(board, ATTACH)
    current = rows | {'1': dict(rows['1'], zone='battlefield'), 'other': dict(rows['1'], zone='battlefield')}
    for who, expected in [('1', True), ('other', False), ('1', True)]:
        facts = {'attachment': '0', 'object': who, 'actor': 'you', 'origin': 'battlefield'}
        pending = Observation(ATTACH, facts, current, current, trigger=entry, participants=choice(attach))
        assert board.replace_pending(attach, pending, ()).permitted is expected
