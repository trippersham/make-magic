"""An Aura's cast, entry and return have different participants and restrictions."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.card_rules import Endpoint
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member, ParticipantEvidence
from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ, RESULT, SPELL, card, packet, ref
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_guard_traversal import authored_guard
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_default_roles import declaration
from pipeline.transforms.strategy.tests.test_wc_target_eligibility import property_card

AURA = 'Enchantment — Aura'
RETURN = 'recursion-from-graveyard'


@pytest.fixture
def board(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    source = card('Aura Retrieval', 'Sorcery', 'Return target enchantment card from your graveyard to the battlefield.')
    target = dict(
        OBJ,
        zone='graveyard',
        fragment='t:enchantment',
        controller='either',
        token=False,
        guards=[authored_guard('event.object_owner == event.actor')],
    )
    move = dict(RESULT, event=RETURN, subject=ref('chosen'), destination='battlefield', tapped=None)
    action = dict(SPELL, targets=[named(targeting=True, eligible=target)], effects=[move])
    graph = deck(
        (source, declaration(action)),
        property_card('Rancor', 'Enchant creature', AURA),
        (card('Grizzly Bears', 'Creature — Bear'), packet()),
        (card('Island', 'Basic Land — Island'), packet()),
        property_card('Nimble Mongoose', 'Shroud'),
        property_card("Shardmage's Rescue", 'Enchant creature you control', AURA),
        property_card('Animate Dead', 'Enchant creature card in a graveyard', AURA),
    )
    assert not graph.gaps
    return graph


@pytest.mark.parametrize('position', [1, 6])
def test_aura_selection_checks_only_its_own_offered_count(board, position):
    (port,) = [p for a, p in board.secondary if a.position == position and p.event == 'became-target']
    facts = {'object': '2', 'origin': port.origin, 'actor': 'you', 'token': False}
    target = Observation(port.event, facts, {'2': board.cards[2]})
    assert target.check(port, holder=None, producer=True) is True
    for count, expected in [(1, True), (2, False), (0, False), (True, None), (None, None), (1, True)]:
        proposed = replace(target, facts=dict(facts, target_count=count))
        assert proposed.check(port, holder=None, producer=True) is expected
        assert proposed.check(port, holder=None) is True
        assert proposed.check(Endpoint.model_validate(port.model_dump()), holder=None, producer=True) is True


def test_cast_entry_uses_current_recipient_and_keeps_controllers_separate(board):
    objects = {str(i): face for i, face in enumerate(board.cards)}

    def check(source, recipient, current, **extra):
        (port,) = [p for a, p in board.native if a.object_id == source and p.event == 'permanent-enters-battlefield']
        facts = dict(object=source, source=source, actor='you', origin='stack', recipient=recipient, cast=True, **extra)
        return Observation(port.event, facts, objects, current).check(port, holder=source, producer=True)

    assert check('1', '2', objects) is True
    assert check('1', '2', objects | {'2': {'type_line': 'Artifact'}}) is False
    assert check('1', '2', {'1': objects['1']}) is None
    assert check('1', '2', None) is None
    assert check('1', None, objects) is None
    assert check('1', '4', objects) is False
    assert check('1', 'mongoose-7', objects | {'mongoose-7': objects['4']}) is False
    assert check('1', 'bear-7', objects | {'bear-7': objects['2']}) is True
    assert check('1', '2', objects | {'2': dict(objects['2'], zone='exile')}) is False
    assert check('1', '2', objects, attached_to='3') is False
    assert check('5', '2', objects) is None
    controlled = objects | {'2': dict(objects['2'], controller='opponent')}
    assert check('5', '2', controlled, recipient_controller='you') is False
    assert check('5', '2', objects, recipient_controller='opponent') is False
    assert check('5', '2', objects, recipient_controller='you') is True
    assert check('1', '2', objects) is True


@pytest.mark.parametrize('identity', ['1', 'returning'])
def test_return_targets_the_aura_but_only_attaches_to_the_recipient(board, identity):
    (edge,) = board.select(Selector(0, RETURN))
    objects = {str(i): face for i, face in enumerate(board.cards)}
    objects[identity] = objects['1']
    member = Member(identity, 'object', 1, owner='you', zone='graveyard', token=False)
    chosen = ParticipantEvidence(edge, {'chosen': (member,)}, {}, 'you')
    facts = {
        'object': identity,
        'origin': 'graveyard',
        'destination': 'battlefield',
        'actor': 'you',
        'object_owner': 'you',
        'token': False,
        'cast': False,
    }

    def check(recipient, expected, current=objects):
        move = Observation(RETURN, dict(facts, recipient=recipient), objects, current, participants=chosen)
        outcome = board.replace_pending(edge, move, ())
        assert outcome.permitted is expected
        assert (outcome.observed is not None) is (expected is True)

    check('2', True)
    check('3', False)
    check('2', False, objects | {'2': {'type_line': 'Artifact'}})
    check('2', None, {identity: objects['1']})
    check(None, None)
    check(identity, False)
    check('4', True)
    check('mongoose-7', True, objects | {'mongoose-7': objects['4']})
    check('2', True)
    # The printed creature and its earlier type cannot prove an attachment at resolution.
    incomplete = Observation(RETURN, dict(facts, recipient='2'), objects)
    assert board.bind_pending(edge, incomplete)[0] is None
    for recipient, expected in [('2', True), ('3', False), (None, None)]:
        move = Observation(RETURN, dict(facts, attached_to=recipient), objects, objects, participants=chosen)
        assert board.bind_pending(edge, move)[0] is expected
