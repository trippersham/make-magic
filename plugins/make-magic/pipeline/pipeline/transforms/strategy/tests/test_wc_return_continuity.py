"""One self-cast trigger must return the card chosen by its own actor."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member, ParticipantEvidence
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    EMPTY,
    OBJ,
    RESULT,
    TRIGGER,
    card,
    packet,
    ref,
    trigger,
)
from pipeline.transforms.strategy.tests.test_ability_contract import accepted
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_guard_traversal import authored_guard
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_action_permissions import migrate


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def return_action(*, owned=True, controlled=True):
    zone = 'your graveyard' if owned else 'a graveyard'
    controller = ' under your control' if controlled and not owned else ''
    offer = f'you may return target Angel or Human creature card from {zone} to the battlefield{controller}.'
    text = f'When you cast this spell, {offer}'
    eligible = dict(
        OBJ,
        zone='graveyard',
        destination='battlefield',
        token=False,
        controller='either',
        guards=[authored_guard('event.object_owner == event.actor')] if owned else [],
    )
    options = [dict(eligible, fragment=f't:{kind} t:creature') for kind in ('angel', 'human')]
    target = named('chosen', targeting=True, eligible={'one_of': options})
    move = dict(
        RESULT,
        event='recursion-from-graveyard',
        subject=ref('chosen'),
        optional=True,
        conditions=[offer],
        destination='battlefield',
        tapped=None,
    )
    if controlled:
        move['entry_controller'] = 'you'
    action = dict(
        TRIGGER,
        moves_library=False,
        triggers=[trigger('spell-cast', subject='self')],
        targets=[target],
        effects=[move],
    )
    return text, action


def build(*, owned=True, controlled=True):
    text, action = return_action(owned=owned, controlled=controlled)
    raw = dict(EMPTY, abilities=[action])
    graph = deck(
        (card('Caller', 'Creature', text), accepted(migrate(raw) if CANONICAL else raw)),
        (card('Wing', 'Creature — Angel'), packet()),
        (card('Scout', 'Creature — Human'), packet()),
    )
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, 'recursion-from-graveyard'))
    assert edge.single_target and edge.targets and edge.optional
    return graph, edge


def proposal(graph, edge, member):
    cast = Observation(
        'spell-cast',
        {'object': edge.object_id, 'actor': 'you', 'caster': 'Ada', 'cast_id': 'cast'},
        {},
        action=edge.source_id,
    )
    facts = {
        'object': 'selected',
        'actor': 'you',
        'object_owner': 'you',
        'origin': 'graveyard',
        'destination': 'battlefield',
        'token': False,
    }
    objects = {'selected': graph.cards[member.position], 'another': graph.cards[member.position]}
    return Observation(
        edge.output.event,
        facts,
        objects,
        resolution=objects,
        trigger=cast,
        action=edge.source_id,
        participants=ParticipantEvidence(edge, {'chosen': (member,)}, {}, 'Ada'),
    )


def test_entry_controller_binds_the_producer_independently_of_graveyard_ownership():
    for controlled, shifted in [(True, False), (False, True)]:
        graph, edge = build(controlled=controlled)
        member = Member('selected', 'object', 1, owner='Ada', zone='graveyard', token=False)
        pending = replace(proposal(graph, edge, member), trigger=None, participants=None)
        assert edge.output
        assert edge.controller_on_entry('Ada') == ('Ada' if controlled else None)
        for actor, owner, expected in [
            ('you', 'you', True),
            ('opponent', 'opponent', shifted),
            ('you', 'opponent', False),
            ('you', None, None),
            (None, 'you', None),
            ('you', 'you', True),
        ]:
            move = replace(pending, facts={**pending.facts, 'actor': actor, 'object_owner': owner})
            assert move.check(edge.output, holder=edge.object_id, producer=True) is expected


@pytest.mark.parametrize('position', [1, 2])
def test_cast_target_and_return_must_qualify_together(position):
    graph, edge = build()
    selected = Member('selected', 'object', position, owner='Ada', zone='graveyard', token=False)
    valid = proposal(graph, edge, selected)
    cast, proof = valid.trigger, valid.participants
    assert cast and proof and edge.trigger
    assert cast.check(edge.trigger, holder=edge.object_id) is True
    assert graph.participants(edge, proof.assignments, actor='Ada').possible is True

    def check(pending, expected):
        assert graph.bind_pending(edge, pending)[0] is expected
        outcome = graph.replace_pending(edge, pending, ())
        assert outcome.permitted is expected
        assert (outcome.observed is not None) is (expected is True)

    def move(**facts):
        return replace(valid, facts={**valid.facts, **facts})

    def selection(*members, actor='Ada'):
        return replace(valid, participants=ParticipantEvidence(edge, {'chosen': members}, {}, actor))

    check(valid, True)
    check(move(actor='opponent', object_owner='opponent'), False)
    check(move(object_owner='opponent'), False)
    check(move(object_owner=None), None)
    check(move(actor=None), None)
    check(move(object='another'), False)
    check(move(object=None), None)
    check(move(cast_id='cast', caster='Ada'), True)
    check(move(cast_id='different'), False)
    check(move(caster='Ben'), False)
    check(move(object_controller='opponent'), False)
    check(move(owner='opponent'), False)
    check(replace(valid, trigger=replace(cast, action=edge.source_id._replace(position=1))), False)
    check(replace(valid, trigger=None), None)
    check(replace(valid, trigger=replace(cast, event='permanent-enters-battlefield')), False)
    for key, bad in [('actor', 'opponent'), ('object', 'another'), ('caster', 'Ben')]:
        check(replace(valid, trigger=replace(cast, facts={**cast.facts, key: bad})), False)
        check(replace(valid, trigger=replace(cast, facts={**cast.facts, key: None})), None)
    check(replace(valid, participants=None), None)
    check(replace(valid, participants=replace(proof, edge=replace(edge))), False)
    check(replace(valid, participants=replace(proof, assignments={})), None)
    unknown = replace(valid, participants=replace(proof, assignments={'unrelated': (selected,)}))
    if CANONICAL:
        # An undeclared slot is an invalid query. A valid slot holding the wrong card
        # remains an ordinary negative interaction above.
        with pytest.raises(ValueError, match='out-of-scope participant declaration'):
            graph.bind_pending(edge, unknown)
        with pytest.raises(ValueError, match='out-of-scope participant declaration'):
            graph.replace_pending(edge, unknown, ())
    else:
        check(unknown, False)
    check(selection(), False)
    check(selection(replace(selected, identity=None)), None)
    check(selection(selected, actor=''), None)
    # Relative roles can stay symbolic. A concrete seat requires a concrete caster.
    symbolic = replace(cast, facts={'actor': 'you', 'object': edge.object_id})
    check(replace(valid, trigger=symbolic), None)
    for side, expected in [('you', True), ('opponent', False)]:
        role = selection(replace(selected, owner=side), actor=side)
        check(replace(role, trigger=symbolic), expected)
    check(selection(selected, replace(selected, identity='another')), False)
    check(selection(replace(selected, owner='Ben'), actor='Ben'), False)
    check(selection(replace(selected, owner='Ben', controller='Ada')), False)
    check(selection(replace(selected, owner=None)), None)
    check(selection(replace(selected, zone='exile')), False)
    check(selection(replace(selected, token=True)), False)
    check(replace(valid, resolution=None), None)
    check(replace(valid, resolution={'another': graph.cards[position]}), None)
    check(replace(valid, resolution={'selected': {'type_line': 'Kindred Sorcery — Angel'}}), False)
    check(valid, True)


def test_return_under_your_control_can_select_another_owners_card_when_unrestricted():
    graph, edge = build(owned=False)
    target = Member('selected', 'object', 2, owner='Ben', zone='graveyard', token=False)
    pending = proposal(graph, edge, target)
    other = replace(pending, facts={**pending.facts, 'object_owner': 'opponent'})
    assert graph.bind_pending(edge, other)[0] is True
    assert graph.bind_pending(edge, pending)[0] is False
    assert graph.bind_pending(edge, other)[0] is True


def test_self_cast_return_requires_consistent_cast_citations():
    graph, edge = build()
    casts = {a.position: a for a, port in graph.native if port.event == 'spell-cast'}
    own, other = casts[0], casts[1]
    selected = Member('selected', 'object', 1, owner='Ada', zone='graveyard', token=False)
    valid = proposal(graph, edge, selected)

    trigger = valid.trigger
    assert trigger is not None

    def check(cause, key, expected):
        incoming = replace(trigger, cause=cause, producer_key=key)
        outcome = graph.replace_pending(edge, replace(valid, trigger=incoming), ())
        assert outcome.permitted is expected
        assert (outcome.observed is not None) is expected

    check(own.source_id, own.key, True)
    check(other.source_id, other.key, False)
    check(other.source_id, own.key, False)
    check(own.source_id, other.key, False)
    check(own.source_id, None, True)
    check(None, own.key, True)
