"""A sole target must still supply the creator when a linked token is proposed."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member, ParticipantEvidence
from pipeline.transforms.strategy.tests.test_ability_compiler import BASE, archived_packet, card, packet, watcher
from pipeline.transforms.strategy.tests.test_ability_contract import accepted
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_linked_token_controller import (
    ARTIFACT,
    CREATOR,
    LEVELER,
    ROUTES,
    exchange,
    leveler,
    listener,
    removal,
)


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def creation(edge, name, target, token_type, trigger=None):
    return Observation(
        'token-created',
        {'actor': 'opponent', 'object': 'new', 'token': True},
        {'new': {'type_line': token_type}},
        trigger=trigger,
        participants=ParticipantEvidence(edge, {name: (target,)}, {}, 'A'),
    )


@pytest.mark.parametrize('route', ROUTES)
def test_linked_creation_rechecks_the_only_target_without_requiring_its_destruction(route):
    rule = {'name': 'indestructible', 'clause': 'Indestructible', 'value': None, 'mana': None, 'land_type': None}
    graph = deck(
        (LEVELER, accepted(leveler(CREATOR))),
        (card('Shield', 'Artifact', 'Indestructible'), packet(keywords=[dict(BASE, keyword=rule)])),
        listener(ARTIFACT, 'opponent'),
    )
    (maker,) = graph.select(Selector(0, 'token-created', trigger=route))
    (selection,) = graph.select(Selector(0, 'became-target', trigger=route))
    (heard,) = graph.select(Selector(2, trigger=ARTIFACT))
    assert graph.dependencies(maker) == (selection,)
    assert maker.tapped and maker.quantity == 1
    incoming = Observation(route, {'object': '0', 'actor': 'you', 'declared': True}, {'0': LEVELER})
    target = Member('rock', 'object', 1, zone='battlefield', controller='B', owner='C')
    artifact = {'type_line': 'Artifact'}
    land = {'type_line': 'Artifact Land'}
    pending = creation(maker, 'target_1', target, 'Artifact — Powerstone', incoming)

    def check(proposal, expected):
        result = graph.replace_pending(maker, proposal, ())
        assert result.permitted is expected
        assert (result.observed is not None) is (expected is True)
        assert graph.matches_outcome(heard, result) is expected

    legal = replace(pending, resolution={'rock': artifact})
    check(legal, True)
    changed = replace(target, resolution=land)
    assert graph.participants(maker, {'target_1': (changed,)}, actor='A').possible is True
    check(creation(maker, 'target_1', changed, 'Artifact — Powerstone', incoming), False)
    check(replace(pending, resolution={'rock': land, 'other': artifact}), False)
    if route == 'creature-attacks':
        # The attacker can select itself. Its printed face cannot bypass its current type.
        source = replace(target, identity=maker.object_id, position=0, controller='A', resolution=land)
        own = creation(maker, 'target_1', source, 'Artifact — Powerstone', incoming)
        own = replace(own, facts={**own.facts, 'actor': 'you'})
        assert graph.bind_pending(maker, own)[0] is False
    check(replace(pending, resolution={'other': artifact}), None)
    check(replace(pending, resolution={'rock': {}}), None)
    duplicate = creation(maker, 'target_1', replace(target, resolution=artifact), 'Artifact — Powerstone', incoming)
    check(replace(duplicate, resolution={'rock': land}), False)
    check(replace(legal, participants=None), None)
    check(replace(legal, facts={**legal.facts, 'actor': 'you'}), False)
    check(replace(legal, trigger=replace(incoming, facts={'object': 'other', 'actor': 'you'})), False)
    check(replace(legal, participants=ParticipantEvidence(maker, {}, {}, 'A')), None)
    check(replace(legal, participants=ParticipantEvidence(maker, {'target_1': ()}, {}, 'A')), False)
    (sibling,) = [edge for edge in graph.select(Selector(0, 'token-created')) if edge is not maker]
    check(replace(legal, participants=ParticipantEvidence(sibling, {'target_1': (target,)}, {}, 'A')), False)
    check(legal, True)


def test_creature_target_uses_the_same_recheck_for_a_different_token_and_action():
    graph = deck((removal(), exchange()), (card('Body', 'Creature'), packet()))
    (maker,) = graph.select(Selector(0, 'token-created'))
    body = Member('victim', 'object', 1, zone='battlefield', controller='B', token=False)
    pending = creation(maker, 'body', body, 'Creature — Spirit')
    for kind, expected in [('Creature', True), ('Artifact', False), ('Artifact Creature', True)]:
        proposal = replace(pending, resolution={'victim': {'type_line': kind}})
        assert graph.bind_pending(maker, proposal)[0] is expected


def test_creator_is_one_player_even_when_two_opponents_qualify():
    graph = deck((removal(), exchange()), (card('Body', 'Creature'), packet()))
    (maker,) = graph.select(Selector(0, 'token-created'))
    (selection,) = graph.select(Selector(0, 'became-target'))
    target = Member(
        'victim',
        'object',
        1,
        zone='battlefield',
        controller='B',
        owner='C',
        token=False,
        resolution={'type_line': 'Creature'},
    )
    pending = creation(maker, 'body', target, 'Creature — Spirit')
    legal = replace(pending, facts={**pending.facts, 'object_controller': 'B', 'object_owner': 'B'})
    assert graph.bind_pending(maker, legal)[0] is True
    crossed = replace(legal, facts={**legal.facts, 'object_owner': 'C'})
    assert graph.bind_pending(maker, crossed)[0] is False
    owner_only = replace(pending, facts={**pending.facts, 'object_owner': 'C'})
    assert graph.bind_pending(maker, owner_only)[0] is False
    without = replace(graph, abilities=tuple(a for a in graph.abilities if a is not selection))
    assert without.bind_pending(maker, legal)[0] is None
    assert graph.bind_pending(maker, legal)[0] is True


@pytest.mark.parametrize('route', ROUTES)
def test_linked_token_uses_the_controller_immediately_before_the_move(route):
    level = leveler(CREATOR)
    graph = deck(
        (LEVELER, archived_packet(*level.pop('abilities'), **level)),
        (card('Rock', 'Artifact'), packet()),
        watcher(ARTIFACT, actor='you', token=True),
    )
    (maker,) = graph.select(Selector(0, 'token-created', trigger=route))
    (heard,) = graph.select(Selector(2, trigger=ARTIFACT))
    incoming = Observation(route, {'object': '0', 'actor': 'you', 'declared': True}, {'0': LEVELER})
    target = Member(
        'rock', 'object', 1, zone='battlefield', controller='B', owner='C', resolution={'type_line': 'Artifact'}
    )
    proposal = creation(maker, 'target_1', target, 'Artifact — Powerstone', incoming)

    def check(controller, actor, seat, expected):
        facts = proposal.facts | {'actor': actor, 'object_controller': seat}
        pending = replace(proposal, facts=facts, resolution={'rock': {'controller': controller}})
        outcome = graph.replace_pending(maker, pending, ())
        assert outcome.permitted is expected
        assert (outcome.observed is not None) is (expected is True)
        if expected is True:
            assert graph.matches_outcome(heard, outcome) is (actor == 'you')

    check('B', 'opponent', 'B', True)
    check('A', 'opponent', 'B', False)
    check('A', 'you', 'A', True)
    check('C', 'opponent', 'B', False)
    check('C', 'opponent', 'C', True)
    check(None, 'opponent', 'B', None)
