"""Unearth has separate activation, entry and haste evidence on the same source."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.keyword_rules import KeywordUse
from pipeline.transforms.strategy.participant_assignments import ParticipantEvidence
from pipeline.transforms.strategy.tests.test_ability_compiler import BASE, packet
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_linked_token_controller import CREATOR, LEVELER, leveler
from pipeline.transforms.strategy.tests.test_wc_default_roles import declaration


@pytest.fixture
def graph(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    triggers = declaration(*leveler(CREATOR)['abilities'])
    keywords = [
        dict(BASE, keyword=KeywordUse(name='trample', clause='Trample').model_dump(exclude_none=CANONICAL)),
        dict(BASE, line=3, keyword=KeywordUse(name='unearth', clause='Unearth {8}').model_dump(exclude_none=CANONICAL)),
    ]
    board = deck((LEVELER, packet(*triggers.abilities, keywords=keywords)))
    assert not board.gaps
    return board


def propose(graph, event, *, seat=None, **changes):
    (edge,) = graph.select(Selector(0, event, line=3))
    facts = {'actor': 'you', 'object': edge.object_id, 'origin': 'graveyard', **changes}
    bound = ParticipantEvidence(edge, {}, {}, seat) if seat else None
    return graph.replace_pending(edge, Observation(event, facts, {}, participants=bound), ())


@pytest.mark.parametrize('field', ['object_owner', 'owner'])
def test_unearth_checks_supplied_ownership_without_requiring_a_seat_for_a_side(graph, field):
    for owner, expected in [('you', True), ('opponent', False), (None, None), ('Ada', None)]:
        assert propose(graph, 'ability-activated', **{field: owner}).permitted is expected
    assert propose(graph, 'ability-activated', object_owner='you', owner='opponent').permitted is False
    assert propose(graph, 'ability-activated').permitted is True
    assert propose(graph, 'ability-activated', object='other').permitted is False


def test_only_the_return_has_an_entry_controller(graph):
    (move,) = graph.select(Selector(0, 'recursion-from-graveyard'))
    for actor in ('Ada', 'Bo', None):
        assert move.controller_on_entry(actor) == actor
    assert move.controller_on_entry('either') is None
    for event in ('ability-activated', 'ability-granted', 'card-exiled'):
        (sibling,) = graph.select(Selector(0, event, line=3))
        assert sibling.controller_on_entry('Ada') is None


def test_unearth_controller_is_checked_on_entry(graph):
    for side, expected in [('you', True), ('opponent', False), ('Ada', None)]:
        assert propose(graph, 'recursion-from-graveyard', object_controller=side).permitted is expected


def test_unearth_is_untapped_before_modifiers(graph):
    event = 'recursion-from-graveyard'
    assert propose(graph, event, tapped=False).permitted is True
    assert propose(graph, event, tapped=True).permitted is False
    receipt = propose(graph, event).observed
    assert receipt is not None and receipt.facts['tapped'] is False
    assert propose(graph, event, origin='hand').permitted is False


@pytest.mark.parametrize(
    'event,field', [('ability-activated', 'object_owner'), ('recursion-from-graveyard', 'object_controller')]
)
def test_named_player_requires_the_same_bound_actor(graph, event, field):
    for seat, expected in [('Ada', True), ('Bo', False), (None, None)]:
        assert propose(graph, event, seat=seat, **{field: 'Ada'}).permitted is expected


def test_intrinsic_activation_accepts_the_actor_without_inventing_targets(graph):
    (edge,) = graph.select(Selector(0, 'ability-activated', line=3))
    facts = {'actor': 'you', 'object': edge.object_id, 'origin': 'graveyard', 'object_owner': 'Ada'}
    seat = ParticipantEvidence(edge, {}, {}, 'Ada')
    for supplied, count, expected in [
        (seat, 0, True),
        (seat, 1, False),
        (replace(seat, assignments={'x': ()}), 0, False),
    ]:
        proposal = Observation('ability-activated', dict(facts, target_count=count), {}, participants=supplied)
        assert graph.replace_pending(edge, proposal, ()).permitted is expected
