"""A pending token must agree with the creator and entry state of this result."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.fuse_rules import split_spell
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.tests.test_ability_compiler import MAKE, SPELL, SPIRIT, card, packet, watcher
from pipeline.transforms.strategy.tests.test_ability_contract import accepted
from pipeline.transforms.strategy.tests.test_attacking_players import guard
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_linked_token_controller import (
    ARTIFACT,
    CREATOR,
    LEVELER,
    ROUTES,
    leveler,
    listener,
)
from pipeline.transforms.strategy.tests.test_wc_aftermath import build, play
from pipeline.transforms.strategy.tests.test_wc_linked_token_target import creation
from pipeline.transforms.strategy.tests.test_wc_split_eligibility import pending


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def check(graph, maker, heard, proposal, expected):
    outcome = graph.replace_pending(maker, proposal, ())
    assert graph.bind_pending(maker, proposal)[0] is expected
    assert outcome.permitted is expected
    assert (outcome.observed is not None) is (expected is True)
    assert graph.matches_outcome(heard, outcome) is expected
    return outcome


def test_the_caster_controls_the_created_token():
    graph = build('Echo', watcher('token-created', fragment='t:spirit'))
    (_, target), (maker, token) = play(split_spell(graph, 0)).results
    assert token.controller == 'Ada' and target.owner == 'Ben'
    (heard,) = graph.select(Selector(4, trigger='token-created'))
    proposal = pending(graph, maker)

    def controlled_by(seat):
        return replace(proposal, facts=proposal.facts | {'object_controller': seat})

    legal = controlled_by('Ada')
    check(graph, maker, heard, legal, True)
    check(graph, maker, heard, controlled_by('Ben'), False)
    check(graph, maker, heard, controlled_by('opponent'), False)
    check(graph, maker, heard, controlled_by('you'), True)
    check(graph, maker, heard, replace(legal, participants=None), None)
    check(graph, maker, heard, replace(legal, cast_payment=None), None)
    check(graph, maker, heard, legal, True)


@pytest.fixture(params=ROUTES)
def linked(request):
    graph = deck(
        (LEVELER, accepted(leveler(CREATOR))),
        (card('Rock', 'Artifact'), packet()),
        listener(ARTIFACT, 'opponent'),
        listener(ARTIFACT, 'you'),
        watcher(ARTIFACT, actor='opponent', token=True, guards=[guard('objects', '!event.tapped')]),
        (
            card('Tapped watcher', 'Enchantment', 'Whenever this happens, draw a card.'),
            watcher(ARTIFACT, actor='opponent', token=True, guards=[guard('objects', 'event.tapped')])[1],
        ),
    )
    route = request.param
    (maker,) = graph.select(Selector(0, 'token-created', trigger=route))
    (heard,) = graph.select(Selector(2, trigger=ARTIFACT))
    incoming = Observation(route, {'object': '0', 'actor': 'you', 'declared': True}, {'0': LEVELER})
    target = Member(
        'rock', 'object', 1, zone='battlefield', controller='B', owner='C', resolution={'type_line': 'Artifact'}
    )
    proposal = creation(maker, 'target_1', target, 'Artifact — Powerstone', incoming)
    return graph, maker, heard, proposal, target


def test_creator_is_the_selected_controller_even_with_two_opponents(linked):
    graph, maker, heard, proposal, target = linked
    (own,) = graph.select(Selector(3, trigger=ARTIFACT))
    for controller, expected in [('B', True), ('C', False), ('you', False), ('opponent', True), ('B', True)]:
        item = replace(proposal, facts=proposal.facts | {'object_controller': controller})
        outcome = check(graph, maker, heard, item, expected)
        assert graph.matches_outcome(own, outcome) is False
    unknown = replace(target, controller=None)
    missing = creation(maker, 'target_1', unknown, 'Artifact — Powerstone', proposal.trigger)
    check(graph, maker, heard, replace(missing, facts=missing.facts | {'object_controller': 'B'}), None)
    check(graph, maker, heard, proposal, True)


def test_guarded_listener_uses_the_verified_side_without_replacing_the_seat(linked):
    graph, maker, _, proposal, _ = linked
    (tapped,) = graph.select(Selector(5, trigger=ARTIFACT))
    for seat, allowed in [('B', True), ('opponent', True), ('A', False), ('C', False), ('B', True)]:
        item = replace(proposal, facts=proposal.facts | {'object_controller': seat})
        outcome = check(graph, maker, tapped, item, allowed)
        if allowed:
            assert outcome.observed.facts['object_controller'] == seat
            for changed in ({'object_controller': 'C'}, {'tapped': False}, {'actor': 'you'}):
                seen = replace(outcome.observed, facts=outcome.observed.facts | changed)
                assert graph.matches_outcome(tapped, replace(outcome, observed=seen)) is False


def test_a_contradictory_entry_cannot_reach_an_untapped_listener(linked):
    graph, maker, heard, proposal, _ = linked
    (untapped,) = graph.select(Selector(4, trigger=ARTIFACT))
    for tapped, expected in ((True, True), (False, False), (True, True)):
        item = replace(proposal, facts=proposal.facts | {'tapped': tapped})
        outcome = check(graph, maker, heard, item, expected)
        assert outcome.proposed.facts['tapped'] is tapped
        assert graph.matches_outcome(untapped, outcome) is False
    outcome = check(graph, maker, heard, proposal, True)
    assert 'tapped' not in proposal.facts
    assert outcome.observed.facts['tapped'] is True
    assert graph.matches_outcome(untapped, outcome) is False


def test_an_unspecified_entry_state_does_not_decide_a_guard():
    source = card('Maker', 'Sorcery', 'Create two 1/1 Spirit creature tokens.')
    doc = packet(dict(SPELL, effects=[MAKE]), tokens=[{'definition': 'spirit', 'token': SPIRIT}])
    entry = 'creature-enters-battlefield'
    graph = deck((source, doc), watcher(entry, guards=[guard('objects', '!event.tapped')]))
    (maker,) = graph.select(Selector(0, 'token-created'))
    (heard,) = graph.select(Selector(1, trigger=entry))
    proposal = Observation(
        'token-created', {'object': 'new', 'token': True, 'actor': 'you'}, {'new': {'type_line': 'Creature — Spirit'}}
    )
    for change, expected in [({}, None), ({'tapped': False}, True), ({'tapped': True}, False), ({}, None)]:
        item = replace(proposal, facts=proposal.facts | change)
        outcome = graph.replace_pending(maker, item, ())
        assert outcome.observed and graph.matches_outcome(heard, outcome) is expected
    # A side can contradict another side even without evidence identifying the acting player.
    wrong = replace(proposal, facts=proposal.facts | {'object_controller': 'opponent'})
    check(graph, maker, heard, wrong, False)
    unknown = replace(proposal, facts=proposal.facts | {'object_controller': 'Ada'})
    check(graph, maker, heard, unknown, None)
