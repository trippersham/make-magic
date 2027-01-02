"""An observed departure cannot contradict the owner of its selected object."""

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member, ParticipantEvidence
from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ, card, packet, ref
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_participant_contract import effect, spell


@pytest.mark.skipif(not CANONICAL, reason='Canonical direct author')
@pytest.mark.parametrize('event', ['permanent-destroyed', 'permanent-dies'])
def test_shatter_borrowed_artifact(event: str) -> None:
    slot = named(targeting=True, eligible=dict(OBJ, fragment='t:artifact', zone='battlefield', controller='either'))
    destroy = effect(event='permanent-destroyed', subject=ref('chosen'))
    graph = deck(
        (card('Shatter', 'Instant', 'Destroy target artifact.'), packet(spell([slot], destroy))),
        (card('Spellskite', 'Artifact Creature — Phyrexian Horror'), packet()),
    )
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, event))
    victim = Member('item', 'object', 1, controller='b', owner='a', zone='battlefield', token=False)
    selection = ParticipantEvidence(edge, {'chosen': (victim,)}, {}, 'a')

    def result(identity: str, owner: str | None) -> bool | None:
        facts = {
            'object': identity,
            'actor': 'opponent',
            'object_controller': 'b',
            'origin': 'battlefield',
            'destination': 'graveyard',
            'token': False,
        }
        if owner:
            facts['object_owner'] = owner
        move = Observation(event, facts, {identity: graph.cards[1]}, participants=selection)
        return graph.replace_pending(edge, move, ()).permitted

    assert result('item', 'a') is True
    assert result('item', 'b') is False
    assert result('item', 'you') is True
    assert result('item', 'opponent') is False
    assert result('item', None) is True
    assert result('other', 'a') is False


@pytest.mark.skipif(not CANONICAL, reason='Canonical direct author')
def test_check_current_target_without_reselecting_it():
    slot = named(targeting=True, eligible=dict(OBJ, fragment='t:artifact', zone='battlefield', controller='either'))
    destroy = effect(event='permanent-destroyed', subject=ref('chosen'))
    graph = deck(
        (card('Shatter', 'Instant', 'Destroy target artifact.'), packet(spell([slot], destroy))),
        (card('Spellskite', 'Artifact Creature — Phyrexian Horror'), packet()),
    )
    (edge,) = graph.select(Selector(0, 'permanent-destroyed'))
    victim = Member('item', 'object', 1, controller='b', owner='a', zone='battlefield', token=False)
    proof = ParticipantEvidence(edge, {'chosen': (victim,)}, {}, 'a')

    def check(face, **facts):
        move = Observation(
            'permanent-destroyed',
            {'object': 'item', 'actor': 'opponent', 'origin': 'battlefield', **facts},
            {'item': graph.cards[1]},
            resolution={'item': face},
            participants=proof,
        )
        return graph.replace_pending(edge, move, ()).permitted

    assert check({'type_line': 'Artifact'}) is True
    assert check({'type_line': 'Creature'}) is False
    assert check({}) is None
    assert check(graph.cards[1], owner='b', object_owner='a') is False
    assert check(graph.cards[1]) is True


@pytest.mark.skipif(not CANONICAL, reason='Canonical direct author')
@pytest.mark.parametrize('supply', [{}, {'object_controller': None}, {'object_controller': 'you'}])
def test_self_entry_controller_selects_the_target_even_if_the_source_changes_control(supply):
    from pipeline.transforms.strategy.tests.test_ability_compiler import trigger
    from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION

    entry = 'creature-enters-battlefield'
    slot = named(targeting=True, eligible=dict(OBJ, fragment='t:artifact', zone='battlefield', controller='either'))
    action = dict(
        ACTION,
        kind='triggered',
        participants=[slot],
        created_by=None,
        missing_trigger=None,
        triggers=[trigger(entry, subject='self')],
        effects=[effect(event='permanent-destroyed', subject=ref('chosen'))],
    )
    graph = deck(
        (
            card('Manic Vandal', 'Creature — Human Warrior', 'When this creature enters, destroy target artifact.'),
            packet(action),
        ),
        (card('Spellskite', 'Artifact Creature — Phyrexian Horror'), packet()),
    )
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, 'permanent-destroyed'))
    creature = Member('item', 'object', 1, controller='opponent', zone='battlefield', token=False)
    cards = {'0': graph.cards[0], 'item': graph.cards[1]}
    entered = Observation(entry, {'object': '0', 'actor': 'you', 'source': '0', **supply}, cards)
    # Owner evidence is deliberately absent. Ownership cannot decide who chose the target.
    for chooser, verdict in [('you', True), ('opponent', False), ('you', True)]:
        group = ParticipantEvidence(edge, {'chosen': (creature,)}, {}, chooser)
        facts = {
            'object': 'item',
            'actor': 'opponent',
            'object_controller': 'opponent',
            'origin': 'battlefield',
            'source_controller': 'opponent',
            'token': False,
        }
        pending = Observation('permanent-destroyed', facts, cards, participants=group, trigger=entered)
        assert graph.replace_pending(edge, pending, ()).permitted is verdict
