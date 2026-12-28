"""The owner of an intrinsic graveyard trigger can shuffle even if the return fails."""

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import RESULT, TRIGGER, card, packet, ref, trigger
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck


def build(*, subject='self', actor='either', origin=None, via='owner', role=None, supplier='self', extra=()):
    text = "When Vigor is put into a graveyard from anywhere, shuffle it into its owner's library."
    move = dict(RESULT, event='recursion-from-graveyard', destination='library', tapped=None, subject=ref('self'))
    shuffle = dict(RESULT, event='library-shuffled', subject=ref(supplier, role, via))
    entry = trigger('card-enters-graveyard', subject=subject, actor=actor, origin=origin)
    doc = packet(dict(TRIGGER, moves_library=True, triggers=[entry], effects=[move, shuffle, *extra]))
    return deck((card('Vigor', 'Creature', text), doc))


@pytest.mark.parametrize('actor,supplier', [('either', 'self'), ('you', 'self'), ('either', 'trigger')])
def test_self_arrival_supplies_its_owner_without_a_target_or_successful_move(monkeypatch, actor, supplier):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    graph = build(actor=actor, supplier=supplier)
    assert not graph.gaps
    (move,) = graph.select(Selector(0, 'recursion-from-graveyard'))
    (shuffle,) = graph.select(Selector(0, 'library-shuffled'))
    arrival_port = shuffle.trigger
    assert arrival_port and arrival_port == move.trigger
    assert shuffle.output and shuffle.output.actor == 'you' and shuffle.output.subject == 'player'
    assert not graph.dependency_roles(shuffle) and move.source_id == shuffle.source_id
    assert shuffle.printed_result and shuffle.printed_result.model_dump(by_alias=True)['subject'] == ref(
        supplier, via='owner'
    )

    def matches(**facts):
        arrival = {'object': '0', 'actor': 'you', 'object_controller': 'opponent'}
        return Observation('card-enters-graveyard', arrival | facts, {}).check(arrival_port, holder='0')

    assert matches() is True
    assert matches(object='1') is False
    assert matches(object_owner='opponent') is False
    assert matches(actor='opponent') is False
    assert matches(actor=None) is None


@pytest.mark.parametrize(
    'change',
    [
        {'subject': 'other'},
        {'origin': 'hand'},
        {'via': 'controller'},
        {'role': 'recipient'},
        {'actor': 'opponent'},
    ],
)
def test_unproven_owner_keeps_gap_and_independent_move(monkeypatch, change):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    graph = build(**change)
    assert graph.gaps and not graph.select(Selector(0, 'library-shuffled'))
    assert graph.select(Selector(0, 'recursion-from-graveyard'))


def test_shuffle_cannot_grant_an_unresolved_owner_to_a_sibling(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    draw = dict(RESULT, event='draw-a-card', subject=ref('trigger', via='owner'), quantity=1)
    graph = build(extra=(draw,))
    assert graph.gaps and not graph.select(Selector(0, 'draw-a-card'))
    assert graph.select(Selector(0, 'recursion-from-graveyard'))
    assert graph.select(Selector(0, 'library-shuffled'))
