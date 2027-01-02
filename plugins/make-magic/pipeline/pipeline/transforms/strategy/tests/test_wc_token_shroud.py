"""Shroud belongs to the selected token and its copies, independent of their makers."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import AbilityKey
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACT,
    CREATURE,
    HASTE,
    MAKE,
    SPELL,
    SPIRIT,
    card,
    packet,
    ref,
    watcher,
)
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.token_derivation import Candidate, selection_result
from pipeline.transforms.strategy.token_rules import Cost


def supplier(name, protected):
    text = '{T}: Create two 1/1 Spirit creature tokens' + (' with shroud.' if protected else '.')
    spirit = dict(SPIRIT, keywords=['Shroud'] if protected else [])
    make = dict(ACT, cost=Cost(tap=True).model_dump(), effects=[MAKE])
    return card(name, 'Creature', text), packet(make, tokens=[{'definition': 'spirit', 'token': spirit}])


def target_graph(protected=None):
    populate = dict(MAKE, rule='populate', definition=None, result_id=None, quantity=None)
    grant = dict(SPELL, targets=[CREATURE], effects=[dict(HASTE, subject=ref('body'))])
    return deck(
        supplier('First', protected == 0),
        supplier('Second', protected == 1),
        (card('Multiply', 'Sorcery', 'Populate.'), packet(dict(SPELL, effects=[populate]))),
        (card('Rush', 'Instant', 'Target creature gains haste until end of turn.'), packet(grant)),
        watcher('became-target', actor='either'),
    )


@pytest.mark.parametrize('builder', ['reader', 'direct'])
@pytest.mark.parametrize('protected', [None, 0, 1])
def test_shroud_only_blocks_targeting_the_protected_spirits_and_their_copies(monkeypatch, builder, protected):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', builder)
    graph = target_graph(protected)
    assert not graph.gaps and not graph.incomplete
    expected: set[tuple[str, int | AbilityKey]] = {('printed', 0), ('printed', 1)}
    for position in (0, 1):
        (original,) = [t for t in graph.tokens if t.maker[0] == position]
        (copy,) = [t for t in graph.tokens if t.original == original.maker]
        assert original.keywords == copy.keywords == (('shroud',) if position == protected else ())
        (choice,) = [a for a in graph.select(Selector(2, 'token-created')) if a.template == original.maker]
        assert not choice.targets
        assert selection_result(choice, None) is None
        candidate = Candidate(original.subject(), 'you', True, original.maker)
        assert selection_result(choice, [candidate]) is True
        if position != protected:
            expected.update({('token', original.maker), ('token', copy.maker)})

    assert {
        path.participant
        for path in graph.traverse().paths
        if path.event == 'became-target' and path.source.position == 3 and path.target.position == 4
    } == expected


@pytest.mark.parametrize('builder', ['reader', 'direct'])
def test_missing_maker_removes_just_its_tokens_from_the_target_pool(monkeypatch, builder):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', builder)
    graph = target_graph()
    original, other = (t.maker for t in graph.tokens if t.original is None)
    first, second = (t.maker for t in graph.tokens if t.original is not None)

    def tokens(view):
        return {
            path.participant[1]
            for path in view.traverse().paths
            if path.event == 'became-target'
            and path.source.position == 3
            and path.target.position == 4
            and path.participant
            and path.participant[0] == 'token'
        }

    assert tokens(graph) == {original, first, other, second}
    assert tokens(replace(graph, _withheld=graph._withheld | {original})) == {other, second}
    assert tokens(graph) == {original, first, other, second}
