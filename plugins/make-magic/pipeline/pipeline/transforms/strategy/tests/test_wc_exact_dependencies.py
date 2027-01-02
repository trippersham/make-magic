"""A repeated supplier has one identity. Its use in two roles remains observable."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.benchmark_continuity import compare_graphs
from pipeline.transforms.strategy.card_rules import RequiredEvent
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, SPELL, card, packet
from pipeline.transforms.strategy.tests.test_delayed_draws import scheduled
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_optional_outcomes import DRAW_OFFER, GAIN, SHARED, joint
from pipeline.transforms.strategy.tests.test_wc_found_exile import draft


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def test_one_search_supplies_the_object_and_its_success_without_a_second_operation():
    builds = []
    for explicit in (False, True, False):
        parent, declaration = draft(explicit=explicit)
        graph = deck((parent, Extraction.model_validate(declaration)))
        assert not graph.gaps
        (found,) = graph.select(Selector(0, 'search-library'))
        (exile,) = graph.select(Selector(0, 'card-exiled'))
        assert graph.requires(exile) == (found,)
        assert graph.dependency_roles(exile) == {'subject': (found,), 'after': (found,)}
        assert graph.dependencies(exile) == (found,)
        assert exile.printed_result and bool(exile.printed_result.after) is explicit
        # A missing supplier leaves both roles unresolved. It cannot license the route.
        broken = replace(graph, abilities=tuple(e for e in graph.abilities if e is not found))
        assert broken.dependencies(exile) == (None, None)
        assert broken.requires(exile) == (None,)
        assert broken.dependency_roles(exile) == {'subject': (None,), 'after': (None,)}
        assert graph.dependencies(exile) == (found,)
        builds.append(graph.traverse())
    for alternative in builds[1:]:
        report = compare_graphs(builds[0], alternative)
        assert not report.abilities.lost and not report.abilities.gained and not report.changed_evidence


def test_prior_occurrence_is_not_the_success_of_a_specific_result():
    clause = 'if a creature entered this turn'
    prior = {
        'window': 'this-turn',
        'clause': clause,
        'endpoint': {
            'event': 'creature-enters-battlefield',
            'subject': 'any',
            'actor': 'you',
            'origin': None,
            'token': None,
            'fragment': '',
        },
    }
    draw = dict(DRAW, conditions=[clause], requires=[prior])
    reward = card('Reward', 'Sorcery', 'Draw a card if a creature entered this turn.')
    graph = deck((reward, packet(dict(SPELL, effects=[draw]))), (card('Body', 'Creature'), packet()))
    assert not graph.gaps
    (outcome,) = graph.select(Selector(0, 'draw-a-card'))
    (required,) = graph.requires(outcome)
    assert isinstance(required, RequiredEvent)
    assert required.window == 'this-turn' and required.endpoint.event == 'creature-enters-battlefield'
    assert not graph.dependency_roles(outcome)
    (support,) = graph.traverse().requirements
    assert {w.position for w in support.witnesses} == {1}
    with pytest.raises(ValueError, match='belong'):
        graph.requires(replace(outcome))


def test_shared_election_payment_and_creation_preserve_distinct_roles():
    elective = joint(DRAW_OFFER, SHARED)
    choice, gain = elective.select(Selector(0, optional=True))
    assert elective.dependency_roles(gain) == {'choice': (choice,)}
    assert not elective.requires(gain)
    paid = joint(
        DRAW_OFFER,
        dict(GAIN, optional=True, conditions=['You may gain 1 life'], result_id='life'),
        dict(DRAW, optional=False, payment='life', conditions=['If you do']),
        text='You may draw a card. You may gain 1 life. If you do, draw a card.',
    )
    assert not paid.gaps
    (supplier,) = paid.select(Selector(0, 'lifegain'))
    (draw,) = paid.select(Selector(0, 'draw-a-card', optional=False))
    assert paid.dependency_roles(draw) == {'payment': (supplier,)}
    assert not paid.requires(draw)
    delayed = scheduled()
    (creator,) = delayed.select(Selector(0, 'spell-countered'))
    assert not delayed.gaps
    children = delayed.select(Selector(0, 'draw-a-card'))
    assert len(children) == 2
    for child in children:
        assert delayed.dependency_roles(child) == {'created-by': (creator,)}
        assert not delayed.requires(child)
