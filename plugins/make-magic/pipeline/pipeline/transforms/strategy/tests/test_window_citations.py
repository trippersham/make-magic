"""An exact citation corroborates a declared window without supplying a missing role."""

import pytest

from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import ref
from pipeline.transforms.strategy.tests.test_delayed_draws import OFFER, WHEN, scheduled


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def test_timed_offer_keeps_the_original_action_and_limit():
    citation = f'{OFFER} {WHEN}.'
    graph = scheduled(effect={'conditions': [citation]})
    assert not graph.gaps
    (creator,) = graph.select(Selector(0, 'spell-countered'))
    offered, own = graph.select(Selector(0, 'draw-a-card'))
    assert offered.action_id != own.action_id
    assert offered.printed_result is not None
    assert offered.printed_result.conditions == [citation]
    assert graph.dependency_roles(offered) == {'created-by': (creator,)}
    assert graph.propose_counts((offered, True, 2)).possible is True
    assert graph.propose_counts((offered, True, 3)).possible is False
    assert graph.propose_counts((offered, True, None)).possible is None


@pytest.mark.parametrize(
    'action,effect',
    [
        ({'occurrence': 1}, {}),
        ({'created_by': ref('other', 'action')}, {}),
        ({}, {'subject': ref('chosen', via='owner')}),
        ({}, {'quantity': 2}),
        ({}, {'conditions': [f'{OFFER} at the beginning']}),
        ({}, {'conditions': [f'{OFFER} {WHEN}.', WHEN]}),
    ],
)
def test_timed_offer_cannot_repair_a_wrong_schedule(action, effect):
    graph = scheduled(action=action, effect={'conditions': [f'{OFFER} {WHEN}.']} | effect)
    assert graph.gaps and not graph.select(Selector(0, 'draw-a-card', line=1))
    assert graph.select(Selector(0, 'draw-a-card', line=2))
