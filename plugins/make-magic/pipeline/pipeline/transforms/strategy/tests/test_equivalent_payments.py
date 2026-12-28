"""Independent transfers of typed price evidence through the direct graph."""

import pytest

from pipeline.transforms.strategy import provision_values as values
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACT,
    DRAW,
    RESULT,
    card,
    packet,
)
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.token_rules import Cost


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def variable(*, fragment='t:artifact', mana='{R}', clause='Sacrifice X artifacts', copies=1, conditions=(), **fields):
    cost = Cost(mana=mana, sacrifice=fragment)
    rule = {'kind': 'activation-sacrifice-count', 'clause': clause, 'amount': {'from': 'announcement', 'property': 'X'}}
    annotation = dict(RESULT, provision=rule) | fields
    action = dict(ACT, conditions=list(conditions), cost=cost.model_dump(), effects=[DRAW, *([annotation] * copies)])
    return deck((card('Device', 'Artifact', '{R}, Sacrifice X artifacts: Draw a card.'), packet(action)))


def test_exact_price_annotation_supplies_the_variable_count_citation():
    graph = variable()
    assert not graph.gaps
    (price,) = graph.provisions
    (paid,) = graph.select(Selector(0, 'permanent-sacrificed'))
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    assert paid.payment_id == draw.payment_id == price.edge.payment_id is not None
    assert paid.cost and paid.cost.mana == '{R}' and paid.cost.sacrifice == 't:artifact'
    assert paid.output and any(g.condition == 'event.x >= 1' for g in paid.output.guards)
    for x, n, expected in [(None, 1, None), (0, 0, True), (2, 1, False)]:
        assert values.evaluate(price, values.ValueContext(paid.source_id, x, n, True)).possible is expected
    for bad in (
        variable(copies=0),
        variable(copies=2),
        variable(fragment='t:land'),
        variable(mana='{U}'),
        variable(clause='Sacrifice X'),
        variable(payment='elsewhere'),
        variable(line=2),
        variable(clause='Sacrifice X', conditions=['Sacrifice X artifacts']),
        variable(clause='Sacrifice X artifacts.'),
    ):
        assert bad.gaps and not bad.select(Selector(0, 'draw-a-card'))
