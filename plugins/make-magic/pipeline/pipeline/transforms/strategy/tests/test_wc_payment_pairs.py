"""A price or response is tied to one action, even with multiple offers and payers."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import provision_prices as prices
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.participant_assignments import Member, stack_target
from pipeline.transforms.strategy.tests.test_ability_compiler import packet
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_granted_price import HENZIE, MYREL, henzie

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical action terms')


def test_one_starting_price_per_cast():
    """An alternative on another cast cannot disqualify this election."""
    item = HENZIE, packet(*henzie())
    graph = deck(item, item)
    a, b = (p for p in graph.provisions if isinstance(p.rule, prices.GrantedKeywordPrice))
    use = prices.PriceAction(a.edge.source_id, 'cast', 'p', 'p', 'granted-blitz', card=MYREL, dependencies=True)
    second = replace(use, source=b.edge.source_id)
    assert prices.quote(a, use).possible is prices.quote(b, second).possible is True
    assert prices.quote(a, use, other_elections=(second,)).possible is False
    assert prices.quote(a, use, other_elections=(replace(second, identity=None),)).possible is None
    assert prices.quote(a, use, other_elections=(replace(second, identity='later'),)).possible is True
    assert prices.quote(a, use).possible is True


def test_response_requires_matching_payment_when_supplied():
    """The target's explicit cast evidence is local to that occurrence."""
    spell = Member('H', 'spell', controller='p', zone='stack')
    for fields, expected in (
        ({'paid': True, 'cast_id': 'H'}, True),
        ({'paid': False, 'cast_id': 'H'}, False),
        ({'paid': True, 'cast_id': 'S'}, False),
        ({'paid': None, 'cast_id': 'H'}, None),
        ({'paid': False, 'copy': True}, True),
        ({}, True),
    ):
        assert stack_target('R', replace(spell, facts=fields)) is expected
