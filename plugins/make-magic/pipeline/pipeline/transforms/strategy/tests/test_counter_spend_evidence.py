"""Use only supplied balances for exact counter debits. No state update is required."""

import pytest

from pipeline.transforms.strategy import named_counters
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.tests.test_ability_compiler import card, packet
from pipeline.transforms.strategy.tests.test_cost_events import BASE, PUT
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_payment_contract import activate

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical payment evidence')


def test_charge_debit_on_the_activated_holder():
    text = 'Remove two charge counters from this artifact: Draw a card.'
    fee = dict(BASE, events=[dict(PUT, event='counter-removed', counter_kind='charge', quantity=2)])
    graph = deck((card('Archive', 'Artifact', text), packet(activate(fee))))
    assert not graph.gaps
    (charge,) = graph.payment_components

    def check(**evidence):
        facts = {
            'object': '0',
            'actor': 'you',
            'counter_kind': 'charge',
            'amount': 2,
            'origin': 'battlefield',
        } | evidence
        price = Observation('counter-removed', facts, {'0': graph.cards[0]}, producer_key=charge.key)
        return graph.replace_pending(charge, price, ()).permitted

    assert check(counter_count=2) is True
    assert check(counter_count=1) is False
    assert check(counter_count=None) is None
    assert check(counter_count=True) is None
    assert check(counter_count=5, counter_kind='eon') is False
    assert check(counter_count=5, amount=1) is False
    assert check(counter_count=5) is True


@pytest.mark.parametrize('player', ['you', 'opponent'])
def test_exact_debit_requires_a_sufficient_supplied_balance(player):
    def debit(count, amount=1):
        facts = {'object': player, 'actor': player, 'amount': amount, 'counter_kind': 'energy', 'counter_count': count}
        return named_counters.can_spend(Observation('counter-removed', facts, {}))

    assert debit(1) is True
    assert debit(0) is False
    assert debit(None) is None
    assert debit(True) is None
    assert debit(1, 2) is False
    assert debit(1, 0) is False
    assert debit(1) is True
