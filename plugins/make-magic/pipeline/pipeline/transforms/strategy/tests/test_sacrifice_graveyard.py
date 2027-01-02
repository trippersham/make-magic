"""A sacrificed card can trigger in its owner's graveyard under a different player."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import ACT, DRAW, TRIGGER, card, packet, trigger
from pipeline.transforms.strategy.tests.test_cost_events import BASE
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, effect
from pipeline.transforms.strategy.tests.test_wc_payment_contract import SAC, activate, sacrifice

ARRIVAL = 'card-enters-graveyard'


def _listener(event, **fields):
    action = (
        dict(ACTION, kind='triggered', participants=[], created_by=None, missing_trigger=None) if CANONICAL else TRIGGER
    )
    return packet(dict(action, triggers=[trigger(event, **fields)], effects=[effect(DRAW)]))


@pytest.fixture
def graph(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    price = dict(BASE, events=[sacrifice()])
    payment = activate(price) if CANONICAL else dict(ACT, cost=price, effects=[DRAW])
    sacrifice_card = card('Engine', 'Artifact', 'Sacrifice a creature: Draw a card.'), packet(payment)
    source = card('Watcher', 'Creature', 'When this card is put into a graveyard from anywhere, draw a card.')
    listener = source, _listener(ARRIVAL, subject='self')
    death = card('Death', 'Enchantment', 'Whenever a creature you control dies, draw a card.')
    paid = card('Payment', 'Enchantment', 'Whenever you sacrifice a creature, draw a card.')
    g = deck(
        sacrifice_card,
        listener,
        listener,
        (death, _listener('permanent-dies', fragment='t:creature')),
        (paid, _listener(SAC, fragment='t:creature')),
    )
    assert not g.gaps
    return g


def _receipt(graph, **changes):
    (fee,) = graph.select(Selector(0, SAC))
    facts = {
        'object': '1',
        'origin': 'battlefield',
        'token': False,
        'actor': 'you',
        'object_controller': 'you',
        'object_owner': 'opponent',
    }
    return graph.replace_pending(fee, Observation(SAC, facts | changes, {'1': graph.cards[1]}), ())


def _matches(graph, receipt, index):
    (listener,) = graph.select(Selector(index, 'draw-a-card'))
    return graph.matches_outcome(listener, receipt)


@pytest.mark.parametrize(
    ('changes', 'expected'),
    [
        ({}, True),
        ({'destination': 'graveyard', 'destination_player': 'opponent'}, True),
        ({'object_owner': 'you'}, True),
        ({'destination': 'exile'}, False),
        ({'token': True}, False),
        ({'destination_player': 'you'}, False),
        ({'object_owner': None}, None),
        ({'destination': None}, None),
    ],
)
def test_sacrifice_projects_only_the_card_in_its_owners_graveyard(graph, changes, expected):
    receipt = _receipt(graph, **changes)
    assert receipt.observed and receipt.observed.event == SAC
    assert _matches(graph, receipt, 1) is expected
    assert _matches(graph, receipt, 2) is False
    assert _matches(graph, receipt, 4) is True
    assert _matches(graph, receipt, 3) is (changes.get('destination') != 'exile')
    assert receipt.observed.facts['actor'] == 'you'
    assert receipt.observed.facts['object_owner'] == changes.get('object_owner', 'opponent')
    assert _matches(graph, receipt, 1) is expected


def test_receipt_authentication_and_direct_arrival_stay_independent(graph):
    receipt = _receipt(graph)
    seen = receipt.observed
    assert seen
    for invalid in (
        replace(seen, cause=None),
        replace(seen, producer_key=None),
        replace(seen, completed=False),
        replace(seen, facts=seen.facts | {'object': '2'}),
        replace(seen, facts=seen.facts | {'actor': 'opponent'}),
        replace(seen, facts=seen.facts | {'origin': 'hand'}),
        replace(seen, facts=seen.facts | {'object_owner': 'you'}),
    ):
        assert _matches(graph, replace(receipt, observed=invalid), 1) is False
    (listener,) = graph.select(Selector(1, 'draw-a-card'))
    assert listener.trigger
    arrival = Observation(ARRIVAL, seen.facts, seen.objects)
    assert arrival.check(listener.trigger, holder='1') is False
    assert replace(seen, event=ARRIVAL).check(listener.trigger, holder='1') is False
