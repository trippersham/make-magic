"""A token's intrinsic activation belongs to the player paying its self costs."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_token_grant_payments import maker

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical direct author')


@pytest.mark.parametrize(('kind', 'event'), [('clue', 'draw-a-card'), ('food', 'lifegain')])
def test_self_payments_bind_the_current_controller_and_keep_the_token(kind, event):
    graph = deck(maker(kind), maker(kind))
    token, sibling = graph.tokens
    result, other = (e for e in graph.abilities if e.output and e.output.event == event)
    assert result.holder == token.maker and other.holder == sibling.maker
    objects = {result.object_id: token.subject(), other.object_id: sibling.subject()}
    state = {
        'object': result.object_id,
        'origin': 'battlefield',
        'token': True,
        'tapped': False,
        'actor': 'opponent',
        'object_controller': 'opponent',
        'object_owner': 'you',
        'activation_id': 'once',
    }
    payments = [
        Observation(p.output.event, state, objects, producer_key=p.key)
        for p in graph.payment_components
        if p.payment_id == result.payment_id and p.output
    ]
    assert len(payments) == (1 if kind == 'clue' else 2)

    def use(recipient='opponent', prices=payments, identity: str | None = 'once'):
        facts = {'object': recipient, 'actor': recipient, 'activation_id': identity}
        return graph.replace_pending(result, Observation(event, facts, objects), [], payments=prices)

    def altered(**changes):
        return [replace(payments[0], facts=state | changes), *payments[1:]]

    receipt = use()
    assert receipt.permitted is True
    assert receipt.producer is result and receipt.observed and receipt.observed.completed
    assert receipt.observed.facts['source'] == result.object_id
    assert receipt.observed.facts['actor'] == receipt.observed.facts['object'] == 'opponent'
    assert receipt.observed.action == result.source_id and receipt.observed.producer_key == result.key
    assert use('you').permitted is False
    assert use(prices=altered(object=other.object_id)).permitted is False
    assert use(prices=altered(actor='you')).permitted is False
    assert use(prices=altered(object_controller='you')).permitted is False
    assert use(prices=altered(activation_id='twice')).permitted is False
    assert use(prices=altered(token=False)).permitted is False
    assert use(prices=altered(object_controller=None)).permitted is None
    assert use(prices=altered(actor=None)).permitted is None
    assert use(identity=None).permitted is None
    for price in payments:
        component = next(p for p in graph.payment_components if p.key == price.producer_key)
        paid = graph.replace_pending(component, price, [])
        assert paid.observed and paid.observed.facts['object_owner'] == 'you'
        assert paid.observed.facts['object_controller'] == 'opponent'
        assert paid.observed.facts['object'] == paid.observed.facts['source'] == result.object_id
        assert paid.observed.producer_key == component.key
    assert use(prices=[replace(p, facts=state | {'object_owner': 'opponent'}) for p in payments]).permitted is True
    original = [replace(p, facts=state | {'object_controller': 'you', 'actor': 'you'}) for p in payments]
    assert use('you', original).permitted is True
    assert use('opponent', original).permitted is False
    assert use(prices=altered(source_controller='you')).permitted is False
    assert use(prices=altered(source=other.object_id)).permitted is False
    assert use(prices=altered(origin='graveyard')).permitted is False
    assert use(prices=altered(activation_id=None)[::-1]).permitted is None
    if len(payments) > 1:
        assert use(prices=altered(tapped=True)).permitted is False
        assert use(prices=altered(object_owner='opponent')).permitted is False
        assert use(prices=payments[::-1]).permitted is True
    assert use().permitted is True
