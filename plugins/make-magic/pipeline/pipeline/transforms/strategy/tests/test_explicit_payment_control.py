"""A missing controller and a proposed payment by the wrong player carry different evidence."""

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_token_grant_payments import issuer, maker

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Direct activation evidence')


@pytest.mark.parametrize('granted', [False, True])
def test_payer_checks_supplied_control_of_the_tapped_token(granted):
    graph = deck(maker('powerstone'), issuer('Druid', 'G'))
    assert not graph.gaps
    (source,) = (a for a in graph.abilities if a.holder and a.production and bool(a.granted_by) is granted)
    (tap,) = (p for p in graph.payment_components if p.payment_id == source.payment_id)
    objects = {source.object_id: next(t for t in graph.tokens if t.maker == source.holder).subject()}
    action = {'object': source.object_id, 'actor': 'you', 'activation_id': 'one', 'token': True}
    result = Observation('mana-produced', dict(action, amount=1), objects)

    def paid(**evidence):
        facts = dict(action, origin='battlefield', **evidence)
        price = Observation('became-tapped', facts, objects, producer_key=tap.key)
        return graph.replace_pending(source, result, [], payments=[price]).permitted

    assert paid(tapped=False, object_controller='you') is True
    assert paid(tapped=False, object_controller='opponent') is False
    assert paid(tapped=False, object_controller=None) is None
    assert paid(tapped=True, object_controller=None) is False
    assert paid(tapped=False) is True
