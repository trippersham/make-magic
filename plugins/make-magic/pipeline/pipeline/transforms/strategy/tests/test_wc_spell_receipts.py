"""Check optional sacrifices and ordinary priority independently of payment coverage."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.action_values import action_values
from pipeline.transforms.strategy.casting_payments import Unit, assess
from pipeline.transforms.strategy.event_evidence import CastPaymentTotal, Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.tests.test_ability_compiler import BASE, card, packet
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_bargain import BARGAIN, offer
from pipeline.transforms.strategy.tests.test_wc_regulate_routes import cast

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical spell receipts')


def proposal(priority=True):
    return cast(
        subject='0',
        actor='ada',
        origin='hand',
        origin_player='ada',
        mana_value=4,
        permanent_spell=False,
        priority=priority,
    )


def bargain(
    elected,
    units: tuple[Unit, ...] = ('C', 'B', 'B', 'B'),
    *,
    offers=1,
    identity='first',
    token: bool | None = True,
    omit_component=False,
):
    # Only the printed keyword is needed for the price.
    face = card('Beseech the Mirror', 'Sorcery', BARGAIN, mana_cost='{1}{B}{B}{B}') | {'cmc': 4}
    keyword = dict(BASE, keyword={'name': 'bargain', 'clause': 'Bargain'})
    graph = deck((face, packet(keywords=[keyword])))
    (fee,) = graph.payment_components
    if omit_component:
        graph = replace(graph, payments=())
    native = next(e for e, port in graph.native if port.event == 'spell-cast')
    total = CastPaymentTotal('first', '0', 'ada', len(units))
    use = (
        None
        if elected is None
        else action_values(
            graph, native, identity='first', actor='ada', chosen_x=None, payment=total, pay_optional=elected
        )
    )
    spell = Observation(
        'spell-cast', {'object': '0', 'actor': 'you', 'cast_id': 'first'}, {}, cast_payment=total, announcement=use
    )
    sacrifice = offer(fee, token=token, cast_id=identity)
    return assess(graph, proposal(), (), spell, units, extras=(sacrifice,) * offers, timing=True)


@pytest.mark.parametrize('elected,offers', [(True, 1), (False, 0)])
def test_election_keeps_printed_price(elected, offers):
    assert bargain(elected, offers=offers).paid is True
    assert bargain(elected, ('B', 'B', 'B'), offers=offers).paid is False
    assert bargain(elected, (None, 'B', 'B', 'B'), offers=offers).paid is None


def test_sacrifice_must_agree_with_the_election_and_cast():
    assert bargain(False).paid is False
    assert bargain(True, offers=0).paid is False
    assert bargain(True, offers=2).paid is False
    assert bargain(True, identity='unrelated').paid is False
    assert bargain(True, token=False).paid is False
    assert bargain(True, token=None).paid is None
    assert bargain(None, offers=0).paid is None
    assert bargain(True, offers=0, omit_component=True).paid is None


@pytest.mark.parametrize('priority', [True, False, None])
def test_ordinary_instant_requires_priority_even_with_full_mana(priority):
    face = card('Summary Dismissal', 'Instant', mana_cost='{2}{U}{U}') | {'cmc': 4}
    graph = deck((face, packet()))
    spell = Observation('spell-cast', {'object': '0', 'actor': 'you', 'cast_id': 'first'}, {})
    result = assess(graph, proposal(priority), (), spell, ('R', 'R', 'U', 'U'), timing=True)
    assert result.paid is True
    assert result.route is priority
    assert result.permitted is priority
