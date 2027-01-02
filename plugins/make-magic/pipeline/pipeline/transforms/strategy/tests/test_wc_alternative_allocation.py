"""A quoted starting price must stay on its elected cast and its own material."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.casting_payments import Unit, assess
from pipeline.transforms.strategy.event_evidence import CastPaymentTotal, Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.provision_prices import PriceAction, quote
from pipeline.transforms.strategy.provision_regulation import Origin
from pipeline.transforms.strategy.regulations import Cast
from pipeline.transforms.strategy.tests.test_ability_compiler import RESULT, card, packet
from pipeline.transforms.strategy.tests.test_ability_permissions import STATIC
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_provision_prices import price
from pipeline.transforms.strategy.tests.test_wc_default_roles import declaration
from pipeline.transforms.strategy.tests.test_wc_specialized_discovery import force, without

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical payment components')


@pytest.fixture
def proposal():
    face, doc = force()
    graph = deck(
        (dict(face, cmc=3, mana_cost='{1}{U}{U}'), doc),
        (card('Disorder in the Court', 'Instant', '', mana_cost='{X}{W}{U}'), packet()),
    )
    assert not graph.gaps
    (bound,) = graph.provisions
    (component,) = graph.payment_components
    action = PriceAction(bound.edge.source_id, 'spell', 'a', 'a', 'alternative', turn_player='b')
    facts = {
        'actor': 'you',
        'caster': 'a',
        'object': '1',
        'origin': 'hand',
        'source': '0',
        'token': False,
        'object_owner': 'you',
        'amount': 1,
        'cast_id': 'spell',
    }
    receipt = Observation(
        'card-exiled',
        facts,
        {'1': dict(graph.cards[1], colors=['W', 'U']), '0': graph.cards[0]},
        action=component.source_id,
        producer_key=component.key,
    )
    assert quote(bound, action).possible is True
    assert graph.replace_pending(component, receipt, ()).permitted is True
    return graph, bound, action, receipt


def allocate(graph, via, extras, units: tuple[Unit, ...] = (), *, zone: Origin = 'hand', priority=True, mv=3, **kw):
    cast = Cast(
        kind='cast',
        subject='0',
        actor='a',
        origin=zone,
        origin_player='a',
        mana_value=mv,
        permanent_spell=False,
        priority=priority,
    )
    spell = Observation(
        'spell-cast',
        {'object': '0', 'actor': 'you', 'caster': 'a', 'cast_id': 'spell', 'origin': zone},
        {'0': graph.cards[0]},
        cast_payment=CastPaymentTotal('spell', '0', 'a', len(units)),
    )
    return assess(graph, cast, (), spell, units, via=via, extras=extras, timing=True, **kw)


def test_substitution_needs_election_and_receipt(proposal):
    g, rule, use, pay = proposal
    via = (rule, use)
    assert allocate(g, via, (pay,)).permitted is True
    missing = allocate(g, via, ())
    assert missing.route is True and missing.paid is False
    assert allocate(g, via, (pay, pay)).paid is False
    assert allocate(g, via, (pay,), ('C', 'U', 'U')).paid is False
    assert allocate(g, None, (pay,)).paid is False
    assert allocate(g, None, (), ('C', 'U', 'U')).permitted is True
    assert allocate(g, None, (), ('C', 'U')).paid is False
    assert allocate(g, via, (pay,)).price == '{0}'
    additional = replace(use, additional=(price(mana='{1}'),))
    assert allocate(g, (rule, additional), (pay,)).paid is None


@pytest.mark.parametrize('tax,units', [(2, ('C',)), (3, ('C', 'C'))])
def test_change_only_the_base_before_adjustments(proposal, tax, units):
    g, rule, use, pay = proposal
    for offered, want in ((units, True), (units[:-1], False), (units, True)):
        result = allocate(g, (rule, use), (pay,), offered, increase=tax, reduction=1)
        assert result.paid is want
        assert result.price == '{' + str(tax - 1) + '}'


def test_quote_cannot_change_source_payer_or_turn(proposal):
    g, rule, use, pay = proposal
    for field, value in (
        ('identity', 'other'),
        ('source', use.source._replace(position=1)),
        ('actor', 'c'),
        ('controller', 'b'),
        ('route', 'mana'),
        ('card', g.cards[1]),
        ('turn_player', 'a'),
    ):
        assert allocate(g, (rule, replace(use, **{field: value})), (pay,)).paid is False
    for field in ('identity', 'actor', 'controller', 'turn_player'):
        assert allocate(g, (rule, replace(use, **{field: None})), (pay,)).paid is None
    assert allocate(g, (replace(rule, edge=replace(rule.edge)), use), (pay,)).permitted is False
    assert allocate(without(g, rule.edge), (rule, use), (pay,)).permitted is False
    (component,) = g.payment_components
    assert allocate(without(g, component), (rule, use), (pay,)).paid is None
    assert allocate(g, (rule, use), (pay,), zone='graveyard').route is False
    assert allocate(g, (rule, use), (pay,), priority=False).route is False
    assert allocate(g, (rule, use), (pay,), mv=0).route is False
    assert allocate(g, (rule, use), (pay,)).permitted is True


def test_substitute_checks_the_actual_material_and_receipt(proposal):
    g, rule, use, pay = proposal
    for field, value in (
        ('caster', 'b'),
        ('cast_id', 'other'),
        ('amount', 2),
        ('origin', 'graveyard'),
        ('object', '0'),
        ('object_owner', 'opponent'),
    ):
        wrong = replace(pay, facts=pay.facts | {field: value})
        assert allocate(g, (rule, use), (wrong,)).paid is False
    for field in ('cast_id', 'object_owner', 'object', 'origin', 'actor'):
        missing = replace(pay, facts={k: v for k, v in pay.facts.items() if k != field})
        assert allocate(g, (rule, use), (missing,)).paid is None, field
    wrong = replace(pay, objects={'1': {'colors': ['B']}})
    assert allocate(g, (rule, use), (wrong,)).paid is False
    conflict = replace(pay, cast_payment=CastPaymentTotal('spell', '0', 'a', 1))
    assert allocate(g, (rule, use), (conflict,)).paid is False
    assert allocate(g, (rule, use), (pay,)).paid is True


def test_green_alternative_is_independent_of_the_blue_source(proposal):
    _, blue, _, receipt = proposal
    clause = "If it's not your turn, you may exile a green card from your hand rather than pay this spell's mana cost."
    cost = price(exile_from_hand='c:g', exile_count=1).model_dump()
    payment = {'id': 'pitch', 'line': 1, 'cost': cost, 'optional': True, 'sacrifice_guards': []}
    rule = {'kind': 'alternative-mana-payment', 'clause': clause, 'payment': 'pitch', 'when': 'not-your-turn'}
    effect = dict(RESULT, payment='pitch', provision=rule)
    spell = dict(card('Force of Vigor', 'Instant', clause, mana_cost='{2}{G}{G}'), cmc=4)
    g = deck(
        (spell, declaration(dict(STATIC, payments=[payment], effects=[effect]))),
        (card('Growth Spiral', 'Instant', '', mana_cost='{G}{U}'), packet()),
    )
    assert not g.gaps
    (green,) = g.provisions
    (component,) = g.payment_components
    use = PriceAction(green.edge.source_id, 'spell', 'a', 'a', 'alternative', 'b')
    pay = replace(
        receipt,
        action=component.source_id,
        producer_key=component.key,
        objects={'0': g.cards[0], '1': dict(g.cards[1], colors=['U', 'G'])},
    )
    assert allocate(g, (green, use), (pay,), mv=4).permitted is True
    assert allocate(g, (blue, use), (pay,), mv=4).permitted is False
    blue_only = replace(pay, objects={'0': g.cards[0], '1': dict(receipt.objects['1'])})
    assert allocate(g, (green, use), (blue_only,), mv=4).permitted is False
    assert allocate(g, None, (), ('C', 'C', 'G', 'G'), mv=4).permitted is True
