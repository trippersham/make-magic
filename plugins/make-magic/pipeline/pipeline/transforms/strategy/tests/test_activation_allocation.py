"""A proposed activation must cover this price, with this payer's events and mana."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import casting_payments
from pipeline.transforms.strategy.ability_restrictions import RestrictionFacts
from pipeline.transforms.strategy.action_values import action_values
from pipeline.transforms.strategy.event_evidence import CastPaymentTotal, Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import card, packet
from pipeline.transforms.strategy.tests.test_cost_events import BASE, PUT, TAP
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_produced_mana_allocation import production
from pipeline.transforms.strategy.tests.test_wc_grant_shapes import ACTIVATE
from pipeline.transforms.strategy.tests.test_wc_mana_quantity import mana
from pipeline.transforms.strategy.tests.test_wc_payment_contract import activate
from pipeline.transforms.strategy.tests.test_wc_quantity_binding import CHANGE, PRICE, activation, upgrade

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical activation prices')


def propose(graph, edge, units, *payments, choice=None, window=None, **changes):
    facts = {'actor': 'you', 'object': edge.object_id, 'activation_id': 'use'}
    event = Observation('ability-activated', facts | changes, {}, action=edge.source_id, announcement=choice)
    window = window or RestrictionFacts(edge.source_id, edge.object_id, 'you', 'you', 'you', True, True)
    return casting_payments.assess_activation(graph, edge, event, units, window=window, payments=payments)


def tome(price):
    source = card('Tome', 'Artifact', f'{price}, {{T}}: Draw a card.')
    graph = deck((source, packet(activate(dict(BASE, mana=price, events=[TAP])))))
    (tap,) = graph.payment_components
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    common = {'activation_id': 'use', 'source': '0', 'object': '0', 'actor': 'you'}
    payment = Observation(
        'became-tapped',
        dict(common, object_controller='you', origin='battlefield', tapped=False),
        {'0': source},
        producer_key=tap.key,
    )
    return graph, draw, payment


def test_exact_slots_and_restrictions_are_independent_of_the_pool():
    graph, draw, tap = tome('{3}{U}{U}')
    window = RestrictionFacts(draw.source_id, '0', 'you', 'you', 'you', True, True, unspent=('C', 'C', 'C', 'U', 'U'))
    for units, want in (
        ('GBCUU', True),
        ('CCCU', False),
        ('CCCCU', False),
        ('CCCCUU', False),
        ('UUCCC', False),
        (('C', 'C', 'C', None, 'U'), None),
        (None, None),
        ('CCCUU', True),
    ):
        assert propose(graph, draw, units, tap, window=window) is want
    for priority, want in [('opponent', False), (None, None), ('you', True)]:
        assert propose(graph, draw, 'CCCUU', tap, window=replace(window, priority=priority)) is want


def test_activated_payment_checks_spent_unit_and_tap_together():
    graph, draw, tap = tome('{U}')
    for changes, want in (
        ({}, True),
        ({'mana_spent': 0}, False),
        ({'mana_spent': True}, False),
        ({'actor': 'opponent'}, False),
        ({'source_controller': 'opponent'}, False),
        ({'object_controller': 'opponent'}, False),
        ({'activation_id': 'other'}, False),
        ({'activation_id': None}, None),
        ({'object': 'other'}, False),
        ({'object': None}, None),
        ({'source': 'other'}, False),
    ):
        assert propose(graph, draw, 'U', tap, **changes) is want
    assert propose(graph, draw, 'C', tap) is False
    assert propose(graph, draw, '', tap) is False
    assert propose(graph, draw, 'U') is False
    assert propose(graph, draw, 'U', tap, tap) is False
    for changes, want in (
        ({'tapped': True}, False),
        ({'actor': 'opponent'}, False),
        ({'source_controller': 'opponent'}, False),
        ({'object_controller': 'opponent'}, False),
        ({'activation_id': None}, None),
        ({'activation_id': 'foreign'}, False),
        ({'tapped': None}, None),
    ):
        assert propose(graph, draw, 'U', replace(tap, facts=tap.facts | changes)) is want
    assert propose(replace(graph, payments=()), draw, 'U') is None
    assert propose(graph, draw, 'U', tap) is True


def test_chosen_x_supplies_each_generic_slot_on_this_occurrence():
    graph, draw, tap = tome('{X}{X}{U}')
    use = action_values(graph, draw, actor='you', identity='use', chosen_x=1)
    assert propose(graph, draw, 'CCU', tap, choice=use) is True
    assert propose(graph, draw, 'CU', tap, choice=use) is False
    foreign_graph, foreign, _ = tome('{X}{X}{U}')
    unrelated = action_values(foreign_graph, foreign, actor='you', identity='use', chosen_x=1)
    assert propose(graph, draw, 'CCU', replace(tap, announcement=unrelated), choice=use) is False
    assert propose(graph, draw, 'CCU', tap) is None
    assert propose(graph, draw, 'CCU', tap, choice=replace(use, identity='other')) is False
    assert propose(graph, draw, 'U', tap, choice=replace(use, chosen_x=0)) is True


def test_zero_treasures_require_a_choice_and_the_black_mana():
    source = card('Grim Hireling', 'Creature — Tiefling Rogue', f'{{B}}, {PRICE}: {CHANGE}')
    graph = deck((source, packet(upgrade(activation()))))
    (fee,) = graph.payment_components
    (effect,) = graph.select(Selector(0, 'power-toughness-changed'))
    use = action_values(graph, fee, actor='you', identity='use', chosen_x=0)
    facts = {'activation_id': 'use', 'object': 'a', 'actor': 'you', 'object_controller': 'you', 'origin': 'battlefield'}
    fee_event = Observation(
        'permanent-sacrificed', facts, {'a': {'type_line': 'Artifact — Treasure'}}, producer_key=fee.key
    )
    assert propose(graph, effect, 'B', choice=use) is True
    assert propose(graph, effect, '', choice=use) is False
    assert propose(graph, effect, 'B') is None
    assert propose(graph, effect, 'B', choice=replace(use, chosen_x=1)) is False
    assert propose(graph, effect, 'B', fee_event, choice=use) is False
    assert propose(graph, effect, 'B', fee_event, choice=replace(use, chosen_x=1)) is True
    assert propose(graph, effect, 'B', choice=replace(use, actor='opponent')) is False


def production_offer(symbol):
    facts = {'object': '0', 'source': '0', 'actor': 'you', 'activation_id': 'use', 'token': False}
    return Observation('mana-produced', dict(facts, mana_symbol=symbol), {})


@pytest.mark.parametrize('produces', [False, True])
def test_counter_debit_needs_the_balance_on_this_holder(produces):
    effect = 'Add {U}.' if produces else 'Draw a card.'
    source = card('Archive', 'Artifact', f'Remove two charge counters from this artifact: {effect}')
    price = dict(BASE, events=[dict(PUT, event='counter-removed', counter_kind='charge', quantity=2)])
    graph = deck((source, packet(activate(price, mana('U', 1) if produces else None))))
    (charge,) = graph.payment_components
    (edge,) = graph.select(Selector(0, 'mana-produced' if produces else 'draw-a-card'))
    facts = {
        'object': '0',
        'source': '0',
        'actor': 'you',
        'activation_id': 'use',
        'counter_kind': 'charge',
        'amount': 2,
        'origin': 'battlefield',
    }
    debit = Observation('counter-removed', facts, {'0': source}, producer_key=charge.key)

    def check(item):
        if not produces:
            return propose(graph, edge, (), item)
        pending = production_offer('U')
        result = graph.replace_pending(edge, pending, (), payments=(item,))
        if not result.observed:
            return result.permitted
        return casting_payments.allocate_ability_mana(graph, '{U}', (result.observed,), actor='you')

    for balance, expected in ((2, True), (1, False), (None, None)):
        assert check(replace(debit, facts=dict(facts, counter_count=balance))) is expected
    assert check(debit) is None
    assert check(replace(debit, objects={'0': dict(source, counters={'charge': 2})})) is True


def converter(price, symbol):
    source = card('Prism', 'Artifact', f'{price}: Add {{{symbol}}}.')
    graph = deck((source, packet(activate(dict(BASE, mana=price), mana(symbol, 1)))))
    (edge,) = graph.select(Selector(0, 'mana-produced'))
    return graph, edge, production_offer(symbol)


def test_activation_cannot_spend_its_own_output():
    graph, edge, pending = converter('{1}', 'G')
    unit = graph.replace_pending(edge, pending, ()).observed
    assert unit and propose(graph, edge, (unit,)) is False
    paid = graph.replace_pending(edge, pending, (), mana=('C',)).observed
    assert paid and propose(graph, edge, (paid,)) is False
    assert propose(graph, edge, (paid,), activation_id='second') is True
    assert graph.replace_pending(edge, pending, (), mana=(paid,)).permitted is False
    other = replace(pending, facts=dict(pending.facts, activation_id='second'))
    assert graph.replace_pending(edge, other, (), mana=(paid,)).permitted is True


def test_converter_requires_its_mana_input_before_the_output_can_be_spent():
    graph, edge, pending = converter('{G}', 'U')

    def spend(**evidence):
        result = graph.replace_pending(edge, pending, (), **evidence)
        if result.permitted is False:
            return False
        assert result.observed
        return casting_payments.allocate_ability_mana(graph, '{U}', (result.observed,), actor='you')

    assert spend() is None
    assert spend(mana=()) is False
    assert spend(mana=('R',)) is False
    assert spend(mana=(None,)) is None
    assert spend(mana=('G',)) is True


def test_completed_units_keep_their_source_and_cannot_pay_twice():
    source = card('Island', 'Land', '{T}: Add {U}.')
    target = card('Tome', 'Artifact', '{1}{U}: Draw a card.')
    graph = deck(
        (source, packet(dict(ACTIVATE, participants=[], effects=[mana('U', 1)]))),
        (target, packet(activate(dict(BASE, mana='{1}{U}')))),
    )
    (draw,) = graph.select(Selector(1, 'draw-a-card'))
    unit = production(graph, None, line=1, symbol='U')
    assert propose(graph, draw, ('C', unit)) is True
    assert propose(graph, draw, ('C', unit), activation_id='tap') is True
    assert propose(graph, draw, (unit, unit)) is False
    other = RestrictionFacts(draw.source_id, '1', 'opponent', 'opponent', 'opponent', True, True)
    assert propose(graph, draw, ('C', unit), window=other, actor='opponent') is False
    for wrong in (
        replace(unit, completed=False),
        replace(unit, facts=dict(unit.facts, actor='opponent')),
        replace(unit, facts=dict(unit.facts, amount=2)),
        replace(unit, facts=dict(unit.facts, source='1')),
        replace(unit, cast_payment=CastPaymentTotal('cast', '1', 'you', 2)),
    ):
        assert propose(graph, draw, ('C', wrong)) is False
    assert propose(graph, draw, ('C', replace(unit, facts=dict(unit.facts, activation_id=None)))) is None
    assert propose(graph, draw, ('C', unit)) is True


@pytest.fixture
def conversions():
    prism = card('Prism', 'Artifact', '{1}: Add {G}.')
    target = dict(card('Adept', 'Creature', '{1}{G}: Draw a card.', mana_cost='{1}{G}'), cmc=2)
    graph = deck(
        (prism, packet(activate(dict(BASE, mana='{1}'), mana('G', 1)))),
        (target, packet(activate(dict(BASE, mana='{1}{G}')))),
    )
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, 'mana-produced'))
    (draw,) = graph.select(Selector(1, 'draw-a-card'))
    return graph, edge, draw


def convert(graph, edge, identity, unit):
    pending = production_offer(edge.production.symbol)
    pending.facts.update(source=edge.object_id, object=edge.object_id, activation_id=identity)
    result = graph.replace_pending(edge, pending, (), mana=(unit,))
    assert result.permitted is True and result.observed and result.observed.completed
    return result.observed


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('depth', [1, 2])
def test_conversion_cannot_reuse_an_input(conversions, reverse, depth):
    graph, edge, draw = conversions
    first = convert(graph, edge, 'first', 'C')
    last = first
    for i in range(depth):
        last = convert(graph, edge, str(i), last)
    pair = (last, first) if reverse else (first, last)
    assert propose(graph, draw, ('C', last)) is True
    assert propose(graph, draw, pair) is False


def test_conversion_cannot_fund_its_own_ancestor(conversions):
    graph, edge, _ = conversions
    first = convert(graph, edge, 'use', 'C')
    second = convert(graph, edge, 'second', first)
    third = convert(graph, edge, 'third', second)
    for unit in (second, third):
        assert propose(graph, edge, (unit,), activation_id='next') is True
        assert propose(graph, edge, (unit,)) is False
        result = graph.replace_pending(edge, production_offer('G'), (), mana=(unit,))
        assert result.permitted is False and result.observed is None


def test_conversions_share_only_identified_inputs(conversions):
    graph, edge, draw = conversions
    first = convert(graph, edge, 'first', 'C')
    second = convert(graph, edge, 'second', first)
    other = convert(graph, edge, 'other', 'C')
    independent = convert(graph, edge, 'third', other)
    shared = convert(graph, edge, 'third', first)
    unknown = convert(graph, edge, 'third', None)
    assert propose(graph, draw, (first, other)) is True
    assert propose(graph, draw, (second, independent)) is True
    assert propose(graph, draw, (second, unknown)) is None
    first.facts['activation_id'] = 'changed'
    assert propose(graph, draw, (second, shared)) is False


def test_spell_and_ability_prices_check_the_same_conversion(conversions):
    from pipeline.transforms.strategy.tests.test_mana_cast_triggers import proposal

    graph, edge, _ = conversions
    first = convert(graph, edge, 'first', 'C')
    second = convert(graph, edge, 'second', first)
    total = CastPaymentTotal('cast', '1', 'a', 2)
    cases: tuple[tuple[casting_payments.Unit, bool], ...] = (('C', True), (first, False))
    for unit, expected in cases:
        pair = (unit, second)
        cast_units = tuple(replace(u, cast_payment=total) if isinstance(u, Observation) else u for u in pair)
        assert proposal(graph, graph.cards[1], cast_units, total).permitted is expected
        assert casting_payments.allocate_ability_mana(graph, '{1}{G}', pair, actor='you') is expected


def test_one_land_activation_cannot_supply_both_alternatives_even_through_conversion():
    from pipeline.transforms.strategy.tests.test_intrinsic_land_mana import activation as tap_for

    land = card('Hinterland Harbor', 'Land', '{T}: Add {G} or {U}.')
    prism = card('Prism', 'Artifact', '{1}: Add {G}.')
    graph = deck((land, packet(tap_for('GU'))), (prism, packet(activate(dict(BASE, mana='{1}'), mana('G', 1)))))
    green, blue = graph.select(Selector(0, 'mana-produced'))
    (converter,) = graph.select(Selector(1, 'mana-produced'))
    (tap,) = graph.payment_components
    face = {'0': graph.card_at_rest(0)}

    def supply(edge, identity):
        facts = {'actor': 'you', 'object': '0', 'source': '0', 'activation_id': identity, 'token': False}
        cost = dict(facts, origin='battlefield', object_controller='you', tapped=False, entered_this_turn=False)
        payment = Observation('became-tapped', cost, face, producer_key=tap.key)
        pending = Observation('mana-produced', dict(facts, mana_symbol=edge.production.symbol), face)
        unit = graph.replace_pending(edge, pending, (), payments=(payment,)).observed
        assert unit and unit.completed
        return unit

    def spend(*units):
        return casting_payments.allocate_ability_mana(graph, '{2}', units, actor='you')

    left, right = supply(green, 'tap'), supply(blue, 'tap')
    assert spend(left, right) is False
    assert spend(right, left) is False
    assert spend(left, supply(blue, 'another')) is True
    converted = convert(graph, converter, 'convert', right)
    assert spend(left, converted) is False
    assert spend(converted, 'C') is True
    partial = replace(graph, abilities=tuple(e for e in graph.abilities if e is not blue))
    assert casting_payments.allocate_ability_mana(partial, '{G}', (converted,), actor='you') is None
