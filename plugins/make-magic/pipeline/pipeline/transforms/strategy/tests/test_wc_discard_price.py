"""The spell is already on the stack when its caster discards a card to pay for it."""

import json
from dataclasses import replace

import pytest

from pipeline.transforms.strategy.casting_payments import assess
from pipeline.transforms.strategy.event_evidence import CastPaymentTotal, Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import BASE, DRAW, OBJ, card, packet
from pipeline.transforms.strategy.tests.test_cost_events import BASE as COST
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, effect
from pipeline.transforms.strategy.tests.test_wc_regulate_routes import cast

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Requires the canonical direct contract')


DISCARD = {'event': 'discard', 'subject': dict(OBJ, controller='you', zone='hand'), 'quantity': 1}


def discard_spell(count) -> tuple[dict, dict]:
    """Thrill of Possibility and Cathartic Reunion differ by one discard and one draw."""
    name, kind, price, result = {
        1: ('Thrill of Possibility', 'Instant', 'a card', 'two'),
        2: ('Cathartic Reunion', 'Sorcery', 'two cards', 'three'),
    }[count]
    text = f'As an additional cost to cast this spell, discard {price}.\nDraw {result} cards.'
    source = card(name, kind, text, mana_cost='{1}{R}') | {'cmc': 2}
    hand = dict(DISCARD, quantity=count)
    fee = {'id': 'fee', 'line': 1, 'optional': False, 'cost': dict(COST, events=[hand])}
    row = dict(
        ACTION, kind='spell', participants=[], line=2, additional=fee, effects=[effect(DRAW, quantity=count + 1)]
    )
    return source, row


@pytest.fixture(scope='module')
def thrill():
    source, row = discard_spell(1)
    graph = deck((source, packet(row)))
    assert not graph.gaps and not graph.incomplete
    (discard,) = graph.payment_components
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    total = CastPaymentTotal('first', discard.object_id, 'Ada', 2)
    action = cast(subject='0', actor='Ada', origin='hand', origin_player='Ada', mana_value=2, permanent_spell=False)
    return graph, discard, draw, total, action


@pytest.mark.parametrize(
    ('change', 'expected'),
    [
        ({'object': '0'}, False),
        ({'object_owner': 'opponent'}, False),
        ({'owner': 'opponent', 'object_owner': 'you'}, False),
        ({'owner': 'Ben'}, False),
        ({'origin_player': 'Ben'}, False),
        ({'origin': 'graveyard'}, False),
        ({'actor': 'opponent'}, False),
        ({'object': None}, None),
        ({'actor': None}, None),
        ({'actor': None, 'owner': 'opponent'}, False),
        ({'object': None, 'origin_player': 'Ben'}, False),
        ({'object_owner': 'Ada', 'owner': 'you', 'origin_player': 'Ada'}, True),
        ({'origin': 'hand', 'destination': 'exile'}, True),
    ],
)
def test_discard_uses_the_payers_hand(thrill, change, expected):
    graph, discard, draw, total, action = thrill
    actor = {'object': 'you', 'actor': 'you'}
    result = Observation('draw-a-card', actor, {}, cast_payment=total)
    spell = Observation('spell-cast', dict(actor, object=total.spell), {}, cast_payment=total)
    for update, want in (({}, True), (change, expected), ({}, True)):
        facts = {'actor': 'you', 'object': 'held'} | update
        fee = Observation('discard', facts, {}, producer_key=discard.key, cast_payment=total)
        for payment in (fee, replace(fee, facts=dict(facts, caster='Ada', cast_id='first'), cast_payment=None)):
            assert graph.bind_pending(discard, payment)[0] is want
            assert graph.replace_pending(discard, payment, []).permitted is want
            outcome = graph.replace_pending(draw, result, [], payments=[payment])
            assert outcome.permitted is want
            assert bool(outcome.observed and outcome.observed.completed) is (want is True)
            price = assess(graph, action, [], spell, ['C', 'R'], timing=True, extras=[payment])
            assert price.route is True and price.paid is want and price.permitted is want


def test_cycling_can_discard_its_own_card():
    cycling = dict(BASE, keyword={'name': 'cycling', 'mana': '{2}', 'land_type': None})
    graph = deck((card('Drifting Meadow', 'Land', 'Cycling {2}', keywords=['Cycling']), packet(keywords=[cycling])))
    assert not graph.gaps
    (discard,) = graph.select(Selector(0, 'discard'))
    for owner, expected in (('you', True), ('opponent', False), ('you', True)):
        facts = {'actor': 'you', 'object': discard.object_id, 'owner': owner}
        assert graph.bind_pending(discard, Observation('discard', facts, {}))[0] is expected


def test_a_named_hand_needs_a_consistent_payer(thrill):
    graph, discard, _, total, _ = thrill
    facts = {'object': 'held', 'actor': 'you', 'origin_player': 'Ada'}
    for receipt, change, expected in (
        (None, {'caster': 'Ada'}, True),
        (None, {}, None),
        (None, {'owner': 'Ben'}, False),
        (None, {'caster': 'Ben'}, False),
        (total, {'caster': 'Ben'}, False),
        (total, {'controller': 'opponent'}, False),
        (total, {}, True),
    ):
        fee = Observation('discard', facts | change, {}, producer_key=discard.key, cast_payment=receipt)
        assert graph.bind_pending(discard, fee)[0] is expected


def test_discard_uses_the_payer_on_the_whole_cast(thrill):
    graph, discard, draw, total, action = thrill
    actor = {'object': 'you', 'actor': 'you', 'cast_id': 'first'}
    spell = Observation('spell-cast', dict(actor, object=total.spell), {})
    result = Observation('draw-a-card', actor, {}, cast_payment=total)
    for hand, expected in (('Ada', True), ('Ben', False), ('Ada', True)):
        facts = dict(actor, object='held', origin_player=hand)
        fee = Observation('discard', facts, {}, producer_key=discard.key)
        assert graph.bind_pending(discard, fee)[0] is None
        assert graph.replace_pending(draw, result, [], payments=[fee]).permitted is expected
        assert assess(graph, action, [], spell, ['C', 'R'], timing=True, extras=[fee]).paid is expected
        assert 'caster' not in fee.facts
        # A draw recipient alone does not identify the caster.
        unnamed = replace(result, facts=dict(actor, object='Ada'), cast_payment=None)
        assert graph.replace_pending(draw, unnamed, [], payments=[fee]).permitted is None


def _prices(tmp_path, route, count, *, cited=True):
    """Keep the optional-price wire shape as an adapter control. Isolate the printed draw clauses."""
    from pipeline.transforms.strategy.tests.test_cost_events import TAP
    from pipeline.transforms.strategy.tests.test_wc_payment_contract import activate

    hand = dict(DISCARD, quantity=count)
    if route in ('cast', 'optional'):
        source, action = discard_spell(2 if route == 'cast' else 1)
        if route == 'optional':
            # Exercise the optional adapter independently of the mandatory cast.
            source = card(
                'Adapter',
                'Instant',
                'As an additional cost to cast this spell, you may discard a card.\nIf you do, draw a card.',
                mana_cost='{1}{R}',
            )
            action['additional']['optional'] = True
            action['effects'] = [effect(DRAW, payment='fee')]
        action['additional']['cost']['events'] = [hand]
    elif route == 'activate':
        source = card('Selhoff Entomber', 'Creature — Zombie', '{T}, Discard a creature card: Draw a card.')
        action = dict(
            activate(dict(COST, events=[TAP, hand])),
            conditions=['Discard a creature card'] if cited else [],
        )
    else:
        source = card(
            'Plasma Cascade', 'Instant', 'You may discard a card. If you do, draw a card.', mana_cost='{2}{R}'
        )
        fee = {'id': 'fee', 'line': 1, 'optional': True, 'cost': dict(COST, events=[hand])}
        action = dict(
            ACTION,
            kind='spell',
            participants=[],
            additional=None,
            payments=[fee],
            effects=[effect(DRAW, payment='fee')],
        )
    return cached_graphs(tmp_path, source, action)


def cached_graphs(tmp_path, source, action):
    """Compile the same price on author response and cache hit."""
    from pipeline.transforms.strategy.assets import load_assets
    from pipeline.transforms.strategy.card_extraction import materialize_card_edges
    from pipeline.transforms.strategy.conditional_edges import compile_graph
    from pipeline.transforms.strategy.tests.test_ability_compiler import EMPTY
    from pipeline.transforms.strategy.tests.test_wc_validation import Replies

    for backend in (Replies(json.dumps(dict(EMPTY, abilities=[action]))), Replies()):
        records = materialize_card_edges([source], backend=backend, model_id='offline', store_dir=tmp_path)
        yield compile_graph([source], records, set(load_assets().events))


@pytest.mark.parametrize(
    'route,amount,restricted', [('cast', 2, False), ('optional', 1, False), ('offer', 1, False), ('activate', 1, True)]
)
@pytest.mark.parametrize('implicit', [True, False])
def test_discard_price_is_exact_on_each_route(tmp_path, route, amount, restricted, implicit):
    from pipeline.transforms.strategy.tests.test_wc_payment_ban import check

    for graph in _prices(tmp_path, route, None if implicit else amount):
        assert not graph.gaps and not graph.incomplete
        *others, hand = graph.payment_components
        assert hand.output and hand.output.fragment == ('t:creature' if restricted else '')
        assert hand.quantity == amount
        (draw,) = graph.select(Selector(0, 'draw-a-card'))
        actor = {'actor': 'you', 'object': 'you', 'cast_id': 'first', 'caster': 'a'}
        if route == 'activate':
            actor = {'actor': 'you', 'object': 'you', 'activation_id': 'first'}
        tap = dict(actor, object='0', tapped=False, origin='battlefield', object_controller='you')
        taps = [Observation('became-tapped', tap, {'0': graph.cards[0]}, producer_key=p.key) for p in others]
        for n, kind, want in [
            (amount, 'Creature', True),
            (0, 'Creature', False),
            (3 - amount, 'Creature', False),
            (amount, 'Land', not restricted),
            (amount, None, None if restricted else True),
            (amount, 'Creature', True),
        ]:
            facts = dict(actor, object='held', origin='hand', quantity=n)
            objects = {'held': {'type_line': kind}} if kind else {}
            fee = Observation('discard', facts, objects, producer_key=hand.key)
            assert graph.bind_pending(hand, fee)[0] is want
            payments = [*taps, fee]
            result = graph.replace_pending(draw, Observation('draw-a-card', actor, {}), [], payments=payments)
            assert result.permitted is want
            assert bool(result.observed and result.observed.completed) is (want is True)
            if route == 'cast':
                assert check(graph, 'C', 'R', spent=2, origin='hand', extras=payments).permitted is want


@pytest.mark.parametrize('route,count', [('activate', 1), ('cast', 1), ('offer', 2)])
def test_do_not_broaden_a_missing_selector_or_inconsistent_count(tmp_path, route, count):
    for graph in _prices(tmp_path, route, count, cited=False):
        assert graph.gaps
        assert not graph.payment_components and not graph.select(Selector(0, 'draw-a-card'))
