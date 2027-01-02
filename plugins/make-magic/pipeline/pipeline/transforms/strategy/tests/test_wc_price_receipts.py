"""All receipts describe one cast, even when the spell carries no receipt itself."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.action_values import action_values
from pipeline.transforms.strategy.casting_payments import assess
from pipeline.transforms.strategy.event_evidence import CastPaymentTotal, Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, OBJ, card, ref
from pipeline.transforms.strategy.tests.test_cost_events import BASE
from pipeline.transforms.strategy.tests.test_wc_action_values import ceiling
from pipeline.transforms.strategy.tests.test_wc_discard_price import cached_graphs
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, effect
from pipeline.transforms.strategy.tests.test_wc_payment_contract import sacrifice
from pipeline.transforms.strategy.tests.test_wc_payment_occurrence import PLAYER
from pipeline.transforms.strategy.tests.test_wc_regulate_routes import cast

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Requires the canonical direct contract')
TOTAL = CastPaymentTotal('first', '0', 'a', 1)
RESHAPE = CastPaymentTotal('first', '0', 'a', 2)


@pytest.fixture(scope='module', params=['fresh', 'cached'])
def graph(request, tmp_path_factory):
    """The sacrifice and shuffle must agree on the X chosen for Reshape."""
    text = (
        'As an additional cost to cast this spell, sacrifice an artifact.\n'
        'Search your library for an artifact card with mana value X or less, put it onto the battlefield, then shuffle.'
    )
    source = card('Reshape', 'Sorcery', text, mana_cost='{X}{U}{U}') | {'cmc': 2}
    found = dict(
        OBJ,
        zone='library',
        destination='battlefield',
        fragment='t:artifact',
        controller='you',
        token=False,
        snapshot='resolution',
        guards=[ceiling()],
    )
    search = effect(
        event='search-library',
        subject=ref('you'),
        library_owner=ref('you'),
        maximum=1,
        found=found,
        result_id='search',
        conditions=['with mana value X or less'],
    )
    entry = effect(event='artifact-enters', subject=ref('search', 'found'), tapped=None)
    fee = {'id': 'fee', 'line': 1, 'optional': False, 'cost': dict(BASE, events=[sacrifice(fragment='t:artifact')])}
    row = dict(
        ACTION,
        kind='spell',
        line=2,
        participants=[],
        additional=fee,
        effects=[search, entry, effect(event='library-shuffled', subject=ref('you'))],
    )
    graphs = cached_graphs(tmp_path_factory.mktemp('reshape'), source, row)
    compiled = next(graphs)
    if request.param == 'cached':
        compiled = next(graphs)
    assert not compiled.gaps and not compiled.incomplete
    return compiled


@pytest.fixture
def payment(graph):
    (edge,) = graph.payment_components
    facts = {'object': 'ring', 'actor': 'you', 'origin': 'battlefield', 'object_controller': 'you'}
    return Observation(
        'permanent-sacrificed', facts, {'ring': {'type_line': 'Artifact'}}, producer_key=edge.key, cast_payment=RESHAPE
    )


def _check(graph, fee, paid, allowed, *, total: CastPaymentTotal | None = RESHAPE, named=True, chosen: int | None = 0):
    (shuffle,) = graph.select(Selector(0, 'library-shuffled'))
    value = 2 if chosen is None else 2 + chosen
    action = cast(subject='0', origin='hand', mana_value=value, permanent_spell=False)
    use = action_values(graph, shuffle, actor='a', identity='first', chosen_x=chosen, payment=total)
    facts = {'object': '0', 'actor': 'you', 'origin': 'hand'}
    if named:
        facts['cast_id'] = 'first'
    spell = Observation('spell-cast', facts, {}, cast_payment=total if named else None, announcement=use)
    move = Observation('library-shuffled', PLAYER, {}, cast_payment=total if named else None, announcement=use)
    price = assess(graph, action, [], spell, ['U', 'U'], timing=True, extras=[fee])
    # An explicit stack value needs the named spell's own announcement.
    assert price.route is (True if named and chosen is not None else None)
    assert price.paid is paid and price.permitted is paid
    outcome = graph.replace_pending(shuffle, move, [], payments=[fee])
    assert outcome.permitted is allowed
    assert bool(outcome.observed and outcome.observed.completed) is (allowed is True)


def test_component_announcement_constrains_the_whole_price(graph, payment):
    (edge,) = graph.payment_components
    for change in ({}, {'cast_id': 'other'}, {'caster': 'b'}, {'mana_spent': 0}, {}):
        total = replace(RESHAPE, **change)
        use = action_values(graph, edge, actor=total.caster, identity=total.cast_id, chosen_x=0, payment=total)
        fee = replace(payment, announcement=use, cast_payment=None)
        _check(graph, fee, not change, not change)
        named = replace(fee, facts=dict(fee.facts, cast_id='first', caster='a'))
        valid = total.cast_id == 'first' and total.caster == 'a'
        assert graph.bind_pending(edge, named)[0] is graph.replace_pending(edge, named, []).permitted is valid


def test_announcement_without_a_main_receipt_still_constrains_a_cast(graph, payment):
    for change in ({}, {'cast_id': 'other'}, {'caster': 'b'}, {'spell': '1'}, {'mana_spent': 0}, {}):
        fee = replace(payment, cast_payment=replace(RESHAPE, **change))
        _check(graph, fee, False if change else None, not change, named=False)
    _check(graph, payment, True, True)


def test_announced_total_must_cover_the_mana_actually_spent(graph, payment):
    (edge,) = graph.payment_components
    for spent, expected in ((None, True), (0, False), (2, True)):
        use = action_values(
            graph, edge, actor='a', identity='first', chosen_x=0, payment=replace(RESHAPE, mana_spent=spent)
        )
        proposal = replace(payment, announcement=use, cast_payment=None, facts=dict(payment.facts, cast_id='first'))
        # The shuffle alone cannot price the mana allocation.
        _check(graph, proposal, expected, True, total=None)


@pytest.mark.parametrize('outer,inner', [(2, None), (None, 2), (2, 2), (2, 1)])
def test_component_and_choice_may_only_partially_describe_the_same_total(graph, payment, outer, inner):
    (edge,) = graph.payment_components
    choice = action_values(
        graph, edge, actor='a', identity='first', chosen_x=0, payment=replace(RESHAPE, mana_spent=inner)
    )
    fee = replace(payment, cast_payment=replace(RESHAPE, mana_spent=outer), announcement=choice)
    assert graph.bind_pending(edge, fee)[0] is (inner != 1)
    _check(graph, fee, inner != 1, inner != 1)


@pytest.mark.parametrize('main,component', [(0, 0), (1, 0), (0, 1), (1, 1), (None, 1), (0, None), (None, None)])
def test_one_chosen_x_per_price(graph, payment, main, component):
    (edge,) = graph.payment_components
    choice = action_values(graph, edge, actor='a', identity='first', chosen_x=component, payment=RESHAPE, resolved=None)
    fee = replace(payment, announcement=choice)
    conflict = main is not None and component is not None and main != component
    # Two blue mana cover only X=0. An unnamed amount cannot establish the allocation.
    paid = False if conflict or main == 1 else None if main is None else True
    _check(graph, fee, paid, not conflict, chosen=main)
    _check(graph, payment, True, True)


def test_two_mana_contributions_cannot_name_different_casts():
    from pipeline.transforms.strategy.tests.test_ability_compiler import BASE as CITATION
    from pipeline.transforms.strategy.tests.test_ability_compiler import packet
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
    from pipeline.transforms.strategy.tests.test_wc_payment_ban import offer

    method = dict(CITATION, keyword={'name': 'delve', 'clause': 'Delve'})
    # Two cards cover two generic symbols on Treasure Cruise.
    source = card('Treasure Cruise', 'Sorcery', 'Delve', mana_cost='{7}{U}') | {'cmc': 8}
    graph = deck((source, packet(keywords=[method])))
    assert not graph.gaps
    action = cast(subject='0', origin='hand', origin_player='a', mana_value=8, permanent_spell=False)
    pending = Observation('spell-cast', {'object': '0', 'actor': 'you', 'origin': 'hand'}, {})
    total = replace(TOTAL, mana_spent=6)
    first = replace(offer(graph, 'one'), cast_payment=total)
    second = replace(
        offer(graph, 'two'), facts={'object': 'two', 'actor': 'you', 'origin': 'graveyard', 'object_owner': 'you'}
    )
    for change in (
        {},
        {'cast_id': 'other'},
        {'caster': 'b'},
        {'spell': '1'},
        {'mana_spent': 0},
        {'mana_spent': None},
        {},
    ):
        other = replace(second, cast_payment=replace(total, **change))
        conflict = bool(change) and change != {'mana_spent': None}
        for pair in ((first, other), (other, first)):
            units = [*pair, *'CCCCCU']
            price = assess(graph, action, [], pending, units, timing=True)
            assert price.route is True and price.paid is (False if conflict else None)
            named = replace(pending, cast_payment=total)
            assert assess(graph, action, [], named, units, timing=True).permitted is (not conflict)


def test_offered_price_has_one_election_on_its_own_cast():
    from pipeline.transforms.strategy.tests.test_ability_compiler import packet
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
    from pipeline.transforms.strategy.tests.test_wc_payment_contract import SAC

    text = (
        'As an additional cost to cast this spell, you may sacrifice a creature.\n'
        'Draw a card. If you paid the additional cost, draw two cards.'
    )
    source = card('Offering', 'Instant', text, mana_cost='{X}{G}')
    fee = {'id': 'fee', 'line': 1, 'optional': True, 'cost': dict(BASE, events=[sacrifice()])}
    row = dict(
        ACTION,
        kind='spell',
        participants=[],
        line=2,
        additional=fee,
        effects=[effect(DRAW), effect(DRAW, payment='fee', quantity=2)],
    )
    graph = deck((source, packet(row)))
    assert not graph.gaps
    (price,) = graph.payment_components
    draws = graph.select(Selector(0, 'draw-a-card'))
    (draw,) = [edge for edge in draws if edge.payment_id == price.payment_id]
    (independent,) = [edge for edge in draws if edge.payment_id is None]
    objects = {'offering': {'type_line': 'Creature'}}
    facts = {'actor': 'you', 'object': 'offering', 'object_controller': 'you', 'origin': 'battlefield'}
    for result_choice, payment_choice in ((True, True), (False, True), (True, False), (False, False), (True, True)):

        def selected(edge, decision):
            return action_values(
                graph, edge, actor='a', identity='first', chosen_x=0, payment=TOTAL, pay_optional=decision
            )

        result = Observation(
            'draw-a-card', PLAYER, objects, cast_payment=TOTAL, announcement=selected(draw, result_choice)
        )
        payment = Observation(
            SAC,
            facts,
            objects,
            cast_payment=TOTAL,
            producer_key=price.key,
            announcement=selected(price, payment_choice),
        )
        free = replace(result, announcement=selected(independent, result_choice))
        assert graph.replace_pending(independent, free, []).permitted is True
        assert graph.bind_pending(price, payment)[0] is payment_choice
        assert graph.replace_pending(price, payment, []).permitted is payment_choice
        outcome = graph.replace_pending(draw, result, [], payments=[payment])
        assert outcome.permitted is (result_choice and payment_choice)
        assert bool(outcome.observed) is (result_choice and payment_choice)


@pytest.mark.parametrize('mana,x', [('{G}', None), ('{X}{G}', 0)])
def test_explicit_life_fee_cannot_pay_a_mana_election(mana, x):
    from pipeline.transforms.strategy.tests.test_wc_payment_choice import offering, use

    graph, price, draw = offering('pay 5 life or pay {2}', {'one_of': {'life': 5, 'mana': '{2}'}}, mana=mana)
    action = cast(subject='0', origin='hand', mana_value=graph.cards[0]['cmc'], permanent_spell=False)
    for arm in ('mana', 'life'):
        paid = Observation(
            'life-loss-drain',
            PLAYER | {'amount': 5},
            {},
            announcement=use(graph, price, arm, x),
            producer_key=price.key,
            cast_payment=TOTAL,
        )
        spell = Observation(
            'spell-cast',
            {'object': '0', 'actor': 'you', 'origin': 'hand'},
            {},
            announcement=use(graph, draw, 'mana', x),
            cast_payment=TOTAL,
        )
        assert assess(graph, action, [], spell, ['G'], timing=True, extras=[paid]).paid is False


def test_only_selected_modes_supply_results_and_trigger_listeners():
    from pipeline.transforms.strategy.tests.test_ability_compiler import packet
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
    from pipeline.transforms.strategy.tests.test_wc_payment_occurrence import CAST, listener

    options = [{'id': name, 'line': i, 'cost': dict(BASE, mana='{1}')} for i, name in enumerate(('draw', 'gain'), 2)]
    choices = {'minimum': 1, 'maximum': 2, 'repeatable': False, 'options': options}
    effects = [
        effect(DRAW, line=2, mode='draw'),
        effect(event='lifegain', subject=ref('you'), line=3, quantity=2, mode='gain'),
    ]
    row = dict(ACTION, kind='spell', line=1, participants=[], additional=None, choices=choices, effects=effects)
    text = 'Spree\n+ {1} — Draw a card.\n+ {1} — You gain 2 life.'
    graph = deck(
        (card('Example', 'Instant', text, mana_cost='{X}{G}'), packet(row)),
        listener('gain life', 'lifegain', subject='player'),
    )
    assert not graph.gaps
    (gain,) = graph.select(Selector(0, 'lifegain'))
    (watch,) = graph.select(Selector(1, 'draw-a-card'))
    for modes in (('gain',), ('draw',), ('gain', 'draw')):
        use = action_values(graph, gain, actor='a', identity='first', modes=modes, chosen_x=1)
        proposal = Observation('lifegain', PLAYER | CAST, {}, announcement=use)
        outcome = graph.replace_pending(gain, proposal, [])
        assert outcome.permitted is graph.matches_outcome(watch, outcome) is ('gain' in modes)


@pytest.mark.parametrize('method,symbol', [('Convoke', 'W'), ('Delve', '1')])
def test_spending_rule_can_use_a_known_zero_on_the_same_cast(method, symbol):
    from pipeline.transforms.strategy.tests.test_ability_compiler import packet
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
    from pipeline.transforms.strategy.tests.test_wc_cast_assessment import spending_ban
    from pipeline.transforms.strategy.tests.test_wc_participant_contract import STATIC
    from pipeline.transforms.strategy.tests.test_wc_payment_ban import NO_MANA, offer
    from pipeline.transforms.strategy.tests.test_wc_payment_occurrence import HEADER
    from pipeline.transforms.strategy.tests.test_wc_regulate_routes import source

    rule = dict(STATIC, line=1, effects=[effect(regulate=spending_ban())])
    keyword = dict(HEADER, line=2, keyword={'name': method.lower(), 'clause': method})
    graph = deck(
        (
            card('Worker', 'Creature', NO_MANA + '\n' + method, mana_cost='{X}{' + symbol + '}'),
            packet(rule, keywords=[keyword]),
        )
    )
    assert not graph.gaps
    action = cast(subject='0', origin='hand', mana_value=graph.cards[0]['cmc'])
    decisions = [r.bind(graph, action, source(r)) for r in graph.regulations_for(action)]
    (edge,) = [edge for edge, port in graph.native if port.event == 'spell-cast']
    for outer, inner, contribution, expected in (
        (0, None, None, True),
        (None, None, None, None),
        (None, 0, None, True),
        (None, None, 0, True),
        (0, None, 1, False),
        (None, 1, 0, False),
        (None, None, 0, True),
    ):
        choice = action_values(
            graph, edge, actor='a', identity='first', chosen_x=0, payment=replace(TOTAL, mana_spent=inner)
        )
        spell = Observation(
            'spell-cast',
            {'object': '0', 'actor': 'you', 'origin': 'hand'},
            {},
            announcement=choice,
            cast_payment=replace(TOTAL, mana_spent=outer),
        )
        helper = offer(graph, 'helper', ['W'] if method == 'Convoke' else None)
        unit = replace(helper, cast_payment=replace(TOTAL, mana_spent=contribution))
        verdict = assess(graph, action, decisions, spell, [unit], timing=True)
        assert verdict.permitted is expected
        if outer is None and inner is None:
            for field in ('spell', 'caster', 'cast_id'):
                crossed = replace(unit, cast_payment=replace(TOTAL, mana_spent=0, **{field: 'other'}))
                rejected = assess(graph, action, decisions, spell, [crossed], timing=True)
                assert rejected.permitted is False and rejected.route is None
        assert assess(graph, action, decisions, spell, ['W'], timing=True).permitted is False
