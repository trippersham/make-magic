"""Price semantics tested with actual owning declarations, without author inference."""

from typing import Literal

import pytest

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy import ability_participants as p
from pipeline.transforms.strategy.ability_migration import cost_declaration
from pipeline.transforms.strategy.tests.test_ability_compiler import ACT, ACTION, RESULT, ref
from pipeline.transforms.strategy.token_rules import Cost


def price(**fields):
    """Supply the same native costs to either author through the explicit converter."""
    return ac.Cost.model_validate(cost_declaration(Cost(**fields).model_dump()))


def api():
    from pipeline.transforms.strategy import provision_prices

    return provision_prices


def ability(rule, kind='static', *, cost=None, payments=None, effects=None):
    model = ac.ActivatedAbility if kind == 'activated' else ac.StaticAbility
    common = dict(
        ACTION,
        kind=kind,
        moves_library=False,
        payments=payments or [],
        effects=effects
        or [
            dict(
                RESULT,
                provision=rule.model_dump(),
                payment=rule.payment if isinstance(rule, api().AlternativeManaPayment) else None,
            )
        ],
    )
    if kind == 'activated':
        assert cost is not None
        common.update(targets=[], sacrifice_guards=[], cost=cost.model_dump())
    else:
        common['modifies'] = None
    return model.model_validate(common)


def reduction(scope: Literal['activation', 'blitz'] = 'activation'):
    m = api()
    per = (
        m.ControlledPriceCount(
            kind='controlled-objects',
            eligible=p.Object.model_validate(
                {
                    'kind': 'object',
                    'fragment': 't:legendary t:creature',
                    'guards': [],
                    'zone': 'battlefield',
                    'destination': None,
                    'token': None,
                    'snapshot': 'objects',
                    'controller': 'you',
                }
            ),
        )
        if scope == 'activation'
        else m.CommanderPriceCount(kind='commander-casts', player='you', origin='command', period='game')
    )
    return m.GenericPriceReduction(kind='generic-price-reduction', clause='costs {1} less', scope=scope, per=per)


def test_generic_reduction_retains_red_and_discard_and_floors_at_zero():
    m = api()
    rule = reduction()
    declaration = ability(rule, 'activated', cost=price(mana='{3}{R}', discard=True))
    assert isinstance(declaration, ac.ActivatedAbility)
    m.validate(rule, declaration, 0, ('costs {1} less',))
    for amount, want in [(0, '{3}{R}'), (1, '{2}{R}'), (3, '{R}'), (8, '{R}')]:
        receipt = m.reduce_price(declaration.cost, amount)
        assert receipt is not None
        assert receipt.mana == want
        assert receipt.discard is True
    assert m.reduce_price(declaration.cost, None) is None
    with pytest.raises(ValueError):
        m.reduce_price(declaration.cost, True)


def test_alternative_links_only_existing_optional_payment():
    m = api()
    rule = m.AlternativeManaPayment(
        kind='alternative-mana-payment', clause='rather than pay', payment='pitch', when='not-your-turn'
    )
    payment = {
        'id': 'pitch',
        'line': 1,
        'cost': price(exile_from_hand='c:u', exile_count=1).model_dump(),
        'optional': True,
        'sacrifice_guards': [],
    }
    owning = ability(rule, payments=[payment])
    m.validate(rule, owning, 0, ('rather than pay',))
    assert m.alternative_eligible(rule, payer='p0', turn_player='p1') is True
    assert m.alternative_eligible(rule, payer='p0', turn_player='p0') is False
    assert m.alternative_eligible(rule, payer='p0', turn_player=None) is None
    with pytest.raises(ValueError):
        m.validate(rule, ability(rule), 0, ('rather than pay',))
    payment['optional'] = False
    with pytest.raises(ValueError):
        m.validate(rule, ability(rule, payments=[payment]), 0, ('rather than pay',))


def test_blitz_discount_has_no_mana_value_threshold_and_no_ordinary_route():
    m = api()
    rule = reduction('blitz')
    owning = ability(rule)
    m.validate(rule, owning, 0, ('costs {1} less',))
    for route, want in [('native-blitz', True), ('granted-blitz', True), ('mana', False), ('other-alternative', False)]:
        assert m.discount_eligible(rule, route=route, payer='p0', controller='p0') is want
    assert m.discount_eligible(rule, route='native-blitz', payer='p1', controller='p0') is False
    assert m.discount_eligible(rule, route='native-blitz', payer=None, controller='p0') is None


def test_granted_price_requires_the_same_earlier_blitz_grant():
    m = api()
    rule = m.GrantedKeywordPrice(
        kind='granted-keyword-price',
        clause='equal to its mana cost',
        grant=p.DirectRef.model_validate(ref('grant')),
        basis='spell-mana-cost',
    )
    grant = dict(
        RESULT,
        event='ability-granted',
        subject={'kind': 'spell', 'fragment': 't:creature mv>=4', 'guards': [], 'controller': 'you', 'zone': 'stack'},
        granted_keyword='blitz',
        grant_amount=None,
        granted_ability=None,
        inherit=None,
        until=None,
        result_id='grant',
    )
    owning = ability(rule, effects=[grant, dict(RESULT, unavailable='price placeholder')])
    m.validate(rule, owning, 1, ('equal to its mana cost',))
    for index in (0, 2, -1):
        with pytest.raises(ValueError):
            m.validate(rule, owning, index, ('equal to its mana cost',))
    grant['granted_keyword'] = 'haste'
    with pytest.raises(ValueError):
        m.validate(
            rule,
            ability(rule, effects=[grant, dict(RESULT, unavailable='price placeholder')]),
            1,
            ('equal to its mana cost',),
        )


def test_modifiers_reject_cross_scope_and_unsupported_counts():
    m = api()
    rule = reduction()
    with pytest.raises(ValueError):
        m.validate(rule, ability(rule), 0, ('costs {1} less',))
    with pytest.raises(ValueError):
        m.reduce_price(price(mana='{3}{R}'), -1)
    cost = price(mana='{X}{3}{R}')
    reduced = m.reduce_price(cost, 2)
    assert reduced is not None and reduced.mana == '{1}{X}{R}'


def test_bound_quote_keeps_the_exact_source_and_activation_price(monkeypatch):
    from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, card, packet
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

    m = api()
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    rule = reduction()
    source = card(
        'Channel land',
        'Legendary Land',
        'Channel — {3}{R}, Discard this card: Draw a card. '
        'This ability costs {1} less to activate for each legendary creature you control.',
    )
    effect = dict(RESULT, provision=rule.model_dump())
    graph = deck(
        (source, packet(dict(ACT, cost=price(mana='{3}{R}', discard=True).model_dump(), effects=[DRAW, effect])))
    )
    assert not graph.gaps, graph.gaps
    (bound,) = graph.provisions
    request = m.PriceAction(
        source=bound.edge.source_id, identity='land-1', actor='p0', controller='p0', route='activation'
    )
    count = m.PriceCountSnapshot(player='p0', amount=1, per=rule.per)
    result = m.quote(bound, request, count=count)
    assert result.possible is True
    assert result.cost is not None
    assert result.cost.mana == '{2}{R}' and result.cost.discard is True
    assert result.bound is bound
    assert m.quote(bound, request).possible is None
    bad = m.PriceAction(
        source=bound.edge.source_id._replace(position=4),
        identity='land-1',
        actor='p0',
        controller='p0',
        route='activation',
    )
    with pytest.raises(ValueError):
        m.quote(bound, bad, count=count)


def alternative_graph(monkeypatch, *, payment_name='pitch', optional=True):
    from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, SPELL, card, packet
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    rule = api().AlternativeManaPayment(
        kind='alternative-mana-payment',
        clause="rather than pay this spell's mana cost",
        payment='pitch',
        when='not-your-turn',
    )
    paid = {
        'id': 'pitch',
        'line': 1,
        'cost': price(exile_from_hand='c:u', exile_count=1).model_dump(),
        'optional': optional,
        'sacrifice_guards': [],
    }
    action = dict(
        ACTION,
        kind='static',
        modifies=None,
        moves_library=False,
        payments=[paid],
        effects=[dict(RESULT, payment=payment_name, provision=rule.model_dump())],
    )
    source = card(
        'Alternative example',
        'Instant',
        "If it's not your turn, you may exile a blue card from your hand "
        "rather than pay this spell's mana cost.\nDraw a card.",
    )
    return deck((source, packet(action, dict(SPELL, line=2, effects=[dict(DRAW, line=2)]))))


def test_bound_alternative_retains_payment_and_does_not_prohibit_normal_cast(monkeypatch):
    from dataclasses import replace

    m = api()
    graph = alternative_graph(monkeypatch)
    assert not graph.gaps, graph.gaps
    (bound,) = graph.provisions
    action = m.PriceAction(bound.edge.source_id, 'spell-1', 'p0', 'p0', 'alternative', turn_player='p1')
    with pytest.raises(ValueError):
        m.quote(replace(bound, rule=bound.rule.model_copy()), action)
    result = m.quote(bound, action)
    assert result.possible is True
    assert result.cost is not None
    assert result.cost.exile_count == 1 and result.cost.exile_from_hand == 'c:u'
    assert result.bound.edge.cost is not None
    assert result.bound.edge.cost.exile_from_hand == 'c:u'
    assert m.quote(bound, replace(action, turn_player='p0')).possible is False
    assert m.quote(bound, replace(action, turn_player=None)).possible is None
    assert m.quote(bound, replace(action, actor='p1')).possible is False
    assert m.quote(bound, replace(action, route='mana')).possible is False
    assert any(edge.output and edge.output.event == 'draw-a-card' for edge in graph.abilities)
    added = price(life=2)
    assert m.quote(bound, replace(action, additional=(added,))).mandatory == (added,)


@pytest.mark.parametrize('payment_name,optional', [('missing', True), ('pitch', False), (None, True)])
def test_compiler_rejects_an_alternative_with_the_wrong_payment(monkeypatch, payment_name, optional):
    graph = alternative_graph(monkeypatch, payment_name=payment_name, optional=optional)
    assert graph.gaps
    assert not graph.provisions


def test_generic_discount_preserves_non_generic_symbols_and_other_prices():
    m = api()
    base = price(mana='{3}{2/W}{U/P}{S}{C}{X}', tap=True, life=2)
    result = m.reduce_price(base, 99)
    assert result is not None
    assert result.mana == '{2/W}{U/P}{S}{C}{X}'
    assert result.tap is True and result.life == 2
    zero = price(mana='{2}')
    reduced = m.reduce_price(zero, 3)
    assert reduced is not None and reduced.mana == '{0}'


def blitz_graph(monkeypatch, controller='you'):
    from pipeline.transforms.strategy.tests.test_ability_compiler import card, packet
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    m = api()
    grant = dict(
        RESULT,
        event='ability-granted',
        result_id='grant',
        subject={
            'kind': 'spell',
            'fragment': 't:creature mv>=4',
            'guards': [],
            'controller': controller,
            'zone': 'stack',
        },
        granted_keyword='blitz',
        grant_amount=None,
        granted_ability=None,
        inherit=None,
        until=None,
    )
    price = m.GrantedKeywordPrice(
        kind='granted-keyword-price',
        clause='The blitz cost is equal to its mana cost.',
        grant=p.DirectRef.model_validate(ref('grant')),
        basis='spell-mana-cost',
    )
    discount = reduction('blitz').model_copy(update={'clause': 'Blitz costs you pay cost {1} less'})
    caster = 'you cast' if controller == 'you' else 'opponents cast'
    source = card(
        'Blitz example',
        'Creature — Devil',
        f'Each creature spell {caster} with mana value 4 or greater has blitz. '
        'The blitz cost is equal to its mana cost.\n'
        "Blitz costs you pay cost {1} less for each time you've cast your commander from the command zone this game.",
    )
    first = dict(
        ACTION,
        kind='static',
        modifies=None,
        moves_library=False,
        effects=[grant, dict(RESULT, provision=price.model_dump())],
    )
    second = dict(
        ACTION,
        kind='static',
        modifies=None,
        moves_library=False,
        line=2,
        effects=[dict(RESULT, provision=discount.model_dump())],
    )
    return deck((source, packet(first, second)))


def test_bound_blitz_prices_use_each_spell_and_discount_native_blitz_below_threshold(monkeypatch):
    from dataclasses import replace

    m = api()
    graph = blitz_graph(monkeypatch)
    assert not graph.gaps, graph.gaps
    grant = next(bound for bound in graph.provisions if isinstance(bound.rule, m.GrantedKeywordPrice))
    discount = next(bound for bound in graph.provisions if isinstance(bound.rule, m.GenericPriceReduction))
    action = m.PriceAction(
        grant.edge.source_id,
        'spell-1',
        'p0',
        'p0',
        'granted-blitz',
        card={'type_line': 'Creature — Bird', 'cmc': 5, 'mana_cost': '{3}{U}{U}'},
    )
    receipt = m.quote(grant, action)
    assert receipt.cost is not None
    assert receipt.possible is True and receipt.cost.mana == '{3}{U}{U}'
    assert (
        m.quote(grant, replace(action, card={'type_line': 'Creature — Bird', 'cmc': 3, 'mana_cost': '{2}{U}'})).possible
        is False
    )
    assert (
        m.quote(grant, replace(action, card={'type_line': 'Instant', 'cmc': 5, 'mana_cost': '{4}{U}'})).possible
        is False
    )
    assert m.quote(grant, replace(action, card={'type_line': 'Creature — Bird', 'cmc': 5})).possible is None
    base = price(mana='{2}{R}')
    native = m.PriceAction(discount.edge.source_id, 'native-1', 'p0', 'p0', 'native-blitz', base_price=base)
    discount_rule = discount.rule
    assert isinstance(discount_rule, m.GenericPriceReduction)
    count = m.PriceCountSnapshot('p0', 1, discount_rule.per)
    discounted = m.quote(discount, native, count=count)
    assert discounted.cost is not None and discounted.cost.mana == '{1}{R}'
    assert m.quote(discount, replace(native, route='granted-blitz'), count=count).possible is True
    assert m.quote(discount, replace(native, route='mana'), count=count).possible is False
    assert m.quote(discount, replace(native, route='other-alternative'), count=count).possible is False
    assert m.quote(discount, native).possible is None
    assert (
        m.quote(
            discount,
            replace(native, actor='either', controller='either'),
            count=m.PriceCountSnapshot('either', 1, discount_rule.per),
        ).possible
        is None
    )
    for metadata in ({'position': 9}, {'line': 9}):
        with pytest.raises(ValueError):
            m.quote(replace(discount, **metadata), native, count=count)


def test_granted_price_honors_the_grant_controller_selector(monkeypatch):
    from dataclasses import replace

    m = api()
    graph = blitz_graph(monkeypatch, controller='opponent')
    grant = next(bound for bound in graph.provisions if isinstance(bound.rule, m.GrantedKeywordPrice))
    action = m.PriceAction(
        grant.edge.source_id,
        'spell-1',
        'p0',
        'p0',
        'granted-blitz',
        card={'type_line': 'Creature — Bird', 'cmc': 5, 'mana_cost': '{3}{U}{U}'},
    )
    assert m.quote(grant, action).possible is False
    assert m.quote(grant, replace(action, actor='p1')).possible is True
