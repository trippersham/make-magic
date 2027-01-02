"""Query the same governing source in both directions before any action occurs."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import provision_exile as exile
from pipeline.transforms.strategy import provision_foundry as linked
from pipeline.transforms.strategy import provision_permissions as permissions
from pipeline.transforms.strategy import provision_prices as prices
from pipeline.transforms.strategy.ability_events import PlayResult
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.regulation_discovery import ProvisionRegulation
from pipeline.transforms.strategy.regulations import Regulation
from pipeline.transforms.strategy.tests import test_provision_foundry as foundry
from pipeline.transforms.strategy.tests.test_ability_compiler import ACTION, RESULT, card, packet
from pipeline.transforms.strategy.tests.test_ability_permissions import ALLOW, LINES, SHOW, STATIC, TOP
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_provision_exile import build
from pipeline.transforms.strategy.tests.test_provision_permissions import facts, proposed
from pipeline.transforms.strategy.tests.test_provision_prices import alternative_graph, blitz_graph
from pipeline.transforms.strategy.tests.test_wc_regulate_routes import cast, grant, source


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def test_named_exile_needs_the_actual_selection_and_window():
    graph, original, move = build(immediate=True)
    (route,) = graph.discover_regulations(cast(origin='exile'))
    assert isinstance(route, ProvisionRegulation)
    assert route.verb == 'regulate' and route.edge is original.edge
    assert graph.discover_regulations(source=original.edge) == (route,)
    assert not graph.discover_regulations(cast(origin='hand'))
    foreign, _, other = build(immediate=True)
    with pytest.raises(ValueError):
        foreign.discover_regulations(source=route.edge)
    member = Member(
        'obj',
        'object',
        owner='a',
        zone='library',
        token=False,
        facts={'library_rank': 1},
        resolution={'type_line': 'Creature'},
    )
    request = exile.CastRequest('obj', move, 'a', 'exile', {})

    def check(receipt, resolving: bool | None = True):
        return exile.offers(
            graph,
            route.bound,
            (member,),
            (replace(request, exiled_by=receipt),),
            actor='a',
            during_resolution=resolving,
            same_turn=True,
        )

    assert check(move).possible is True
    assert check(other).possible is False
    assert check(move, None).possible is None
    assert check(move).mana_cost_waived and not check(move).additional_costs_waived


def test_priced_exile_offer_keeps_its_producer_and_separate_activation():
    _, producer, identity, payment, move = foundry.setup()
    _, offer, _, receipt = foundry.offered()
    text = '{T}: Add {U}. ' + producer.rule.clause + '\n{3}{U}{U}, {T}: ' + offer.rule.clause
    graph = deck(
        (card('Reservoir', 'Artifact', text), packet(producer.declaration.model_dump(), offer.declaration.model_dump()))
    )
    assert not graph.gaps
    origin, permission = graph.provisions
    (route,) = graph.discover_regulations(cast(origin='exile'))
    assert isinstance(route, ProvisionRegulation)
    assert route.edge is permission.edge
    assert not graph.discover_regulations(source=origin.edge)
    applied = linked.payment_resolution(
        origin, source=identity, payment=payment, move=move, spell=foundry.stack_spell(), actor='p0'
    )

    def check(holder):
        return linked.cast_offer(
            route.bound, applied, receipt, holder=holder, occurrence='exile-1', activated=True, resolving=True
        )

    assert check('source-occurrence').possible is True
    assert check('other').possible is False
    assert check(None).possible is None
    result = check('source-occurrence')
    assert result.activation_cost.mana == '{3}{U}{U}'
    assert result.mana_cost_waived and not result.additional_costs_waived


def test_land_allowance_and_top_access_do_not_turn_display_into_a_play():
    doc = packet(
        dict(STATIC, effects=[ALLOW], conditions=['on each of your turns']),
        dict(STATIC, line=2, effects=[dict(SHOW, line=2)]),
        dict(STATIC, line=3, effects=[dict(TOP, line=3)], moves_library=True),
    )
    graph = deck((card('Guide', 'Creature', '\n'.join(LINES)), doc))
    assert not graph.gaps
    allowance, top = graph.discover_regulations(proposed('play-land'))
    assert isinstance(allowance.edge.permission, PlayResult)
    assert isinstance(top.edge.permission, PlayResult)
    assert allowance.edge.permission.additional_plays == 1
    assert top.edge.permission.from_top
    for route in (allowance, top):
        assert graph.discover_regulations(source=route.edge) == (route,)
    assert not graph.discover_regulations(cast())
    assert not any(port.event == 'card-played' for _, port in graph.supplies)


def test_independent_grants_and_opponent_ban_survive_in_the_same_query():
    clause = "During your turn, your opponents can't cast spells."
    effect = dict(RESULT, provision={'kind': 'cast-prohibition', 'clause': clause, 'during': 'controller-turn'})
    ban = card('Constraint', 'Creature', clause), packet(dict(ACTION, kind='static', modifies=None, effects=[effect]))
    for names in [('A', 'B'), ('B',), ('B', 'A')]:
        graph = deck(*(grant(name) for name in names), ban)
        assert not graph.gaps
        action = cast()
        routes = graph.discover_regulations(action)
        assert sorted(r.edge.oracle_id or '' for r in routes) == sorted((*names, 'Constraint'))
        for route in routes:
            assert graph.discover_regulations(source=route.edge) == (route,)
            if route.edge.oracle_id in names:
                assert isinstance(route, Regulation)
                assert route.bind(graph, action, source(route)).permits(prior=0) is True
                continue
            assert isinstance(route, ProvisionRegulation)
            evidence = facts(position=route.edge.position, controller='p1', opponents=('a',))
            proposal = proposed(actor=action.actor, subject=action.subject)
            assert permissions.evaluate(route.bound, proposal, evidence).applies is True
            assert permissions.evaluate(route.bound, proposal, replace(evidence, turn_player=None)).applies is None
            assert permissions.evaluate(route.bound, proposal, replace(evidence, turn_player='a')).applies is False
        assert not any(port.event == 'spell-cast' and port.origin == 'graveyard' for _, port in graph.supplies)


def test_alternative_payment_does_not_remove_the_ordinary_cast(monkeypatch):
    graph = alternative_graph(monkeypatch)
    assert not graph.gaps
    (route,) = graph.discover_regulations(cast(origin='hand'))
    assert isinstance(route, ProvisionRegulation)
    action = prices.PriceAction(route.edge.source_id, 'obj', 'a', 'a', 'alternative', turn_player='b')
    quote = prices.quote(route.bound, action)
    assert quote.possible is True and quote.cost and quote.cost.exile_count == 1
    assert prices.quote(route.bound, replace(action, turn_player='a')).possible is False
    assert any(port.event == 'spell-cast' and port.origin == 'hand' for _, port in graph.supplies)


def test_granted_price_and_native_discount_are_independent(monkeypatch):
    graph = blitz_graph(monkeypatch)
    assert not graph.gaps
    routes = graph.discover_regulations(cast(origin='hand'))
    assert len(routes) == 2
    base = next(
        r for r in routes if isinstance(r, ProvisionRegulation) and isinstance(r.bound.rule, prices.GrantedKeywordPrice)
    )
    discount = next(
        r
        for r in routes
        if isinstance(r, ProvisionRegulation) and isinstance(r.bound.rule, prices.GenericPriceReduction)
    )
    action = prices.PriceAction(
        base.edge.source_id,
        'obj',
        'you',
        'you',
        'granted-blitz',
        card={'type_line': 'Creature', 'cmc': 4, 'mana_cost': '{3}{U}'},
    )
    quote = prices.quote(base.bound, action)
    assert quote.possible is True and quote.cost
    native = replace(action, source=discount.edge.source_id, route='native-blitz', base_price=quote.cost)
    assert isinstance(discount.bound.rule, prices.GenericPriceReduction)
    count = prices.PriceCountSnapshot('you', 1, discount.bound.rule.per)
    assert prices.quote(base.bound, replace(action, route='native-blitz')).possible is False
    assert prices.quote(discount.bound, native).possible is None
    result = prices.quote(discount.bound, native, count=count)
    assert result.possible is True and result.cost and result.cost.mana == '{2}{U}'
    with pytest.raises(ValueError):
        prices.quote(discount.bound, action, count=count)


def test_activation_discount_follows_only_the_owning_ability():
    from pipeline.transforms.strategy.regulations import Activate
    from pipeline.transforms.strategy.tests.test_ability_compiler import ACT, DRAW
    from pipeline.transforms.strategy.tests.test_provision_prices import reduction
    from pipeline.transforms.strategy.token_rules import Cost

    rule = reduction()
    action = dict(
        ACT,
        cost=Cost(mana='{3}{R}', discard=True).model_dump(),
        effects=[DRAW, dict(RESULT, provision=rule.model_dump())],
    )
    text = 'Channel — {3}{R}, Discard this card: Draw a card. ' + rule.clause
    graph = deck((card('Channel land', 'Land', text), packet(action)))
    assert not graph.gaps
    (price,) = graph.provisions
    owner = price.edge.source_id
    activation = Activate(kind='activate', actor='a', subject='0', ability=owner, mana_ability=False)
    (route,) = graph.discover_regulations(activation)
    assert isinstance(route, ProvisionRegulation)
    assert not graph.discover_regulations(activation.model_copy(update={'ability': owner._replace(line=2)}))
    assert not graph.discover_regulations(cast())
    proposal = prices.PriceAction(owner, '0', 'a', 'a', 'activation')
    quote = prices.quote(route.bound, proposal, count=prices.PriceCountSnapshot('a', 1, rule.per))
    assert quote.possible is True and quote.cost and quote.cost.mana == '{2}{R}' and quote.cost.discard


def test_attack_restriction_cannot_reach_attacking_entry():
    clause = 'This creature can only attack alone.'
    effect = dict(RESULT, provision={'kind': 'attack-alone', 'clause': clause})
    graph = deck((card('Rider', 'Creature', clause), packet(dict(STATIC, effects=[effect]))))
    assert not graph.gaps
    proposal = proposed('attack', subject='0', declared_attackers=2)
    (route,) = graph.discover_regulations(proposal)
    assert isinstance(route, ProvisionRegulation)
    assert permissions.evaluate(route.bound, proposal, facts(source='0')).applies is True
    assert not graph.discover_regulations(replace(proposal, kind='enter-attacking'))
