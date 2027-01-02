"""Discover the regulation on the cited ability. Supply separate evidence to its consumer."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import provision_exile as exile
from pipeline.transforms.strategy import provision_foundry as linked
from pipeline.transforms.strategy import provision_prices as prices
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.provision_permissions import PermissionFacts, ProposedAction, evaluate
from pipeline.transforms.strategy.regulation_discovery import ProvisionRegulation
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACT,
    HASTE,
    MAKE,
    OBJ,
    RESULT,
    SPIRIT,
    TRIGGER,
    card,
    packet,
    ref,
    trigger,
)
from pipeline.transforms.strategy.tests.test_ability_permissions import STATIC
from pipeline.transforms.strategy.tests.test_combat_entry import payoff, unblocked
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_direct_recovery import CAULDRON
from pipeline.transforms.strategy.tests.test_provision_exile import permission
from pipeline.transforms.strategy.tests.test_provision_foundry import rule_data, stack_spell
from pipeline.transforms.strategy.tests.test_provision_prices import price
from pipeline.transforms.strategy.tests.test_restrictions import LIMIT
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_default_roles import declaration
from pipeline.transforms.strategy.tests.test_wc_regulate_routes import cast, source
from tools import whole_card_observation as obs

CHANDRA = 'Chandra, Dressed to Kill'
FOUNDRY = "Forger's Foundry"
FORCE = 'Force of Negation'
MASTER = 'Master of Cruelties'


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def without(graph, edge):
    return replace(graph, abilities=tuple(a for a in graph.abilities if a is not edge))


def observed(graph, name, line, operation, role):
    """Resolve the exact edge across lookup, removal and a fresh lookup by issuer."""
    assert not graph.gaps
    question = obs.RegulationRef(name, name, line, operation, role)
    result = obs.discover_regulation(graph, question)
    assert result.status == 'compatible'
    (edge,) = result.operations
    assert edge.oracle_id == name and edge.source_id.line == line
    (route,) = graph.discover_regulations(source=edge)
    assert isinstance(route, ProvisionRegulation) and route.edge is edge
    assert (route.operation, route.role) == (operation, role)
    assert obs.discover_regulation(without(graph, edge), question).status == 'missing'
    assert obs.discover_regulation(graph, replace(question, occurrence=2)).status == 'missing'
    assert obs.discover_regulation(graph, question).operations[0] is edge
    return route


def chandra():
    text = (
        '+1: Add {R}. Chandra deals 1 damage to up to one target player or planeswalker.\n'
        "+1: Exile the top card of your library. If it's red, you may cast it this turn.\n"
        '\u22127: Exile the top five cards of your library. You may cast red spells from among them this turn.'
    )
    recipient = named(
        targeting=True,
        count={'kind': 'up-to', 'amount': 1},
        eligible={
            'one_of': {
                'player': {'kind': 'player', 'player': 'either', 'guards': []},
                'permanent': dict(OBJ, fragment='t:planeswalker', zone='battlefield', controller='either'),
            }
        },
    )
    mana = dict(RESULT, event='mana-produced', symbol='R', spell_filter=None, quantity=1, subject=ref('self'))
    damage = dict(RESULT, event='damage-dealt', recipient=ref('chosen'), amount=1, source=ref('self'))
    actions: list[dict] = [dict(ACT, cost=price(loyalty=1).model_dump(), targets=[recipient], effects=[mana, damage])]
    for line, loyalty, count in [(2, 1, 1), (3, -7, 5)]:
        _, offer = permission(spell=line == 3)
        offer['targets'][0]['count']['top'] = count
        move, grant = offer['effects']
        group = 'top_card' if line == 2 else 'five'
        move['result_id'] = grant['provision']['exiled'] = group
        grant['after'] = [ref(group, 'action')]
        actions.append(
            dict(
                ACT,
                line=line,
                cost=price(loyalty=loyalty).model_dump(),
                moves_library=True,
                targets=offer['targets'],
                effects=offer['effects'],
            )
        )
    return card(CHANDRA, 'Legendary Planeswalker — Chandra', text), declaration(*actions)


def foundry():
    deposit = (
        'When you spend this mana to cast an instant or sorcery spell with mana value 3 or less, '
        "you may exile that spell instead of putting it into its owner's graveyard as it resolves."
    )
    offer = (
        'You may cast any number of spells from among cards exiled with this artifact without paying their mana costs.'
    )
    text = f'{{T}}: Add {{U}}. {deposit}\n{{3}}{{U}}{{U}}, {{T}}: {offer} Activate only as a sorcery.'
    mana = dict(
        RESULT, event='mana-produced', result_id='blue', symbol='U', spell_filter=None, quantity=1, subject=ref('self')
    )
    store = dict(RESULT, provision=dict(rule_data(), clause=deposit), after=[ref('blue', 'action')])
    grant = {
        'kind': 'linked-paid-exile-offer',
        'clause': offer,
        'producer': ref('producer', 'action'),
        'exile_group': 'stored',
        'optional': True,
        'window': 'during-resolution',
        'mana_cost': 'waived',
    }
    return card(FOUNDRY, 'Artifact', text), declaration(
        dict(ACT, id='producer', cost=price(tap=True).model_dump(), effects=[mana, store]),
        dict(
            ACT,
            line=2,
            requires=[LIMIT],
            cost=price(tap=True, mana='{3}{U}{U}').model_dump(),
            effects=[dict(RESULT, provision=grant)],
        ),
    )


def force():
    clause = "If it's not your turn, you may exile a blue card from your hand rather than pay this spell's mana cost."
    cost = price(exile_from_hand='c:u', exile_count=1).model_dump()
    payment = {'id': 'pitch', 'line': 1, 'cost': cost, 'optional': True, 'sacrifice_guards': []}
    rule = {'kind': 'alternative-mana-payment', 'clause': clause, 'payment': 'pitch', 'when': 'not-your-turn'}
    effect = dict(RESULT, payment='pitch', provision=rule)
    return card(FORCE, 'Instant', clause), declaration(dict(STATIC, payments=[payment], effects=[effect]))


def test_both_proposals_exclude_only_known_non_exile_origins():
    graph = deck(chandra(), foundry(), force())
    assert not graph.gaps
    all_offers = sorted([(CHANDRA, 2), (CHANDRA, 3), (FOUNDRY, 2), (FORCE, 1)])
    for origin in ('exile', 'hand', None, 'graveyard', 'exile'):
        action = cast(origin=origin)
        proposed = ProposedAction(
            'cast', action.actor, action.subject, source_zone=origin, mana_value=action.mana_value
        )
        expected = all_offers if origin in (None, 'exile') else [(FORCE, 1)]
        for proposal in (action, proposed):
            routes = graph.discover_regulations(proposal)
            assert sorted((r.edge.card, r.edge.line) for r in routes) == expected
            for route in routes:
                assert graph.discover_regulations(proposal, source=route.edge) == (route,)


def test_chandra_exile_receipt_is_independent_of_the_offer():
    graph = deck(chandra())
    first = observed(graph, CHANDRA, 2, 'cast', 'cast-from-exile')
    other = observed(without(graph, first.edge), CHANDRA, 3, 'cast', 'cast-from-exile')
    (move,) = graph.dependencies(first.edge)
    (foreign,) = graph.dependencies(other.edge)
    assert move is not None and foreign is not None
    member = Member(
        'item',
        'object',
        owner='a',
        zone='library',
        token=False,
        facts={'library_rank': 1},
        resolution={'type_line': 'Creature', 'colors': ['R']},
    )
    request = exile.CastRequest('item', move, 'a', 'exile', {'colors': ['R']})

    def check(view, choice=request):
        return exile.offers(
            view, first.bound, (member,), (choice,), actor='a', during_resolution=False, same_turn=True
        ).possible

    assert check(graph) is True
    assert check(graph, replace(request, exiled_by=foreign)) is False
    assert check(graph, replace(request, zone='hand')) is False
    missing = without(graph, move)
    assert observed(missing, CHANDRA, 2, 'cast', 'cast-from-exile').edge is first.edge
    assert check(missing) is None
    assert check(graph) is True
    rebuilt = deck(chandra())
    restored = observed(rebuilt, CHANDRA, 2, 'cast', 'cast-from-exile')
    assert restored.edge is not first.edge
    with pytest.raises(ValueError, match='Unbound regulation source'):
        rebuilt.discover_regulations(source=first.edge)
    (restored_move,) = rebuilt.dependencies(restored.edge)
    assert restored_move is not None
    for supplier, expected in [(move, False), (restored_move, True)]:
        offer = exile.offers(
            rebuilt,
            restored.bound,
            (member,),
            (replace(request, exiled_by=supplier),),
            actor='a',
            during_resolution=False,
            same_turn=True,
        )
        assert offer.possible is expected


def test_foundry_needs_the_linked_holder_and_its_own_activation():
    graph = deck(foundry())
    route = observed(graph, FOUNDRY, 2, 'cast', 'linked-paid-exile-offer')
    producer, _ = graph.provisions
    assert not graph.discover_regulations(source=producer.edge)
    identity = linked.ProductionIdentity('holder', 'activation', 'blue', 0)
    payment = linked.CastPayment(identity, 'spell-1', 'p0', True, 'casting', 'payment')
    move = linked.ResolutionMove(
        spell='spell-1',
        owner='p0',
        destination_owner='p0',
        origin='stack',
        destination='graveyard',
        is_card=True,
        cause='resolution',
        trigger_resolved=True,
        choose_exile=True,
        exile_occurrence='first',
    )
    applied = linked.payment_resolution(
        producer, source=identity, payment=payment, move=move, spell=stack_spell(), actor='p0'
    )
    receipt = linked.LinkedExile('spell-1', 'holder', 'stored', 'first', 'exile')
    for holder, expected in [('holder', True), ('other', False), (None, None), ('holder', True)]:
        offer = linked.cast_offer(
            route.bound, applied, receipt, holder=holder, occurrence='first', activated=True, resolving=True
        )
        assert offer.possible is expected
        assert offer.activation_cost.mana == '{3}{U}{U}' and offer.activation_cost.tap
        assert offer.mana_cost_waived and not offer.additional_costs_waived


def test_force_price_needs_its_own_turn_evidence():
    graph = deck(force())
    route = observed(graph, FORCE, 1, 'cast', 'alternative-mana-payment')
    question = obs.RegulationRef(FORCE, FORCE, 1, 'cast', 'alternative-mana-payment')
    assert obs.discover_regulation(graph, replace(question, operation='activate')).status == 'invalid'
    duplicate = replace(graph, abilities=(*graph.abilities, route.edge))
    assert obs.discover_regulation(duplicate, question).status == 'invalid'
    assert obs.discover_regulation(graph, question, price=obs.Ref(FORCE, FORCE, 1, 'card-exiled')).status == 'invalid'
    assert obs.discover_regulation(graph, replace(question, clause='different')).status == 'missing'
    assert obs.discover_regulation(graph, replace(question, role='cast-from-exile')).status == 'missing'
    assert obs.regulation_eligibility(graph, question, cast(origin='hand'), source(route)).status == 'unsupported'
    assert route.edge.payment_id is not None
    assert any(
        p.payment_id == route.edge.payment_id and p.source_id == route.edge.source_id for p in graph.payment_components
    )
    for turn, expected in [('b', True), ('a', False), (None, None), ('b', True)]:
        action = prices.PriceAction(route.edge.source_id, 'spell', 'a', 'a', 'alternative', turn_player=turn)
        quote = prices.quote(route.bound, action)
        assert quote.possible is expected
        if expected:
            assert quote.cost and quote.cost.exile_from_hand == 'c:u' and quote.cost.exile_count == 1


def test_master_keeps_attack_and_damage_assignment_separate():
    alone = 'This creature can only attack alone.'
    skip = 'This creature assigns no combat damage this combat.'
    text = (
        alone
        + "\nWhenever this creature attacks a player and isn't blocked, that player's life total becomes 1. "
        + skip
    )
    attack = dict(RESULT, provision={'kind': 'attack-alone', 'clause': alone})
    assignment = dict(
        RESULT, provision={'kind': 'combat-assignment-prohibition', 'clause': skip, 'until': 'end-of-combat'}
    )
    action = payoff()
    action['line'] = 2
    action['effects'].append(assignment)
    graph = deck((card(MASTER, 'Creature — Demon', text), declaration(dict(STATIC, effects=[attack]), action)))
    restriction = observed(graph, MASTER, 1, 'attack', 'attack-alone')
    suppression = observed(
        without(graph, restriction.edge), MASTER, 2, 'assign-combat-damage', 'combat-assignment-prohibition'
    )
    facts = PermissionFacts(0, '0', 'you', result_eligible=True, applies=True, resolved=True)
    proposal = ProposedAction('attack', 'you', '0', declared_attackers=2)
    assert graph.discover_regulations(proposal) == (restriction,)
    assert not graph.discover_regulations(replace(proposal, kind='enter-attacking'))
    for count, expected in [(2, True), (1, False), (None, None), (2, True)]:
        assert evaluate(restriction.bound, replace(proposal, declared_attackers=count), facts).applies is expected
    damage = ProposedAction('assign-combat-damage', 'you', '0', combat='combat-a')
    assert graph.discover_regulations(damage) == (suppression,)
    heard = replace(unblocked(object='0'), objects={'0': {'type_line': 'Creature — Demon'}})
    for evidence, expected in [
        (heard, True),
        (replace(heard, facts=dict(heard.facts, occurrence='extra')), False),
        (None, None),
        (heard, True),
    ]:
        assert evaluate(suppression.bound, damage, replace(facts, trigger=evidence)).applies is expected


def test_saga_block_ban_needs_selection_and_continuous_control():
    name = 'There and Back Again'
    clause = "Up to one target creature can't block for as long as you control this Saga."
    rule = {
        'kind': 'blocking-prohibition',
        'clause': clause,
        'subject': ref('chosen'),
        'until': 'uninterrupted-control',
    }
    target = named(targeting=True, count={'kind': 'up-to', 'amount': 1})
    chapter = dict(
        TRIGGER,
        triggers=[trigger('counter-placed', subject='self', actor='either')],
        targets=[target],
        effects=[dict(RESULT, provision=rule)],
    )
    graph = deck((card(name, 'Enchantment — Saga', 'I — ' + clause), declaration(chapter)))
    route = observed(graph, name, 1, 'block', 'blocking-prohibition')
    proposal = ProposedAction('block', 'b', 'one')
    for chosen, control, expected in [
        ('one', True, True),
        ('two', True, False),
        ('one', False, False),
        ('one', None, None),
        ('one', True, True),
    ]:
        witness = PermissionFacts(0, '0', 'a', resolved=True, result_eligible=True, uninterrupted_control=control)
        assert evaluate(route.bound, proposal, witness, assignments={'chosen': (chosen,)}).applies is expected


def test_cauldron_activation_keeps_the_proposed_controller():
    clause = CAULDRON['oracle_text'].splitlines()[0]
    rule = {'kind': 'activation-mana-any-color', 'clause': clause, 'source_types': ['creature']}
    owner = card(CAULDRON['name'], CAULDRON['type_line'], clause)
    graph = deck((owner, declaration(dict(STATIC, effects=[dict(RESULT, provision=rule)]))))
    route = observed(graph, owner['name'], 1, 'activate', 'activation-mana-any-color')
    proposal = ProposedAction('activate', 'a', 'one', source_types=('creature',), source_zone='battlefield')
    facts = PermissionFacts(0, '0', 'a', result_eligible=True, applies=True)
    assert not graph.discover_regulations(cast())
    for controller, expected in [('a', True), ('b', False), (None, None), ('a', True)]:
        assert evaluate(route.bound, replace(proposal, source_controller=controller), facts).applies is expected


def test_reductions_stay_with_their_own_operation_and_price():
    henzie = 'Henzie "Toolbox" Torre'
    sokenzan = 'Sokenzan, Crucible of Defiance'
    start = 'The blitz cost is equal to its mana cost.'
    discount = (
        "Blitz costs you pay cost {1} less for each time you've cast your commander from the command zone this game."
    )
    text = 'Each creature spell you cast with mana value 4 or greater has blitz. ' + start + '\n' + discount
    spell = {'kind': 'spell', 'fragment': 't:creature mv>=4', 'guards': [], 'controller': 'you', 'zone': 'stack'}
    grant = dict(
        RESULT,
        event='ability-granted',
        result_id='grant',
        subject=spell,
        granted_keyword='blitz',
        grant_amount=None,
        granted_ability=None,
        inherit=None,
        until=None,
    )
    base = {'kind': 'granted-keyword-price', 'clause': start, 'grant': ref('grant'), 'basis': 'spell-mana-cost'}
    history = {'kind': 'commander-casts', 'player': 'you', 'origin': 'command', 'period': 'game'}
    blitz = {'kind': 'generic-price-reduction', 'clause': discount, 'scope': 'blitz', 'per': history}
    issuer = declaration(
        dict(STATIC, effects=[grant, dict(RESULT, provision=base)]),
        dict(STATIC, line=2, effects=[dict(RESULT, provision=blitz)]),
    )
    less = 'This ability costs {1} less to activate for each legendary creature you control.'
    channel = (
        'Channel — {3}{R}, Discard this card: Create two 1/1 colorless Spirit creature tokens. '
        'They gain haste until end of turn. '
    )
    eligible = dict(OBJ, fragment='t:legendary t:creature', controller='you', zone='battlefield')
    count = {'kind': 'controlled-objects', 'eligible': eligible}
    reduction = {'kind': 'generic-price-reduction', 'clause': less, 'scope': 'activation', 'per': count}
    ability = dict(
        ACT,
        cost=price(mana='{3}{R}', discard=True).model_dump(),
        effects=[MAKE, HASTE, dict(RESULT, provision=reduction)],
    )
    document = packet(*declaration(ability).abilities, tokens=[{'definition': 'spirit', 'token': SPIRIT}])
    graph = deck(
        (card(henzie, 'Legendary Creature — Devil Rogue', text), issuer),
        (card(sokenzan, 'Legendary Land', channel + less), document),
    )
    granted = observed(graph, henzie, 1, 'cast', 'granted-keyword-price')
    independent = without(graph, granted.edge)
    native = observed(independent, henzie, 2, 'cast', 'generic-price-reduction')
    activation = observed(independent, sokenzan, 1, 'activate', 'generic-price-reduction')
    assert independent.discover_regulations(cast(origin='hand')) == (native,)
    assert independent.discover_regulations(ProposedAction('activate', 'a', '1')) == (activation,)
    assert (
        obs.discover_regulation(
            graph, obs.RegulationRef(sokenzan, sokenzan, 1, 'cast', 'generic-price-reduction')
        ).status
        == 'missing'
    )
    assert (
        obs.discover_regulation(
            graph, obs.RegulationRef(henzie, henzie, 2, 'activate', 'generic-price-reduction')
        ).status
        == 'missing'
    )


def test_printed_flash_and_an_alternative_price_have_distinct_roles():
    from pipeline.transforms.strategy.tests.test_wc_flash import printed

    mage = 'Snapcaster Mage'
    graph = deck(printed(mage, 'Creature — Human Wizard'), force())
    assert not graph.gaps
    (flash,) = graph.regulations
    alternative = observed(graph, FORCE, 1, 'cast', 'alternative-mana-payment')
    for route, name, role in [(flash, mage, 'allow-timing'), (alternative, FORCE, 'alternative-mana-payment')]:
        assert (route.operation, route.role) == ('cast', role)
        question = obs.RegulationRef(name, name, 1, 'cast', role)
        assert obs.discover_regulation(graph, question).operations[0] is route.edge
        assert obs.discover_regulation(without(graph, route.edge), question).status == 'missing'


def test_chandra_red_spell_must_match_the_positioned_exile():
    bolt = card('Lightning Bolt', 'Instant', colors=['R'])
    graph = deck(chandra(), (bolt, packet()))
    route = observed(graph, CHANDRA, 3, 'cast', 'cast-from-exile')
    (move,) = graph.dependencies(route.edge)
    assert move is not None
    group = tuple(
        Member(f'item-{i}', 'object', owner='a', zone='library', token=False, facts={'library_rank': i})
        for i in range(1, 6)
    )
    for position, snapshot, spell_id, expected in [
        (1, None, bolt['oracle_id'], True),
        (1, None, 'another', False),
        (1, {'oracle_id': 'another'}, 'another', False),
        (None, None, bolt['oracle_id'], None),
    ]:
        selected = replace(group[0], position=position, resolution=snapshot)
        request = exile.CastRequest('item-1', move, 'a', 'exile', {'oracle_id': spell_id, 'colors': ['R']})
        offer = exile.offers(
            graph, route.bound, (selected, *group[1:]), (request,), actor='a', during_resolution=False, same_turn=True
        )
        assert offer.possible is expected
