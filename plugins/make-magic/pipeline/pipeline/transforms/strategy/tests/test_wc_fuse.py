"""One native split spell. CR 702.102, 709.3, 115.3 and 608.2b."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.event_evidence import CastPaymentTotal
from pipeline.transforms.strategy.fuse_rules import split_spell
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.keyword_rules import KeywordUse
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.regulations import Cast
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    BASE,
    OBJ,
    RESULT,
    SPELL,
    archived_packet,
    card,
    packet,
    ref,
    watcher,
)
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_regulate_routes import issuer
from pipeline.transforms.strategy.tests.test_wc_regulate_routes import source as active_source

BOTH = ('Left', 'Right')
DESTROY = 'permanent-destroyed'
LEFT = Member('relic', 'object', 1, controller='Ben', zone='battlefield')
RIGHT = Member('aura', 'object', 2, controller='Ada', zone='battlefield')
PAIR = {(1, 'first'): LEFT, (3, 'second'): RIGHT}
PAID = CastPaymentTotal('cast-1', '0', 'Ada', 3)


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def source(
    choice=BOTH, *, types=('artifact', 'enchantment'), costs=('{1}{R}', '{W}'), omit=(), names=('first', 'second')
):
    faces, spells, keywords = [], [], []
    for line, name, kind, price, slot in zip((1, 3), BOTH, types, costs, names, strict=True):
        faces.append(
            {
                'name': name,
                'type_line': 'Instant',
                'mana_cost': price,
                'oracle_text': f'Destroy target {kind}.\nFuse (Reminder.)',
            }
        )
        target = named(
            slot, targeting=True, eligible=dict(OBJ, controller='either', zone='battlefield', fragment='t:' + kind)
        )
        result = dict(RESULT, event=DESTROY, subject=ref(slot), optional=False)
        spells.append(dict(SPELL, line=line, targets=[target], effects=[result]))
        if line + 1 not in omit:
            keywords.append(dict(BASE, line=line + 1, keyword=KeywordUse(name='fuse', clause='Fuse').model_dump()))
    split = card('Left // Right', 'Instant // Instant', layout='split', card_faces=faces, selected_face=choice)
    # Source order, not response order, determines resolution.
    return split, archived_packet(*reversed(spells), keywords=keywords[::-1])


def build(choice=BOTH, **kwargs):
    return deck(
        source(choice, **kwargs),
        (card('Relic', 'Artifact Creature'), packet()),
        (card('Aura', 'Enchantment — Aura'), packet()),
        (card('Dual', 'Artifact Enchantment'), packet()),
    )


def test_each_citation_survives_but_only_one_cast_reaches_the_listener():
    graph = deck(source(), watcher('spell-cast'))
    assert not graph.gaps
    props = graph.traverse().with_property('fuse', position=0)
    assert sorted((e.line, e.keyword_rule, e.source_clause) for e in props) == [
        (2, 'fuse', 'Fuse'),
        (4, 'fuse', 'Fuse'),
    ]
    assert sorted(e.line for e in graph.select(Selector(0, 'became-target'))) == [1, 3]
    assert sorted(e.line for e in graph.select(Selector(0, DESTROY))) == [1, 3]
    assert [(p.source.position, p.source.line) for p in graph.traverse().paths if p.source.position == 0] == [(0, 0)]


@pytest.mark.parametrize('choice, line, price', [('Left', 1, '{1}{R}'), ('Right', 3, '{W}')])
def test_single_half_uses_only_its_own_lines_and_price(choice, line, price):
    graph = build(choice)
    assert not graph.gaps
    assert graph.sources[0].lines == (line, line + 1)
    assert [e.line for e in graph.select(Selector(0, DESTROY))] == [line]
    assert graph.cards[0]['mana_cost'] == price
    assert graph.cards[0]['cmc'] == (2 if line == 1 else 1)


def action(value=3, **kwargs):
    return Cast.model_validate(
        {
            'kind': 'cast',
            'subject': '0',
            'actor': 'Ada',
            'origin': 'hand',
            'origin_player': 'Ada',
            'mana_value': value,
            'permanent_spell': False,
        }
        | kwargs
    )


def check(
    spell, *, proposal=None, targets=PAIR, current=None, payment: CastPaymentTotal | None = PAID, price=None, **changes
):
    options = {
        'identity': 'cast-1',
        'targets': targets,
        'current': {'relic': LEFT, 'aura': RIGHT} if current is None else current,
        'payment': (price or spell.price, payment) if payment else None,
        'ordinary': True,
        'timing': True,
        'countered': False,
    }
    return spell.bind(proposal or action(), **(options | changes))


@pytest.fixture
def fused():
    return split_spell(build(), 0)


def hits(outcome):
    return [(edge.line, member.identity) for edge, member in outcome.results]


def test_one_hand_route_owns_both_prices_and_has_two_citations(fused):
    assert fused.costs == ('{1}{R}', '{W}')
    assert fused.price.base_mana == '{1}{R}{W}' and fused.price.total_mana == 3
    assert not fused.price.additional
    assert [e.line for e in fused.effects] == [1, 3]
    assert fused.graph.discover_regulations(action()) == (fused,)
    for prop in fused.citations:
        assert fused.graph.discover_regulations(source=prop) == (fused,)
    assert not fused.graph.discover_regulations(action(subject='1'))
    assert check(fused).permitted is True
    assert check(fused, timing=False).permitted is False
    assert check(fused, ordinary=False).permitted is False
    for wrong in (
        action(origin='exile'),
        action(origin='graveyard'),
        action(origin_player='Ben'),
        action(subject='1'),
        action(value=2),
        action(permanent_spell=True),
    ):
        assert check(fused, proposal=wrong).permitted is False
    for missing in (action(origin=None), action(origin_player=None)):
        assert check(fused, proposal=missing).permitted is None
    assert hits(check(fused)) == [(1, 'relic'), (3, 'aura')]


def test_exact_cast_price_and_actor_before_results(fused):
    for change in ({'mana_spent': 2}, {'spell': '1'}, {'cast_id': 'cast-2'}, {'caster': 'Ben'}):
        failed = check(fused, payment=replace(PAID, **change))
        assert failed.permitted is False and not failed.results
    assert check(fused, price=fused.price.model_copy(update={'base_mana': '{1}{R}{R}'})).permitted is False
    assert check(fused, payment=None).permitted is None
    assert check(fused, payment=replace(PAID, mana_spent=None)).permitted is None
    assert check(fused).resolves is True


@pytest.mark.parametrize(
    'choice, line, name, target, mv', [('Left', 1, 'first', LEFT, 2), ('Right', 3, 'second', RIGHT, 1)]
)
def test_independent_exile_permission_allows_exactly_one_half(choice, line, name, target, mv):
    spell = split_spell(build(choice), 0)
    args: dict = {
        'proposal': action(mv, origin='exile', origin_player=None),
        'targets': {(line, name): target},
        'payment': replace(PAID, mana_spent=mv),
    }
    assert hits(check(spell, **args)) == [(line, target.identity)]
    assert check(spell, ordinary=False, **args).permitted is False
    assert check(spell, current={target.identity: None}, **args).resolves is False
    args['targets'] = PAIR
    assert check(spell, **args).permitted is False


def test_all_required_at_announcement_but_one_legal_target_can_resolve(fused):
    assert check(fused, targets={(3, 'second'): RIGHT}).permitted is None
    for wrong in (RIGHT, replace(LEFT, zone='stack'), replace(LEFT, kind='spell'), replace(LEFT, position=2)):
        assert check(fused, targets=PAIR | {(1, 'first'): wrong}).permitted is False
    assert check(fused, targets=PAIR | {(3, 'second'): LEFT}).permitted is False
    assert hits(check(fused, current={'relic': None, 'aura': RIGHT})) == [(3, 'aura')]
    assert hits(check(fused, current={'relic': LEFT, 'aura': replace(RIGHT, zone='exile')})) == [(1, 'relic')]
    lost_type = replace(LEFT, resolution={'type_line': 'Creature'})
    assert hits(check(fused, current={'relic': lost_type, 'aura': RIGHT})) == [(3, 'aura')]
    assert check(fused, current={'relic': None, 'aura': None}).resolves is False
    assert check(fused, current={}).resolves is None
    assert not hits(check(fused, current={'relic': replace(LEFT, identity='decoy'), 'aura': None}))
    assert not hits(check(fused, current={'relic': replace(LEFT, position=3), 'aura': None}))
    assert hits(check(fused)) == [(1, 'relic'), (3, 'aura')]


def test_counter_stops_both_but_does_not_undo_cast(fused):
    outcome = check(fused, countered=True)
    assert outcome.permitted is True and outcome.resolves is False and not outcome.results
    assert check(fused, countered=None).resolves is None


def test_same_permanent_can_fill_each_occurrence_but_leave_only_once(fused):
    dual = replace(LEFT, position=3)
    both = dict.fromkeys(PAIR, dual)
    assert hits(check(fused, targets=both, current={'relic': dual})) == [(1, 'relic')]
    protected = replace(dual, facts={'indestructible': True})
    outcome = check(fused, targets=both, current={'relic': protected})
    assert outcome.permitted is outcome.resolves is True and not outcome.results
    reduced = replace(dual, resolution={'type_line': 'Enchantment'})
    assert hits(check(fused, targets=both, current={'relic': reduced})) == [(3, 'relic')]


@pytest.mark.parametrize('choice,omit', [(None, ()), (BOTH[::-1], ()), (BOTH, (2,)), (BOTH, (4,)), (BOTH, (2, 4))])
def test_neither_an_unmade_choice_nor_one_supplier_enables_fusion(choice, omit):
    graph = build(choice, omit=omit)
    assert graph.incomplete == (0,)
    assert not graph.select(Selector(0, DESTROY))
    assert not any(e.position == 0 and p.event == 'spell-cast' for e, p in graph.native)


def test_transfers_across_filters_prices_and_reused_local_slot_names():
    spell = split_spell(build(types=('enchantment', 'creature'), costs=('{G}', '{2}{U}'), names=('pick', 'pick')), 0)
    assert spell.costs == ('{G}', '{2}{U}') and spell.price.total_mana == 4
    selected = {(1, 'pick'): RIGHT, (3, 'pick'): LEFT}
    args: dict = {'proposal': action(4), 'targets': selected, 'payment': replace(PAID, mana_spent=4)}
    assert hits(check(spell, **args)) == [(1, 'aura'), (3, 'relic')]
    args['targets'] = {(1, 'pick'): LEFT, (3, 'pick'): RIGHT}
    assert check(spell, **args).permitted is False


def test_fused_selectors_are_two_occurrences_on_the_same_graph_action():
    graph = build()
    selectors = graph.select(Selector(0, 'became-target'))
    assert len(selectors) == 2
    for selector in selectors:
        branches = graph.traverse().action_branches(selector)
        assert sorted(e.line for e in branches if e.output and e.output.event == DESTROY) == [1, 3]
        assert selector.single_target is False
    for choice in BOTH:
        (ordinary,) = build(choice).select(Selector(0, 'became-target'))
        assert ordinary.single_target is True


def test_discovery_excludes_a_known_nonhand_origin(fused):
    assert not fused.graph.discover_regulations(action(origin='exile'))
    assert not fused.graph.discover_regulations(action(origin_player='Ben'))
    assert fused.graph.discover_regulations(action(origin=None)) == (fused,)


def test_an_actual_exile_grant_never_overrides_the_fusion_condition():
    allow = issuer(
        'Access',
        'You may cast spells from exile.',
        {
            'operation': 'cast',
            'duration': 'while-source-applies',
            'timing': None,
            'limit': None,
            'eligibility': 'actor == controller && origin == "exile"',
            'consequence': {'kind': 'allow-origin', 'origin': 'exile'},
        },
    )
    for choice, mv in (('Left', 2), (BOTH, 3)):
        graph = deck(
            source(choice), (card('Relic', 'Artifact'), packet()), (card('Aura', 'Enchantment'), packet()), allow
        )
        assert not graph.gaps
        proposal = action(mv, origin='exile', origin_player=None)
        (rule,) = graph.regulations_for(proposal)
        granted = rule.bind(graph, proposal, active_source(rule, controller='Ada'))
        assert granted.permits() is True
        selected = PAIR if choice == BOTH else {(1, 'first'): LEFT}
        outcome = check(
            split_spell(graph, 0),
            proposal=proposal,
            targets=selected,
            ordinary=False,
            payment=replace(PAID, mana_spent=mv),
            decisions=[granted],
        )
        assert outcome.permitted is (choice == 'Left')
        assert hits(outcome) == ([(1, 'relic')] if choice == 'Left' else [])


def test_printed_indestructible_does_not_make_a_target_illegal():
    prop = dict(BASE, keyword=KeywordUse(name='indestructible', clause='Indestructible').model_dump())
    protected = card('Relic', 'Artifact', 'Indestructible'), archived_packet(keywords=[prop])
    graph = deck(source(), protected, (card('Aura', 'Enchantment'), packet()))
    assert not graph.gaps
    spell = split_spell(graph, 0)
    assert hits(check(spell)) == [(3, 'aura')]
    removed = replace(LEFT, resolution={'type_line': 'Artifact', 'keywords': []})
    assert hits(check(spell, current={'relic': removed, 'aura': RIGHT})) == [(1, 'relic'), (3, 'aura')]
    ordinary = replace(LEFT, facts={'indestructible': False})
    assert hits(check(spell, current={'relic': ordinary, 'aura': RIGHT})) == [(1, 'relic'), (3, 'aura')]


def test_wrong_holder_and_missing_occurrence_do_not_supply_a_payment(fused):
    assert check(fused, identity=None).permitted is None
    assert check(fused, identity='').permitted is False
    assert (
        check(
            fused, proposal=action(actor='either', origin_player='either'), payment=replace(PAID, caster='either')
        ).permitted
        is None
    )
    assert hits(check(fused)) == [(1, 'relic'), (3, 'aura')]


def test_price_does_not_bypass_a_spending_prohibition():
    ban = issuer(
        'Limit',
        "Players can't spend mana to cast spells.",
        {
            'operation': 'cast',
            'duration': 'while-source-applies',
            'timing': None,
            'limit': None,
            'eligibility': None,
            'consequence': {'kind': 'prohibit-mana'},
        },
    )
    graph = deck(source(), (card('Relic', 'Artifact'), packet()), (card('Aura', 'Enchantment'), packet()), ban)
    assert not graph.gaps
    spell = split_spell(graph, 0)
    proposal = action()
    (rule,) = graph.regulations_for(proposal)
    for active in (True, False):
        decision = rule.bind(graph, proposal, active_source(rule, active=active))
        assert check(spell, proposal=proposal, decisions=[decision]).permitted is (not active)


def test_foreign_or_reordered_evidence_cannot_redefine_the_selected_spell(fused):
    other = split_spell(build(), 0)
    for change in (
        {'citations': other.citations},
        {'cast': other.cast},
        {'effects': fused.effects[::-1]},
        {'costs': ('{1}{R}{W}',)},
    ):
        with pytest.raises(ValueError, match='selected spell'):
            check(replace(fused, **change))


def test_each_price_must_be_valid_independently():
    for costs in (('', '{W}'), ('{1}{R', '}{W}')):
        graph = build(costs=costs)
        assert graph.incomplete == (0,)
        assert not graph.select(Selector(0, DESTROY))


def test_json_face_pair_retains_one_action_and_both_ordered_results():
    import json

    choice = json.loads(json.dumps(BOTH))
    graph = build(choice)
    assert not graph.gaps
    assert graph.cards[0]['selected_face'] == BOTH
    assert all(edge.single_target is False for edge in graph.select(Selector(0, 'became-target')))
    assert hits(check(split_spell(graph, 0))) == [(1, 'relic'), (3, 'aura')]
    for wrong in (choice[::-1], choice[:1], [*choice, 'Third'], ['Left', None], ['Left', ['Right']]):
        assert build(wrong).incomplete == (0,)


@pytest.mark.parametrize('price', ['', None, '{R', 1])
def test_single_half_needs_a_well_formed_price(price):
    graph = build('Left', costs=(price, '{W}'))
    assert graph.incomplete == (0,)
    assert not any(edge.position == 0 for edge, _ in graph.native)
    assert split_spell(build('Right', costs=(price, '{W}')), 0).price.total_mana == 1


@pytest.mark.parametrize('line', [1, 3])
@pytest.mark.parametrize('event', [DESTROY, 'became-target'])
def test_a_lost_edge_cannot_turn_two_targets_into_one(fused, line, event):
    graph = fused.graph
    (lost,) = graph.select(Selector(0, event, line=line))
    broken = replace(graph, abilities=tuple(e for e in graph.abilities if e is not lost))
    spell = split_spell(broken, 0)
    remaining = {key: member for key, member in PAIR.items() if key[0] != line}
    for targets in (remaining, PAIR):
        outcome = check(spell, targets=targets)
        assert outcome.permitted is None and outcome.resolves is None and not outcome.results
    assert hits(check(fused)) == [(1, 'relic'), (3, 'aura')]


def with_additional_mana():
    from pipeline.transforms.strategy.ability_costs import Cost

    split, doc = source('Left')
    left = split['card_faces'][0]
    left['oracle_text'] = 'As an additional cost to cast this spell, pay {G}.\n' + left['oracle_text']
    wire = doc.model_dump(by_alias=True)
    for item in [*wire['abilities'], *wire['keywords']]:
        item['line'] += 1
    spell = next(item for item in wire['abilities'] if item['line'] == 2)
    spell['additional'] = {
        'id': 'green',
        'line': 1,
        'optional': False,
        **({} if CANONICAL else {'sacrifice_guards': []}),
        'cost': Cost(mana='{G}', events=(), loyalty=None, crew_power=None, additional=None),
    }
    return split, Extraction.model_validate(wire)


@pytest.mark.parametrize(
    'choice, line, slot, target, mv, extra',
    [('Left', 1, 'first', LEFT, 2, 0), ('Right', 3, 'second', RIGHT, 1, 0), ('Left', 2, 'first', LEFT, 2, 1)],
)
def test_resolving_offer_waives_only_the_selected_base_price(choice, line, slot, target, mv, extra):
    from pipeline.transforms.strategy import immediate_cast
    from pipeline.transforms.strategy.linked_exile import LinkedProposal
    from pipeline.transforms.strategy.tests.test_wc_linked_exile import issuer as reservoir
    from pipeline.transforms.strategy.tests.test_wc_linked_exile import payment

    graph = deck(
        with_additional_mana() if extra else source(choice),
        (card('Relic', 'Artifact'), packet()),
        (card('Aura', 'Enchantment'), packet()),
        reservoir(),
    )
    spell = split_spell(graph, 0)
    proposal = action(mv, origin='exile', origin_player=None)
    (grant,) = graph.regulations_for(proposal)
    decision = grant.bind(graph, proposal, active_source(grant))
    member = Member('0', 'object', 0, owner='Ben', token=False, zone='exile', resolution=graph.cards[0])
    deposit = payment(graph, '0', 'Ben', 3)
    trigger = payment(graph, 'other', 'Ada', 3)
    linked = LinkedProposal(trigger, deposit, member, deposit.occurrence)
    window = immediate_cast.Opportunity(decision, 'window', True, trigger.pending.trigger)
    receipt = replace(PAID, mana_spent=extra)
    price = immediate_cast.Payment(proposal, 'window', receipt, extras_paid=True, additional_mana=extra)
    offer = immediate_cast.evaluate(graph, window, [decision], linked, price, elected=True, legal_spell=True)
    assert offer.possible is True and offer.cast is receipt

    def attempt(**changes):
        args = {'proposal': proposal, 'targets': {(line, slot): target}, 'payment': receipt, 'decisions': [decision]}
        return check(spell, **(args | changes))

    assert attempt().permitted is False
    assert hits(attempt(payment=replace(receipt, mana_spent=mv + extra))) == [(line, target.identity)]
    assert hits(attempt(offer=offer, ordinary=False, timing=False)) == [(line, target.identity)]
    assert attempt(offer=offer, payment=replace(receipt)).permitted is False
    assert attempt(offer=offer, decisions=[replace(decision)]).permitted is False
    assert attempt(offer=offer, proposal=proposal.model_copy()).permitted is False
    wrong_holder = replace(decision, source=decision.source.model_copy(update={'holder': 'other'}))
    foreign = replace(offer, opportunity=replace(window, decision=wrong_holder))
    assert attempt(offer=foreign, decisions=[wrong_holder]).permitted is False
    assert attempt(offer=offer, price=spell.price.model_copy(update={'base_mana': '{0}'})).permitted is False
    if extra:
        assert attempt(offer=offer, price=spell.price.model_copy(update={'additional': ()})).permitted is False
        assert attempt(offer=offer, payment=replace(receipt, mana_spent=0)).permitted is False
        zero = replace(receipt, mana_spent=0)
        omitted = replace(price, receipt=zero, additional_mana=0)
        refused = immediate_cast.evaluate(graph, window, [decision], linked, omitted, elected=True, legal_spell=True)
        assert refused.cast is None
        assert attempt(offer=refused, payment=zero).permitted is False
    assert attempt(offer=offer, targets={}).permitted is None
    assert attempt(offer=offer, current={target.identity: None}).resolves is False
    assert attempt(offer=offer, countered=True).resolves is False
    for wrong in (
        replace(offer, possible=False),
        replace(offer, available=None),
        replace(offer, opportunity=replace(window, active=False)),
        replace(offer, member=None),
        replace(offer, additional_costs_waived=True),
        replace(offer, member=replace(linked, card=replace(member, position=1))),
        replace(offer, member=replace(linked, card=replace(member, identity='other'))),
        replace(offer, opportunity=replace(window, decision=replace(decision, action=proposal.model_copy()))),
    ):
        assert attempt(offer=wrong).permitted is False
    assert hits(attempt(offer=offer)) == [(line, target.identity)]


def test_each_split_choice_needs_a_known_caster_and_their_own_hand():
    spell = split_spell(build('Left'), 0)
    targets = {(1, 'first'): LEFT}
    paid = replace(PAID, mana_spent=2)
    for owner, expected in [('Ada', True), ('Ben', False), (None, None), ('Ada', True)]:
        result = check(spell, proposal=action(2, origin_player=owner), targets=targets, payment=paid)
        assert result.permitted is expected
    relative = action(actor='you', origin_player='you')
    assert check(split_spell(build(), 0), proposal=relative, payment=replace(PAID, caster='you')).permitted is None


def test_destruction_checks_current_keywords_on_each_target(fused):
    """A newly protected target remains legal, and protection can move between targets."""
    relic = replace(LEFT, resolution={'type_line': 'Artifact', 'keywords': ['Indestructible']})
    aura = replace(RIGHT, resolution={'type_line': 'Enchantment', 'keywords': ['indestructible']})
    outcome = check(fused, current={'relic': relic, 'aura': RIGHT})
    assert outcome.permitted is outcome.resolves is True
    assert hits(outcome) == [(3, 'aura')]
    assert hits(check(fused, current={'relic': LEFT, 'aura': aura})) == [(1, 'relic')]
    assert hits(check(fused, current={'relic': relic, 'aura': aura})) == []
    removed = replace(relic, facts={'indestructible': False})
    assert hits(check(fused, current={'relic': removed, 'aura': aura})) == [(1, 'relic')]
    assert hits(check(fused, current={'relic': relic, 'aura': RIGHT})) == [(3, 'aura')]


@pytest.mark.skipif(not CANONICAL, reason='Canonical destruction proposals')
def test_separately_proposed_lethal_destruction_requires_the_same_damaged_permanent():
    from pipeline.transforms.strategy.damage_rules import permits_destruction
    from pipeline.transforms.strategy.event_evidence import Observation

    graph = build()
    target = Member('relic', 'object', 1, zone='battlefield', resolution=graph.cards[1])
    facts = {
        'dealer': '3',
        'dealer_controller': 'opponent',
        'object': 'relic',
        'victim_type': 'creature',
        'actor': 'you',
        'object_controller': 'you',
        'origin': 'battlefield',
        'combat': True,
        'amount': 1,
    }
    packet = Observation(
        'combat-damage-dealt', facts, {'relic': graph.cards[1], '3': dict(graph.cards[3], type_line='Creature')}
    )
    hit = graph.external_damage(packet, ()).observed
    assert hit is not None
    assert hit.completed
    assert permits_destruction(graph, target, lethal_damage=hit)
    assert not permits_destruction(graph, replace(target, identity='new'), lethal_damage=hit)
    assert not permits_destruction(graph, replace(target, facts={'indestructible': True}), lethal_damage=hit)
    assert not permits_destruction(graph, target, lethal_damage=packet)
    assert not permits_destruction(graph, target, lethal_damage=replace(hit, event='damage-prevented'))
    assert permits_destruction(graph, target, lethal_damage=hit)
