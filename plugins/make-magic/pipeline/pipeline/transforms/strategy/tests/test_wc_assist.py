"""CR 702.132a and 701.24d. Payment and an owner's shuffle have separate witnesses."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.event_evidence import CastPaymentTotal, Observation
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.keyword_rules import KeywordUse
from pipeline.transforms.strategy.participant_assignments import CandidatePool, Member
from pipeline.transforms.strategy.regulations import Activate, Decision, resolve
from pipeline.transforms.strategy.tests.test_ability_compiler import BASE, OBJ, RESULT, SPELL, card, packet, ref
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_regulate_routes import cast, issuer, source


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def assisted(mana='{5}{U}', text='Assist', name='Proposal'):
    receipt = dict(BASE, keyword=KeywordUse(name='assist', clause='Assist').model_dump())
    return card(name, 'Sorcery', text, mana_cost=mana), packet(keywords=[receipt])


def test_printed_permission_is_only_for_the_proposed_spell():
    graph = deck(
        assisted(text="Assist (Another player can pay up to {5} of this spell's cost.)"), assisted(name='Other')
    )
    assert len(graph.regulations) == 2, graph.gaps
    (prop,) = graph.traverse().with_property('assist', position=0)
    action = cast(subject='0', origin='hand')
    (rule,) = graph.discover_regulations(action, source=prop)
    assert (rule.edge.keyword_rule, rule.edge.line, rule.edge.source_clause) == ('assist', 1, 'Assist')
    assert rule.edge.source_id == prop.source_id and not rule.edge.requires
    assert not graph.select(Selector(0, 'spell-cast'))
    assert len([a for a, p in graph.native if a.position == 0 and p.event == 'spell-cast']) == 1
    assert not graph.regulations_for(Activate(kind='activate', actor='a', subject='0', mana_ability=False))
    decisions = [r.bind(graph, action, source(r)) for r in graph.regulations_for(action)]
    assert [d.regulation for d in decisions if d.applicable] == [rule]
    assert resolve(graph, action, decisions, ordinary=True) is True
    assert resolve(graph, action, decisions, ordinary=False) is False
    assert resolve(graph, action, decisions, ordinary=True, timing=False) is False
    assert not deck(assisted(text='Spells you cast have assist.')).regulations


def test_shuffling_requires_explicit_named_owner_groups():
    from pipeline.transforms.strategy.ability_events import PlayerResult

    shuffle = dict(RESULT, event='library-shuffled', subject=ref('players'), groups=['hands', 'yards'])
    assert any(
        'groups' in node.get('properties', {}) and 'event' in node.get('properties', {})
        for node in Extraction.model_json_schema()['$defs'].values()
    )
    assert isinstance(wheel(shuffle)[1].abilities[0].effects[1], PlayerResult)


def wheel(shuffle=None, count=7):
    def slot(name, eligible, group=None):
        return {
            'id': name,
            'eligible': eligible,
            'count': {'kind': 'each'},
            'targeting': False,
            'mode': None,
            'distinct_from': [],
            'group_by': group,
        }

    obj = dict(OBJ, controller='either', token=False, destination='library', snapshot='resolution')
    slots = [
        slot('players', {'kind': 'player', 'player': 'either', 'guards': []}),
        slot('hands', dict(obj, zone='hand'), 'owner'),
        slot('yards', dict(obj, zone='graveyard'), 'owner'),
    ]
    results = [
        dict(RESULT, event='recursion-from-graveyard', subject=ref('yards'), destination='library', tapped=None),
        shuffle or dict(RESULT, event='library-shuffled', subject=ref('players'), groups=['hands', 'yards']),
        dict(RESULT, event='draw-a-card', subject=ref('players'), quantity=count),
        dict(RESULT, event='card-exiled', subject=ref('self')),
    ]
    text = f'Each player shuffles their hand and graveyard into their library, then draws {count} cards. Exile Reset.'
    return card('Reset', 'Sorcery', text), packet(dict(SPELL, moves_library=True, targets=slots, effects=results))


def pending(total, identity):
    facts = {'actor': 'you', 'object': '0', 'cast_id': identity, 'caster': 'a'}
    return Observation('spell-cast', facts, {}, cast_payment=total)


def proposal(graph, *, actor='a', subject='0', active=True):
    action = cast(
        subject=subject,
        actor=actor,
        origin='hand',
        origin_player=actor,
        permanent_spell=False,
        mana_value=graph._cards[int(subject)]['cmc'],
    )
    (rule,) = graph.regulations_for(action)
    return rule.bind(graph, action, source(rule, active=active))


def test_helper_cannot_pay_colored_or_skip_the_casters_balance():
    from pipeline.transforms.strategy.assist_rules import Spend, payment

    graph = deck(assisted())
    choice = proposal(graph)
    paid = CastPaymentTotal('first', '0', 'a', 6)
    helper = Spend('first', 'b', '{R}' * 5)
    caster = Spend('first', 'a', '{U}')

    def check(*spends, receipt=paid, decision: Decision | None = choice, selected='b', **changes):
        return payment(
            graph,
            choice.action,
            [decision] if decision else [],
            pending(receipt, 'first'),
            spends,
            timing=True,
            helper=selected,
            **changes,
        )

    assert check(helper, caster) is True
    assert check(replace(helper, mana='{U}' * 5), replace(caster, mana='{R}')) is False
    assert check(caster, helper) is False
    assert check(replace(helper, payer='a'), caster, selected='a') is False
    assert check(replace(helper, payer='c'), caster) is False
    assert check(replace(helper, mana='{R}' * 3), Spend('first', 'c', '{R}{R}'), caster) is False
    assert check(replace(helper, cast_id='other'), caster) is False
    assert check(helper, replace(caster, cast_id='other')) is False
    assert check(helper, caster, receipt=replace(paid, cast_id='other')) is False
    assert check(helper, caster, receipt=replace(paid, spell='1')) is False
    assert check(helper, caster, receipt=replace(paid, caster='b')) is False
    assert check(helper, caster, receipt=replace(paid, mana_spent=5)) is False
    assert check(helper, caster, receipt=replace(paid, mana_spent=None)) is None
    assert check(helper, caster, decision=None) is False
    assert (
        check(helper, caster, decision=replace(choice, source=choice.source.model_copy(update={'active': None})))
        is None
    )
    assert (
        check(helper, caster, decision=replace(choice, source=choice.source.model_copy(update={'active': False})))
        is False
    )
    assert check(helper, caster, decision=proposal(graph)) is False
    assert check(helper, caster) is True


def test_lock_the_generic_price_before_election_and_allow_declining():
    from pipeline.transforms.strategy.assist_rules import Spend, payment

    graph = deck(assisted())
    decision = proposal(graph)

    def check(red, balance, total, *, increase=0, reduction: int | None = 0):
        receipt = CastPaymentTotal('one', '0', 'a', total)
        offered = () if red is None else (Spend('one', 'b', '{R}' * red or '{0}'),)
        spends = (*offered, Spend('one', 'a', '{G}' * balance + '{U}'))
        return payment(
            graph,
            decision.action,
            [decision],
            pending(receipt, 'one'),
            spends,
            timing=True,
            helper='b' if offered else None,
            increase=increase,
            reduction=reduction,
        )

    assert check(6, 0, 7, increase=1) is True
    assert check(6, 0, 7) is False
    assert check(5, 0, 6) is True
    assert check(3, 0, 4, increase=2, reduction=4) is True
    assert check(4, 0, 5, increase=2, reduction=4) is False
    assert check(3, 2, 6) is True
    assert check(0, 5, 6) is True
    assert check(None, 5, 6) is True
    assert check(0, 3, 4) is False
    assert check(None, 3, 4) is False
    assert check(0, 0, 1, reduction=5) is False
    assert check(None, 0, 1, reduction=7) is True
    assert check(5, 0, 6, reduction=None) is None


def test_independent_static_grant_contributes_through_the_same_consumer():
    from pipeline.transforms.strategy.assist_rules import Spend, payment

    grant = issuer(
        'Sponsor',
        'Another player may pay generic mana for spells you cast.',
        {
            'operation': 'cast',
            'duration': 'while-source-applies',
            'timing': None,
            'limit': None,
            'eligibility': 'actor == controller',
            'consequence': {'kind': 'allow-generic-contribution'},
        },
    )
    graph = deck((card('New spell', 'Instant', mana_cost='{2}{B}'), packet()), grant)
    assert not graph.gaps
    decision = proposal(graph)
    assert decision.regulation.edge.keyword_rule is None
    total = CastPaymentTotal('second', '0', 'a', 3)
    offer = Spend('second', 'teammate', '{G}{G}')
    caster = Spend('second', 'a', '{B}')
    assert (
        payment(
            graph,
            decision.action,
            [decision],
            pending(total, 'second'),
            (offer, caster),
            timing=True,
            helper='teammate',
        )
        is True
    )
    assert (
        payment(graph, decision.action, [], pending(total, 'second'), (offer, caster), timing=True, helper='teammate')
        is False
    )
    assert (
        payment(
            graph,
            Activate(kind='activate', actor='a', subject='0', mana_ability=False),
            [decision],
            pending(total, 'second'),
            (offer, caster),
            timing=True,
            helper='teammate',
        )
        is False
    )


def members(empty=False):
    players = tuple(Member(name, 'player') for name in ('a', 'b'))

    def group(zone):
        return tuple(
            Member(name + zone, 'object', owner=name, zone=zone, token=False)
            for name in ('a', 'b')
            if not (empty and name == 'b')
        )

    return {'players': players, 'hands': group('hand'), 'yards': group('graveyard')}


def pools(groups):
    return {name: CandidatePool(values, complete=True) for name, values in groups.items()}


def test_each_library_gets_one_shuffle_even_with_two_empty_sets():
    graph = deck(wheel())
    assert not graph.gaps
    (shuffle,) = graph.select(Selector(0, 'library-shuffled'))
    for empty in (False, True):
        groups = members(empty)
        result = graph.participants(shuffle, groups, pools=pools(groups))
        assert result.possible is True
        assert result.shuffled == {'a': ('ahand', 'agraveyard'), 'b': () if empty else ('bhand', 'bgraveyard')}


def test_crossed_unknown_or_reused_members_cannot_supply_the_owner_group():
    graph = deck(wheel())
    (shuffle,) = graph.select(Selector(0, 'library-shuffled'))
    groups = members()
    known = pools(groups)
    one, two = groups['yards']
    for changed, want in [
        (replace(one, owner='intruder'), False),
        (replace(one, owner=None), None),
        (replace(one, identity='ahand'), False),
        (replace(one, zone='hand'), False),
        (one, True),
    ]:
        proposal = dict(groups, yards=(changed, two))
        assert graph.participants(shuffle, proposal, pools=pools(proposal)).possible is want
    assert graph.participants(shuffle, dict(groups, hands=()), pools=known).possible is False
    assert graph.participants(shuffle, groups, pools={}).possible is None
    assert graph.participants(shuffle, groups, pools=known).possible is True


def test_draws_follow_supplied_player_order_and_ignore_empty_source_counts():
    graph = deck(wheel())
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    groups = members(empty=True)
    candidates = pools(groups)
    assert graph.participants(draw, groups, pools=candidates).possible is True
    for order in [('a', 'b'), ('b', 'a')]:
        ordered = dict(candidates, players=replace(candidates['players'], turn_order=order))
        result = graph.participants(draw, groups, pools=ordered)
        assert result.possible is True
        assert list(result.individual_draws()) == [order[0]] * 7 + [order[1]] * 7
    missing = dict(candidates, players=replace(candidates['players'], turn_order=('a',)))
    assert graph.participants(draw, groups, pools=missing).possible is False


@pytest.mark.parametrize('slot', ['hands', 'yards', 'players'])
def test_every_member_of_every_affected_group_is_required(slot):
    graph = deck(wheel())
    (shuffle,) = graph.select(Selector(0, 'library-shuffled'))
    groups = members()
    groups['hands'] += (Member('extra', 'object', zone='hand', owner='a', token=False),)
    known = pools(groups)
    for index in range(len(groups[slot])):
        partial = groups[slot][:index] + groups[slot][index + 1 :]
        check = graph.participants(shuffle, groups | {slot: partial}, pools=known)
        assert check.possible is False and not check.shuffled
    unknown = known | {slot: replace(known[slot], complete=False)}
    result = graph.participants(shuffle, groups, pools=unknown)
    assert result.possible is None and not result.shuffled
    if slot != 'players':
        changed = (replace(groups[slot][0], owner='b'), *groups[slot][1:])
        assert graph.participants(shuffle, groups | {slot: changed}, pools=known).possible is False
    assert graph.participants(shuffle, groups, pools=known).shuffled == {
        'a': ('ahand', 'extra', 'agraveyard'),
        'b': ('bhand', 'bgraveyard'),
    }


def test_assist_can_never_override_a_payment_prohibition():
    from pipeline.transforms.strategy.assist_rules import Spend, payment
    from pipeline.transforms.strategy.tests.test_wc_cast_routes import NO_MANA, RULE

    graph = deck(assisted(), issuer('Ban', NO_MANA, dict(RULE, eligibility=None)))
    action = cast(
        subject='0', origin='hand', origin_player='a', permanent_spell=False, mana_value=graph._cards[0]['cmc']
    )
    decisions = [r.bind(graph, action, source(r)) for r in graph.regulations_for(action)]
    total = CastPaymentTotal('cast', '0', 'a', 6)
    spends = (Spend('cast', 'b', '{R}' * 5), Spend('cast', 'a', '{U}'))
    assert payment(graph, action, decisions, pending(total, 'cast'), spends, timing=True, helper='b') is False


def test_countering_withholds_only_the_ordered_spell_instructions():
    from pipeline.transforms.strategy.assist_rules import Spend, payment, spell_results

    record, doc = wheel(count=3)
    graph = deck((dict(record, mana_cost='{1}{U}'), doc))
    action = cast(
        subject='0',
        actor='a',
        origin='hand',
        origin_player='a',
        permanent_spell=False,
        mana_value=graph._cards[0]['cmc'],
    )
    receipt = CastPaymentTotal('first', '0', 'a', 2)
    spell = pending(receipt, 'first')
    paid = (Spend('first', 'a', '{G}{U}'),)

    def results(countered, spends=paid):
        return spell_results(graph, action, [], spell, spends, timing=True, countered=countered)

    assert results(True) == ()
    assert results(None) is None
    assert results(False, (Spend('first', 'a', '{U}'),)) == ()
    assert payment(graph, action, [], spell, paid, timing=True) is True
    emitted = results(False)
    assert emitted
    yard, shuffle, draw, exile = emitted
    assert yard.output and shuffle.output and draw.output and exile.output
    assert yard.output.destination == 'library' and shuffle.output.event == 'library-shuffled'
    assert draw.output.event == 'draw-a-card' and draw.quantity == 3
    assert exile.output.event == 'card-exiled' and exile.output.subject == 'self'
    for obj, expected in [('0', True), ('drawn-copy', False)]:
        event = Observation('card-exiled', {'actor': 'you', 'object': obj}, {})
        assert graph.replace_pending(exile, event, ()).permitted is expected
    assert results(True) == () and spell.cast_payment == receipt


@pytest.mark.parametrize('names', [['hands', 'hands'], ['players'], ['hands', 'missing']])
def test_bad_group_preserves_independent_draw_and_self_exile(names):
    graph = deck(wheel(dict(RESULT, event='library-shuffled', subject=ref('players'), groups=names)))
    assert graph.gaps and not graph.select(Selector(0, 'library-shuffled'))
    assert graph.select(Selector(0, 'draw-a-card')) and graph.select(Selector(0, 'card-exiled'))


@pytest.mark.parametrize('event', ['library-shuffled', 'draw-a-card', 'card-exiled'])
def test_independent_listeners_need_neither_a_helper_nor_a_successful_earlier_move(event):
    from pipeline.transforms.strategy.graph_observation import observe
    from pipeline.transforms.strategy.tests.test_ability_compiler import watcher

    player = event != 'card-exiled'
    graph = deck(wheel(), watcher(event, actor='either', subject='player' if player else 'any'))
    assert not graph.gaps
    for participant in ('you', 'opponent') if player else (0,):
        answer = observe(graph, Selector(0, event), Selector(1, 'draw-a-card'), participant=participant)
        assert answer.status == 'supported' and len(answer.witnesses) == 1
        answer.verify()
    assert not graph.select(Selector(0, 'discard'))


def test_counterfeit_cast_cannot_claim_a_paid_contribution():
    from pipeline.transforms.strategy.assist_rules import Spend, payment

    graph = deck(assisted('{1}{B}'))
    choice = proposal(graph)
    receipt = CastPaymentTotal('first', '0', 'a', 2)
    spell = pending(receipt, 'first')
    spends = (Spend('first', 'b', '{R}'), Spend('first', 'a', '{B}'))

    def accepted(candidate):
        return payment(graph, choice.action, [choice], candidate, spends, timing=True, helper='b')

    assert accepted(spell) is True
    assert accepted(replace(spell, completed=True)) is False
    assert accepted(replace(spell, event='spell-copied')) is False
    assert accepted(replace(spell, cast_payment=None)) is None
    assert accepted(replace(spell, facts=dict(spell.facts, object='sibling'))) is False
    assert accepted(spell) is True


@pytest.mark.parametrize('value,permanent,expected', [(2, False, True), (3, False, False), (2, True, False)])
def test_cannot_supply_the_characteristics_of_a_different_face(value, permanent, expected):
    from pipeline.transforms.strategy.assist_rules import Spend, payment

    raw, doc = assisted('{1}{U}')
    graph = deck((dict(raw, cmc=2), doc))
    action = cast(subject='0', origin='hand', mana_value=value, permanent_spell=permanent)
    decisions = [r.bind(graph, action, source(r)) for r in graph.regulations_for(action)]
    price = pending(CastPaymentTotal('first', '0', 'a', 2), 'first')
    paid = (Spend('first', 'b', '{R}'), Spend('first', 'a', '{U}'))
    assert payment(graph, action, decisions, price, paid, timing=True, helper='b') is expected


def test_alternative_origin_cannot_overrule_fuse_through_another_payment_consumer():
    from pipeline.transforms.strategy.assist_rules import Spend, payment
    from pipeline.transforms.strategy.tests.test_wc_fuse import BOTH
    from pipeline.transforms.strategy.tests.test_wc_fuse import source as split

    grant = issuer(
        'Access',
        'You may cast spells from exile.',
        {
            'operation': 'cast',
            'duration': 'while-source-applies',
            'timing': None,
            'limit': None,
            'eligibility': 'actor == controller',
            'consequence': {'kind': 'allow-origin', 'origin': 'exile'},
        },
    )
    for face, zone, price, amount, expected in [
        ('Left', 'exile', '{G}{R}', 2, True),
        (BOTH, 'exile', '{G}{R}{W}', 3, False),
        (BOTH, 'hand', '{G}{R}{W}', 3, True),
    ]:
        graph = deck(split(face), grant)
        action = cast(subject='0', origin=zone, mana_value=amount, permanent_spell=False)
        rules = [r.bind(graph, action, source(r)) for r in graph.regulations_for(action)]
        assert (
            payment(
                graph,
                action,
                rules,
                pending(CastPaymentTotal('one', '0', 'a', amount), 'one'),
                (Spend('one', 'a', price),),
                timing=True,
            )
            is expected
        )
