"""Cast choices use one announcement. Allocation and resolution answer separate questions."""

from dataclasses import replace

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy.action_values import action_values
from pipeline.transforms.strategy.casting_payments import assess
from pipeline.transforms.strategy.event_evidence import CastPaymentTotal, Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import CandidatePool, Member
from pipeline.transforms.strategy.regulations import Cast
from pipeline.transforms.strategy.tests.test_ability_compiler import BASE, OBJ, card, packet, ref
from pipeline.transforms.strategy.tests.test_ability_selection import PERMANENT, PLAYER
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_damage_x import X, damage, hit, player
from pipeline.transforms.strategy.tests.test_wc_participant_contract import effect, spell

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical cast choices')
CREATURE = dict(OBJ, fragment='t:creature', zone='battlefield', controller='you')
BODY = Member('first', 'object', 1, controller='a', owner='b', zone='battlefield', token=False)
SECOND = replace(BODY, identity='second')
COMMANDER = replace(BODY, identity='commander')
MULTI = 'Multikicker {1} (You may pay an additional {1} any number of times as you cast this spell.)\n'
CHANGE = 'If you control a commander as you cast this spell, you may choose both instead.'
HEADER = f'Choose one. {CHANGE}\n'
COUNT = {'kind': 'exact', 'amount': {'from': 'payment', 'property': 'action', 'plus': 1}}


def kicked(source, slot, result):
    clause = source['oracle_text'].split(' (')[0]
    keyword = dict(BASE, keyword={'name': clause.split()[0].lower(), 'clause': clause})
    doc = packet(dict(spell([slot], result), line=2), keywords=[keyword])
    assert type(doc).model_validate_json(doc.model_dump_json()) == doc
    graph = deck((source, doc), (card('Grizzly Bears', 'Creature — Bear'), packet()))
    assert not graph.gaps and not graph.regulations
    return graph


def storm():
    source = card(
        'Comet Storm',
        'Instant',
        MULTI + 'Choose any target, then choose another target for each time this spell was kicked. '
        'Comet Storm deals X damage to each of them.',
        mana_cost='{X}{R}{R}',
    )
    eligible = {'one_of': {'player': PLAYER, 'permanent': dict(PERMANENT, controller='either')}}
    return kicked(source, named('victims', targeting=True, eligible=eligible, count=COUNT), damage(X))


def allocation(use, proof, units, identity='one', actor='a', **options):
    cast = Cast(
        kind='cast',
        subject='0',
        actor=actor,
        origin='hand',
        origin_player=actor,
        mana_value=None,
        permanent_spell=False,
    )
    receipt = CastPaymentTotal(identity, '0', actor, len(units))
    pending = Observation(
        'spell-cast',
        {'object': '0', 'actor': 'you', 'caster': actor, 'cast_id': identity},
        {'0': use.graph.cards[0]},
        announcement=use,
        participants=proof,
        cast_payment=receipt,
    )
    return assess(use.graph, cast, (), pending, units, timing=True, **options)


def test_loose_scalar_and_spend_cannot_elect_multikicker():
    graph = storm()
    edge = player(graph)
    loose = {('payment', 'action'): 1}
    use = action_values(
        graph, edge, identity='one', actor='a', chosen_x=2, payment=CastPaymentTotal('one', '0', 'a', 5)
    )
    chosen = {'victims': (Member('b', 'player'), Member('c', 'player'))}
    assert graph.participants(edge, chosen, actor='a', context=use.context(), scalars=loose).possible is None
    assert allocation(use, None, 'CCCRR').paid is None


def test_comet_election_locks_targets_before_allocation_and_damage():
    graph = storm()
    edge = player(graph)
    use = action_values(graph, edge, identity='one', actor='a', chosen_x=2, kicker_count=1)
    people = (Member('b', 'player'), Member('c', 'player'), Member('d', 'player'))
    for count, size, expected in [
        (0, 0, False),
        (0, 1, True),
        (0, 2, False),
        (1, 1, False),
        (2, 3, True),
        (1, 2, True),
    ]:
        choice = replace(use, kicker_count=count)
        result = graph.participants(edge, {'victims': people[:size]}, actor='a', context=choice.context())
        assert result.possible is expected
    group = {'victims': people[:2]}
    for facts in [{'cast_id': 'other'}, {'actor': 'b'}, {'caster': 'b'}]:
        context = replace(use.context(), facts={**use.context().facts, **facts})
        assert graph.participants(edge, group, actor='a', context=context).possible is False
    assert graph.participants(edge, group, actor='b', context=use.context()).possible is False
    assert graph.participants(edge, group, actor='a', context=use.context(), stack_identity='other').possible is False
    proof = graph.participants(edge, group, actor='a', context=use.context()).evidence
    assert proof
    for member in people[:2]:
        assert member.identity
        pending = replace(hit(use, member.identity, caster='a'), participants=proof)
        dealt = graph.replace_pending(edge, pending, ())
        assert dealt.observed and dealt.observed.facts['amount'] == 2
    assert allocation(use, proof, 'CCRR').paid is False
    assert allocation(use, proof, 'CCCRR', identity='other').paid is False
    assert allocation(use, proof, 'CCCRR', actor='b').paid is False
    assert allocation(replace(use, identity='other'), proof, 'CCCRR', identity='other').permitted is False
    assert allocation(use, proof, 'CCCRR').permitted is True


def test_strength_transfers_to_a_restricted_group():
    source = card(
        'Strength of the Tajuru',
        'Instant',
        MULTI + 'Choose target creature, then choose another target creature for each time this spell was kicked. '
        'Put X +1/+1 counters on each of them.',
        mana_cost='{X}{G}{G}',
    )
    result = effect(event='counter-placed', subject=ref('chosen'), counter_kind='+1/+1', quantity=None, placer=None)
    graph = kicked(source, named(targeting=True, count=COUNT), result)
    (edge,) = graph.select(Selector(0, 'counter-placed'))
    use = action_values(graph, edge, identity='one', actor='a', chosen_x=4, kicker_count=1)
    for group, expected in [
        ((BODY,), False),
        ((BODY, BODY), False),
        ((BODY, Member('b', 'player')), False),
        ((BODY, SECOND), True),
    ]:
        assert graph.participants(edge, {'chosen': group}, actor='a', context=use.context()).possible is expected


def switched(owned=False, condition='kicker_count > 0'):
    if owned:
        # Use the printed selection and return only. The delayed upkeep needs independent token evidence.
        text = (
            'Kicker {2}{W}{W} (You may pay an additional {2}{W}{W} as you cast this spell.)\n'
            'Choose target creature you own. If this spell was kicked, instead choose any number of target '
            'creatures you own. Return each chosen creature to your hand.'
        )
        source = card('The Eagles Are Coming!', 'Instant', text, mana_cost='{1}{W}')
        guard = {
            'fragment': '',
            'slot': 'object',
            'snapshot': 'objects',
            'condition': 'event.object_owner == event.actor',
        }
        eligible = dict(CREATURE, controller='either', guards=[guard])
        result = effect(event='permanent-returned', subject=ref('chosen'))
    else:
        text = (
            'Kicker {2}{W} (You may pay an additional {2}{W} as you cast this spell.)\n'
            'Target creature you control gains indestructible until end of turn. If this spell was kicked, '
            'instead any number of target creatures you control gain indestructible until end of turn. '
            '(Damage and effects that say "destroy" don\'t destroy them.)'
        )
        source = card('Divine Resilience', 'Instant', text, mana_cost='{W}')
        eligible = CREATURE
        result = effect(
            event='ability-granted', subject=ref('chosen'), grant={'keyword': 'indestructible'}, until='end-of-turn'
        )
    change = {'clause': 'If this spell was kicked', 'condition': condition, 'count': {'kind': 'any'}}
    graph = kicked(source, dict(named(targeting=True, eligible=eligible), change=change), result)
    (edge,) = graph.select(Selector(0, result['event']))
    assert len(graph.select(Selector(0, 'became-target'))) == 1
    return graph, edge


@pytest.mark.parametrize('owned', [False, True])
def test_one_slot_switches_without_changing_eligibility(owned):
    graph, edge = switched(owned)
    other = replace(BODY, controller='b', owner='a')
    good, bad = (other, BODY) if owned else (BODY, other)
    use = action_values(graph, edge, identity='one', actor='a', chosen_x=None, kicker_count=1)
    for count, group, expected in [
        (0, (), False),
        (0, (good,), True),
        (0, (good, SECOND), False),
        (1, (bad,), False),
        (1, (good, replace(good, identity='two')), True),
        (1, (), True),
    ]:
        result = graph.participants(
            edge, {'chosen': group}, actor='a', context=replace(use, kicker_count=count).context()
        )
        assert result.possible is expected
    assert graph.participants(edge, {'chosen': ()}, actor='a').possible is None
    with pytest.raises(ValueError):
        replace(use, kicker_count=2)
    if not owned:
        proof = graph.participants(edge, {'chosen': ()}, actor='a', context=use.context()).evidence
        assert proof
        assert allocation(use, proof, 'W').paid is False
        assert allocation(use, proof, 'CCCW').paid is False
        assert allocation(use, proof, 'CCWW').permitted is True


def modal(drown=False):
    if drown:
        source = card(
            'Drown in Dreams',
            'Instant',
            HEADER + '• Target player draws X cards.\n• Target player mills twice X cards.',
            mana_cost='{X}{2}{U}',
        )
        results = [
            effect(event=event, subject=ref(key), mode=key, line=i, quantity=None)
            for i, (key, event) in enumerate([('draw', 'draw-a-card'), ('mill', 'mill')], 2)
        ]
        slots = [named(r['mode'], mode=r['mode'], targeting=True, eligible=PLAYER) for r in results]
    else:
        source = card(
            "Jeska's Will",
            'Sorcery',
            HEADER + "• Add {R} for each card in target opponent's hand.\n"
            '• Exile the top three cards of your library. You may play them this turn.',
            mana_cost='{2}{R}',
        )
        slots = [
            named('rival', targeting=True, mode='mana', eligible=dict(PLAYER, player='opponent')),
            named(
                'top',
                mode='exile',
                count={'kind': 'library', 'owner': 'you', 'top': 3},
                eligible=dict(OBJ, zone='library', destination='exile', token=False),
            ),
        ]
        results = [
            effect(
                event='mana-produced',
                line=2,
                mode='mana',
                subject=ref('self'),
                symbol='R',
                spell_filter=None,
                quantity=None,
            ),
            effect(event='card-exiled', line=3, mode='exile', subject=ref('top')),
        ]
    change = {
        'clause': CHANGE,
        'condition': 'controls_commander',
        'count': {'kind': 'range', 'minimum': 1, 'maximum': 2},
    }
    choices = {
        'options': [{'id': r['mode'], 'line': r['line'], 'cost': None} for r in results],
        'minimum': 1,
        'maximum': 1,
        'repeatable': False,
        'change': change,
    }
    graph = deck(
        (source, packet(dict(spell(slots, results[0]), choices=choices, effects=results))),
        (card('Isamaru, Hound of Konda', 'Legendary Creature — Dog', role='commander'), packet()),
        (card('Grizzly Bears', 'Creature — Bear', role='main'), packet()),
    )
    assert not graph.gaps and not graph.regulations
    return graph, [graph.select(Selector(0, r['event']))[0] for r in results]


@pytest.mark.parametrize('drown', [False, True])
def test_commander_at_announcement_governs_the_pair_and_all_its_targets(drown):
    graph, (first, second) = modal(drown)
    assert first.mode and second.mode
    both = (first.mode, second.mode)
    use = action_values(
        graph,
        first,
        identity='one',
        actor='a',
        chosen_x=3 if drown else None,
        modes=both,
        battlefield=CandidatePool((COMMANDER,)),
    )
    target = (Member('b', 'player'),)
    first_group = {'draw' if drown else 'rival': target}
    second_group = {'mill': target} if drown else {}

    def check(choice, edge, groups):
        return graph.participants(edge, groups, actor='a', context=choice.context()).possible

    assert check(use, first, first_group | second_group) is True
    assert check(use, first, second_group) is None
    assert check(replace(use, battlefield=None), first, first_group | second_group) is None
    for commander in [
        replace(COMMANDER, controller='b', owner='a'),
        replace(COMMANDER, zone='command'),
        replace(COMMANDER, position=2),
        replace(COMMANDER, token=True),
        replace(COMMANDER, facts={'commander': False}),
        replace(COMMANDER, position=2, facts={'commander': True}),
    ]:
        denied = replace(use, battlefield=CandidatePool((commander,), complete=True))
        assert check(denied, first, first_group | second_group) is False
        assert check(replace(denied, modes=both[:1]), first, first_group) is True
    assert check(replace(use, modes=both[:1], battlefield=None), first, first_group) is True
    if drown:
        assert check(use, first, first_group) is None
        assert check(use, second, first_group | second_group) is True
    else:
        assert check(use, first, {'rival': (Member('a', 'player'),)}) is False
        alone = replace(use, edge=second, modes=both[1:], battlefield=None)
        result = graph.participants(
            second, {'top': ()}, pools={'top': CandidatePool((), complete=True)}, actor='a', context=alone.context()
        )
        assert result.possible is True and 'rival' not in result.participants
    with pytest.raises(ValueError):
        replace(use, modes=both[:1] * 2)


def test_closed_cast_cel():
    with pytest.raises(ValidationError):
        switched(condition='event.paid')


def test_pair_payment_needs_the_same_mode_and_target_evidence():
    graph, (mana, exile) = modal()
    use = action_values(
        graph,
        mana,
        identity='one',
        actor='a',
        chosen_x=None,
        modes=('mana', 'exile'),
        battlefield=CandidatePool((COMMANDER,)),
    )
    proof = graph.participants(mana, {'rival': (Member('b', 'player'),)}, actor='a', context=use.context()).evidence
    assert proof
    assert allocation(use, proof, 'CCR').permitted is True
    assert allocation(use, None, 'CCR').permitted is None
    assert allocation(replace(use, battlefield=CandidatePool((), True)), None, 'CCR').route is False
    assert allocation(use, proof, 'CCR', battlefield=CandidatePool((), True)).permitted is False
    assert allocation(replace(use, edge=exile, modes=('exile',)), proof, 'CCR').route is False
    assert allocation(replace(use, edge=exile, modes=('exile',)), None, 'CCR').permitted is True
    assert allocation(use, proof, 'CCR').permitted is True


def test_partial_battlefield_cannot_disprove_control_or_bind_another_occurrence():
    graph, (mana, _) = modal()
    use = action_values(graph, mana, identity='one', actor='a', chosen_x=None, modes=('mana', 'exile'))
    for pool, expected in [
        (CandidatePool((), True), False),
        (CandidatePool((), False), None),
        (CandidatePool((replace(COMMANDER, position=None),), True), None),
        (CandidatePool((replace(COMMANDER, token=None),), True), None),
        (CandidatePool((replace(COMMANDER, controller=None),), True), None),
        (CandidatePool((replace(COMMANDER, identity='0'),), True), False),
        (CandidatePool((COMMANDER,)), True),
    ]:
        choice = replace(use, battlefield=pool)
        assert (
            graph.participants(mana, {'rival': (Member('b', 'player'),)}, actor='a', context=choice.context()).possible
            is expected
        )
    with pytest.raises(ValueError):
        replace(use, battlefield=CandidatePool((COMMANDER, replace(COMMANDER, controller='b'))))
    with pytest.raises(ValueError):
        replace(use, kicker_count=1)


def test_transfer_does_not_authorize_unrepresented_delayed_tokens():
    from pipeline.transforms.strategy.direct_graph import compile_card

    graph, edge = switched(True)
    source = graph.cards[0]
    full = source['oracle_text'] + (
        ' At the beginning of the next upkeep, create a 4/4 white Bird Soldier creature token with flying '
        'for each creature returned to your hand this way.'
    )
    keyword = dict(BASE, keyword={'name': 'kicker', 'clause': 'Kicker {2}{W}{W}'})
    result = compile_card(
        packet(edge.declaration, keywords=[keyword]), full.splitlines(), dict(source, oracle_text=full), 0
    )
    assert any(d.code == 'line-coverage' and d.expected == 'token-created' for d in result.diagnostics)


def test_conditional_citation_and_supplier_are_required():
    from pipeline.transforms.strategy.direct_graph import compile_card

    graph, edge = switched()
    source = graph.cards[0]
    action = edge.declaration
    keyword = dict(BASE, keyword={'name': 'kicker', 'clause': 'Kicker {2}{W}'})
    for keywords, text in [
        ([], source['oracle_text']),
        ([keyword], source['oracle_text'].replace('If this spell was kicked', 'If you control a creature')),
    ]:
        compiled = compile_card(packet(action, keywords=keywords), text.splitlines(), dict(source, oracle_text=text), 0)
        assert 2 in compiled.gaps
        assert not any(e.selection_id for e in compiled.abilities)


def test_multikicker_multiplicity_changes_only_the_additional_price():
    graph = storm()
    edge = player(graph)
    for count, units in [(0, 'CRR'), (2, 'CCCRR')]:
        use = action_values(graph, edge, actor='a', identity='one', chosen_x=1, kicker_count=count)
        group = tuple(Member(key, 'player') for key in 'bcd'[: count + 1])
        proof = graph.participants(edge, {'victims': group}, actor='a', context=use.context()).evidence
        assert proof
        assert allocation(use, proof, units).permitted is True
        assert allocation(use, proof, units, increase=1).paid is False
        assert allocation(use, proof, 'C' + units, increase=1).permitted is True
        assert allocation(use, proof, units[1:], reduction=1).permitted is True
        assert allocation(use, None, units).permitted is None
    for invalid in (-1, True):
        with pytest.raises(ValueError):
            action_values(graph, edge, actor='a', identity='one', chosen_x=1, kicker_count=invalid)


def test_another_graph_or_missing_cast_id_cannot_supply_elections():
    graph = storm()
    edge = player(graph)
    other = storm()
    choice = action_values(other, player(other), actor='a', identity='one', chosen_x=2, kicker_count=1)
    group = {'victims': (Member('b', 'player'), Member('c', 'player'))}
    assert graph.participants(edge, group, actor='a', context=choice.context()).possible is False
    local = replace(choice, graph=graph, edge=edge)
    missing = replace(local.context(), facts={'actor': 'a'})
    assert graph.participants(edge, group, actor='a', context=missing).possible is None
    assert graph.participants(edge, group, actor='a', context=local.context()).possible is True


def test_an_allocation_without_a_mode_election_proves_only_payment():
    graph, _ = modal()
    action = Cast(
        kind='cast', subject='0', actor='a', origin='hand', origin_player='a', mana_value=None, permanent_spell=False
    )
    pending = Observation('spell-cast', {'object': '0', 'caster': 'a', 'actor': 'you', 'cast_id': 'one'}, {})
    result = assess(graph, action, (), pending, ('C', 'C', 'R'), timing=True)
    assert result.paid is True and result.route is None
