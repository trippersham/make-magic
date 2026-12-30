"""A payment must bind distinct eligible permanents across its entire selection."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.participant_assignments import Member, ParticipantEvidence
from pipeline.transforms.strategy.tests.test_ability_compiler import ref
from pipeline.transforms.strategy.tests.test_wc_offer_guards import (
    BASE,
    SAC,
    Observation,
    Selector,
    activate,
    card,
    check,
    deck,
    offer,
    sacrifice,
)
from pipeline.transforms.strategy.tests.test_wc_payment_contract import CHOSEN, OTHER, SECOND, accept

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Requires the canonical direct contract')


def _paid(graph, price, proposal, expected):
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    move = Observation(
        'draw-a-card', {'object': 'you', 'actor': 'you', 'cast_id': 'first', 'caster': 'a'}, proposal.objects
    )
    result = graph.replace_pending(draw, move, [], payments=[proposal])
    assert result.permitted is expected
    assert bool(result.observed) is (expected is True)
    assert graph.bind_pending(price, proposal)[0] is expected
    cast = check(graph, 'G', spent=1, origin='hand', extras=[proposal])
    assert cast.route is True and cast.paid is expected and cast.permitted is expected


@pytest.mark.parametrize(('count', 'noun'), [(3, 'three creatures'), (4, 'four creatures')])
def test_number_is_not_an_assignment(count, noun):
    graph = offer('required', noun, count=count)
    assert not graph.gaps
    (price,) = graph.payment_components
    members = tuple(Member(name, 'object', zone='battlefield', controller='you') for name in 'abcd'[:count])
    objects = {name: {'type_line': 'Creature'} for name in 'abcd'}
    facts = {
        'object': 'a',
        'object_controller': 'you',
        'actor': 'you',
        'cast_id': 'first',
        'caster': 'a',
        'origin': 'battlefield',
    }
    proposal = Observation(SAC, facts, objects, producer_key=price.key)
    _paid(graph, price, proposal, None)
    _paid(graph, price, replace(proposal, facts=dict(facts, quantity=count)), None)
    _paid(graph, price, replace(proposal, facts=dict(facts, quantity=1)), False)
    group = ParticipantEvidence(price, {'object': members}, {}, 'you')
    full = replace(proposal, participants=group)
    _paid(graph, price, full, True)
    projection = {k: v for k, v in facts.items() if k not in ('object', 'object_controller')}
    _paid(graph, price, replace(full, facts=projection), True)
    _paid(graph, price, replace(full, participants=replace(group, actor='opponent')), False)
    _paid(graph, price, replace(full, objects={k: v for k, v in objects.items() if k != 'c'}), None)
    for selected, expected in [
        (members[:-1], None),
        ((*members[:-1], members[0]), False),
        ((*members[:-1], replace(members[-1], controller='opponent')), False),
        ((*members[:-1], replace(members[-1], controller=None)), None),
        ((*members[:-1], replace(members[-1], zone='graveyard')), False),
        ((*members[:-1], replace(members[-1], kind='player')), False),
        ((*members, Member('extra', 'object', controller='you', zone='battlefield')), False),
    ]:
        proof = replace(group, assignments={'object': selected})
        _paid(graph, price, replace(proposal, participants=proof), expected)
    _paid(graph, price, replace(full, objects=objects | {'c': {'type_line': 'Land'}}), False)
    _paid(graph, price, replace(full, participants=replace(group, edge=replace(price))), False)
    _paid(graph, price, replace(full, facts=dict(facts, second='c')), False)
    _paid(graph, price, full, True)


def test_pair_requires_both_controllers_and_neither_member_can_pay_twice():
    line = 'Sacrifice this creature and two creatures: Draw a card.'
    price = dict(BASE, events=[{'event': SAC, 'subject': ref('self')}, sacrifice(quantity=2)])
    graph = deck((card('Engine', 'Creature', line), accept(activate(price))))
    assert not graph.gaps
    own, group = graph.payment_components
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    objects = {key: {'type_line': 'Creature'} for key in (own.object_id, 'a', 'b')}
    facts = {'actor': 'you', 'object_controller': 'you', 'origin': 'battlefield'}
    effect = Observation('draw-a-card', {'actor': 'you', 'object': 'you'}, objects)
    fee = Observation(SAC, dict(facts, object=own.object_id), objects, producer_key=own.key)
    for first, second, expected in [
        ('a', 'b', True),
        (own.object_id, 'a', False),
        ('a', own.object_id, False),
        ('a', 'a', False),
        ('a', 'b', True),
    ]:
        props = dict(facts, object=first, second=second, second_controller='you')
        pair = Observation(SAC, props, objects, producer_key=group.key)
        for payments in ([fee, pair], [pair, fee]):
            assert graph.replace_pending(draw, effect, [], payments=payments).permitted is expected
        if expected is True:
            for missing in ('object_controller', 'second_controller'):
                evidence = replace(pair, facts={k: v for k, v in props.items() if k != missing})
                assert graph.replace_pending(draw, effect, [], payments=[fee, evidence]).permitted is None


def test_payment_prohibition_observes_each_sacrifice():
    from pipeline.transforms.strategy.tests.test_ability_compiler import packet, trigger
    from pipeline.transforms.strategy.tests.test_wc_participant_contract import STATIC
    from pipeline.transforms.strategy.tests.test_wc_participant_contract import effect as result

    price = dict(BASE, events=[sacrifice(quantity=2)])
    source = card('Source', 'Artifact', 'Sacrifice two creatures: Draw a card.')
    line = "Artifacts can't be sacrificed."
    rule = {
        'kind': 'pending',
        'clause': line,
        'match': trigger(SAC, actor='either', fragment='t:artifact')['match'],
        'disposition': {'kind': 'prohibit'},
    }
    ban = card('Rule', 'Enchantment', line), packet(dict(STATIC, effects=[result(replace=rule)]))
    graph = deck((source, accept(activate(price))), ban)
    assert not graph.gaps
    (charge,) = graph.payment_components
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    for key, expected in [(None, True), ('b', False), ('a', False), (None, True)]:
        cards = {name: {'type_line': 'Artifact Creature' if name == key else 'Creature'} for name in ('a', 'b')}
        facts = {'object': 'a', 'second': 'b', 'actor': 'you', 'object_controller': 'you', 'second_controller': 'you'}
        payment = Observation(SAC, facts, cards, producer_key=charge.key)
        effect = Observation('draw-a-card', {'actor': 'you', 'object': 'you'}, cards)
        assert graph.replace_pending(draw, effect, graph.modifiers, payments=[payment]).permitted is expected
        assert graph.replace_pending(charge, payment, graph.modifiers).permitted is expected


@pytest.mark.parametrize('route', ['required', 'optional', 'activated', 'contingent'])
def test_proven_singleton_never_draws_a_partner_from_sibling_evidence(route):
    for count in (1, None, 1):
        graph = offer(route, 'a creature', count=count)
        assert not graph.gaps
        (price,) = graph.payment_components
        (draw,) = graph.select(Selector(0, 'draw-a-card'))
        objects = {'a': {'type_line': 'Creature'}, 'b': {'type_line': 'Creature'}}
        move = Observation('draw-a-card', {'object': 'you', 'actor': 'you'}, objects)
        facts = {'actor': 'you', 'object': 'a', 'object_controller': 'you', 'origin': 'battlefield'}
        for n, valid in ((1, True), (0, False), (2, False), (1, True)):
            fee = Observation(SAC, dict(facts, quantity=n), objects, producer_key=price.key)
            assert graph.bind_pending(price, fee)[0] is valid
            result = graph.replace_pending(draw, move, [], payments=[fee])
            assert result.permitted is valid and bool(result.observed) is valid
        assert price.quantity == 1
    for guard in (SECOND, dict(SECOND, slot='object', condition='event.object != event.second')):
        graph = offer(route, 'a creature', guard, count=None)
        assert graph.gaps and not graph.payment_components and not graph.select(Selector(0, 'draw-a-card'))


def test_proposed_singleton_matches_control_and_identity_across_payment_consumers():
    graph = offer('required', 'a creature', count=None)
    (price,) = graph.payment_components
    objects = {'a': {'type_line': 'Creature'}, 'b': {'type_line': 'Creature'}}
    facts = {'object': 'a', 'actor': 'you', 'origin': 'battlefield', 'cast_id': 'first', 'caster': 'a'}
    fee = Observation(SAC, facts, objects, producer_key=price.key)
    _paid(graph, price, fee, None)
    for controller, expected in (('you', True), (None, None), ('opponent', False), ('you', True)):
        _paid(graph, price, replace(fee, facts=dict(facts, object_controller=controller)), expected)
    member = Member('a', 'object', zone='battlefield', controller='you')
    proof = ParticipantEvidence(price, {'object': (member,)}, {}, 'you')
    typed = replace(fee, participants=proof, facts={k: v for k, v in facts.items() if k != 'object'})
    _paid(graph, price, typed, True)
    _paid(
        graph,
        price,
        replace(typed, participants=replace(proof, assignments={'object': (member, replace(member, identity='b'))})),
        False,
    )
    _paid(graph, price, replace(typed, facts=dict(facts, object='b', object_controller='you')), False)
    _paid(graph, price, typed, True)


def test_one_member_can_participate_without_proving_an_entire_variable_payment():
    price_text = 'Sacrifice X Treasures'
    source = card('Engine', 'Artifact', price_text + ': Draw a card.')
    cost = dict(BASE, events=[sacrifice(quantity=None, fragment='t:treasure')])
    document = accept(dict(activate(cost), conditions=[price_text]))
    graph = deck((source, document))
    assert not graph.gaps
    (price,) = graph.payment_components
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    assert price.quantity is None and price.output
    objects = {key: {'type_line': 'Artifact — Treasure'} for key in 'abc'}
    selected = tuple(Member(key, 'object', zone='battlefield', controller='you') for key in objects)
    typed = ParticipantEvidence(price, {'object': selected}, {}, 'you')
    move = Observation('draw-a-card', {'object': 'you', 'actor': 'you'}, objects)
    facts = {'object': 'a', 'actor': 'you', 'object_controller': 'you', 'origin': 'battlefield'}
    fee = Observation(SAC, dict(facts, x=3), objects, producer_key=price.key)
    assert fee.check(price.output, holder=price.object_id, producer=True) is True
    for proposal, expected in (
        (fee, None),
        (replace(fee, participants=typed), True),
        (replace(fee, facts=dict(facts, x=3, quantity=1), participants=typed), False),
        (replace(fee, facts=facts, participants=typed), None),
        (replace(fee, facts=dict(facts, x=0)), False),
        (replace(fee, facts=dict(facts, x=1)), True),
        (replace(fee, participants=typed), True),
    ):
        assert graph.bind_pending(price, proposal)[0] is expected
        outcome = graph.replace_pending(draw, move, [], payments=[proposal])
        assert outcome.permitted is expected
        assert bool(outcome.observed) is (expected is True)


@pytest.mark.parametrize('count', [1, 2, 3, 4])
@pytest.mark.parametrize('condition', ['event.chosen_type', 'event.chosen_type && candidate.owner == actor.identity'])
def test_each_sacrifice_must_be_of_the_chosen_type(count, condition):
    phrase = 'Sacrifice X creatures of the chosen type'
    source = card('Engine', 'Artifact', phrase + ': Draw a card.')
    cost = dict(BASE, events=[sacrifice(dict(CHOSEN, condition=condition), quantity=None)])
    graph = deck((source, accept(dict(activate(cost), conditions=[phrase]))))
    assert not graph.gaps
    (price,) = graph.payment_components
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    objects = {key: {'type_line': 'Creature'} for key in 'abcd'[:count]}
    move = Observation('draw-a-card', {'actor': 'you', 'object': 'you'}, objects)
    facts = {'actor': 'you', 'object': 'a', 'origin': 'battlefield', 'quantity': count, 'x': count}
    # The named object's owner check stays on the first role. Type is group-wide.
    members = tuple(
        Member(
            key,
            'object',
            controller='you',
            owner='you' if key == 'a' else 'opponent',
            zone='battlefield',
            facts={'chosen_type': True},
        )
        for key in objects
    )
    for index in range(count):
        for expected in (True, False, None, True):
            evidence = {} if expected is None else {'chosen_type': expected}
            changed = list(members)
            changed[index] = replace(members[index], facts=evidence)
            proof = ParticipantEvidence(price, {'object': tuple(changed)}, {}, 'you')
            fee = Observation(SAC, facts, objects, producer_key=price.key, participants=proof)
            assert graph.bind_pending(price, fee)[0] is expected, index
            assert graph.replace_pending(price, fee, []).permitted is expected
            result = graph.replace_pending(draw, move, [], payments=[fee])
            assert result.permitted is expected
            assert bool(result.observed and result.observed.completed) is (expected is True)


@pytest.mark.parametrize('assigned', [True, False])
@pytest.mark.parametrize(
    ('guard', 'singleton'),
    [
        (dict(SECOND, fragment='t:creature', condition='event.object != event.second'), None),
        (dict(OTHER, condition='event.object != event.second'), None),
        (dict(OTHER, condition='event.second_controller == "you"'), None),
        (dict(OTHER, condition='event.object == "a" || event.second_controller == "you"'), True),
    ],
)
def test_a_variable_price_cannot_read_a_partner_outside_the_selected_group(assigned, guard, singleton):

    phrase = 'Sacrifice X creatures'
    source = card('Engine', 'Artifact', phrase + ': Draw a card.')
    price = dict(BASE, events=[sacrifice(guard, quantity=None)])
    graph = deck((source, accept(dict(activate(price), conditions=[phrase]))))
    assert not graph.gaps
    (charge,) = graph.payment_components
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    members = tuple(Member(k, 'object', controller='you', zone='battlefield') for k in 'ab')
    objects = {key: {'type_line': 'Creature'} for key in 'ab'}
    move = Observation('draw-a-card', {'actor': 'you', 'object': 'you'}, objects)
    for count in (2, 1, 2):
        proof = ParticipantEvidence(charge, {'object': members[:count]}, {}, 'you') if assigned else None
        facts = {'actor': 'you', 'object': 'a', 'object_controller': 'you', 'origin': 'battlefield', 'x': count}
        if count == 2:
            facts.update(second='b', second_controller='you')
        for stray in (
            {},
            {'second': 'b'},
            {'second_controller': 'you'},
            {'second': 'b', 'second_controller': 'you'},
            {},
        ):
            fee = Observation(SAC, facts | stray, objects, producer_key=charge.key, participants=proof)
            expected = True if count == 2 else singleton
            valid, bound = graph.bind_pending(charge, fee)
            assert valid is expected
            if count == 1:
                assert bound.facts.get('second') is None and bound.facts.get('second_controller') is None
            assert graph.replace_pending(charge, fee, []).permitted is expected
            result = graph.replace_pending(draw, move, [], payments=[fee])
            assert result.permitted is expected
            assert bool(result.observed) is (expected is True)


@pytest.mark.parametrize('route', ['required', 'optional'])
def test_cast_spell_is_not_available_to_pay_its_own_cost(route):
    graph = offer(route, 'three permanents', count=3, fragment='')
    (price,) = graph.payment_components
    objects = {key: {'type_line': 'Creature'} for key in 'abc'} | {price.object_id: graph._cards[0]}
    facts = {'actor': 'you', 'cast_id': 'first', 'caster': 'a'}
    for index in range(3):
        for identity, expected in [('abc'[index], True), (price.object_id, False), (None, None), ('abc'[index], True)]:
            names = list('abc')
            names[index] = identity
            members = tuple(Member(k, 'object', zone='battlefield', controller='you') for k in names)
            group = ParticipantEvidence(price, {'object': members}, {}, 'you')
            fee = Observation(SAC, facts, objects, producer_key=price.key, participants=group)
            if route == 'required':
                _paid(graph, price, fee, expected)
            assert graph.bind_pending(price, fee)[0] is expected
            assert graph.replace_pending(price, fee, []).permitted is expected


@pytest.mark.parametrize(('index', 'slot'), [(0, 'object_controller'), (1, 'second_controller')])
def test_each_member_uses_only_its_own_supplied_controller(index, slot):
    graph = offer('required', 'three creatures', count=3)
    (price,) = graph.payment_components
    members = [Member(k, 'object', controller='you', zone='battlefield') for k in 'abc']
    members[index] = replace(members[index], controller=None)
    objects = {key: {'type_line': 'Creature'} for key in 'abc'}
    evidence = ParticipantEvidence(price, {'object': tuple(members)}, {}, 'you')
    for controller, expected in [('opponent', False), (None, None), ('you', True)]:
        facts = {'actor': 'you', 'cast_id': 'first', 'caster': 'a', 'object': 'a', 'second': 'b', slot: controller}
        proposal = Observation(SAC, facts, objects, producer_key=price.key, participants=evidence)
        _paid(graph, price, proposal, expected)


@pytest.mark.parametrize('provision', [True, False])
@pytest.mark.parametrize('scope', ['payment', 'result', 'both', 'partial'])
def test_shared_x_binds_each_selected_sacrifice(provision, scope):
    from pipeline.transforms.strategy.action_values import action_values
    from pipeline.transforms.strategy.tests.test_wc_payment_contract import effect
    from pipeline.transforms.strategy.tests.test_wc_payment_occurrence import listener

    clause = 'Sacrifice X artifacts'
    mana = '{R}' if provision else '{X}'
    source = card('Device', 'Artifact', f'{mana}, {clause}: Draw a card.')
    cost = dict(BASE, mana=mana, events=[sacrifice(quantity=None, fragment='t:artifact')])
    row = activate(cost)
    if provision:
        rule = {
            'kind': 'activation-sacrifice-count',
            'clause': clause,
            'amount': {'from': 'action', 'property': 'chosen_x'},
        }
        row['effects'].append(effect(provision=rule))
    else:
        row['conditions'] = [clause]
    graph = deck((source, accept(row)), listener('sacrifice an artifact', SAC, fragment='t:artifact'))
    assert not graph.gaps
    (price,) = graph.payment_components
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    (watch,) = graph.select(Selector(1, 'draw-a-card'))
    chosen = action_values(graph, price, identity='first', actor='you', chosen_x=2)
    assert chosen.owns(graph, draw)
    unknown = replace(chosen, chosen_x=None)
    attached = chosen if scope in ('payment', 'both') else unknown if scope == 'partial' else None
    objects = {name: {'type_line': 'Artifact'} for name in 'abc'}
    members = tuple(Member(name, 'object', zone='battlefield', controller='you') for name in objects)
    common = {'actor': 'you', 'activation_id': 'first'}
    move = Observation(
        'draw-a-card', dict(common, object='you'), objects, announcement=None if scope == 'payment' else chosen
    )
    for count, reported, local, whole in [
        (2, 2, True, True),
        (1, 1, True, False),
        (3, 3, True, False),
        (1, 2, False, False),
        (2, None, None, True),
        (1, None, None, False),
        (2, 2, True, True),
    ]:
        proof = ParticipantEvidence(price, {'object': members[:count]}, {}, 'you')
        facts = dict(common, quantity=count)
        if reported is not None:
            facts['x'] = reported
        fee = Observation(SAC, facts, objects, producer_key=price.key, participants=proof, announcement=attached)
        component = local if scope in ('result', 'partial') else whole
        assert graph.bind_pending(price, fee)[0] is component
        payment = graph.replace_pending(price, fee, [])
        assert payment.permitted is component
        assert graph.matches_outcome(watch, payment) is component
        dependent = graph.replace_pending(draw, move, [], payments=[fee])
        assert dependent.permitted is whole
        assert bool(dependent.observed and dependent.observed.completed) is whole
        assert facts.get('x') == reported
