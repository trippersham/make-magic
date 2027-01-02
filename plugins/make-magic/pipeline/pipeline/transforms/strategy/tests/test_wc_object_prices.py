"""Each object in a payment must meet the same printed price."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member, ParticipantEvidence
from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ, card, packet
from pipeline.transforms.strategy.tests.test_cost_events import BASE, TAP
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_offer_guards import CHARGE, CHOSEN, OTHER, offer
from pipeline.transforms.strategy.tests.test_wc_payment_ban import check
from pipeline.transforms.strategy.tests.test_wc_payment_contract import activate

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Requires the canonical direct contract')
EXILE = 'card-exiled'
RETURN = 'permanent-returned'
OBJECTS = {key: {'type_line': 'Creature'} for key in 'abc'}
FIELD = dict(OBJ, controller='you', zone='battlefield', fragment='t:creature')


def _activation(text, *events):
    source = card('Device', 'Artifact Creature', f'{text}: Draw a card.')
    graph = deck((source, packet(activate(dict(BASE, events=list(events))))))
    assert not graph.gaps and not graph.incomplete
    return graph


def _move(event, quantity):
    count = {None: 'a', 1: 'a', 2: 'two', 3: 'three'}[quantity]
    plural = quantity in (2, 3)
    if event == EXILE:
        text = f'Exile {count} creature card{"s" if plural else ""} from your graveyard'
        subject = dict(FIELD, zone='graveyard')
    else:
        noun = 'creatures' if plural else 'creature'
        destination = "their owners' hands" if plural else "its owner's hand"
        text = f'Return {count} {noun} you control to {destination}'
        subject = FIELD
    return _activation(text, {'event': event, 'subject': subject, 'quantity': quantity})


def _verify(graph, proposal, expected, *siblings):
    price = graph.payment_components[-1]
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    move = Observation('draw-a-card', {'actor': 'you', 'object': 'you'}, proposal.objects)
    assert graph.bind_pending(price, proposal)[0] is expected
    assert graph.replace_pending(price, proposal, []).permitted is expected
    result = graph.replace_pending(draw, move, [], payments=[*siblings, proposal])
    assert result.permitted is expected
    assert bool(result.observed and result.observed.completed) is (expected is True)
    if price.casting:
        assert check(graph, 'G', spent=1, origin='hand', extras=[proposal]).permitted is expected


@pytest.mark.parametrize('event', [EXILE, RETURN])
@pytest.mark.parametrize('quantity', [1, None])
def test_fixed_move_checks_one_card_in_the_right_zone(event, quantity):
    graph = _move(event, quantity)
    (price,) = graph.payment_components
    if event == EXILE:
        facts = {'origin': 'graveyard', 'object_owner': 'you', 'object_controller': 'opponent'}
        key = 'object_owner'
    else:
        facts = {'origin': 'battlefield', 'object_controller': 'you', 'object_owner': 'opponent'}
        key = 'object_controller'
    for delta, expected in [
        ({}, True),
        ({'amount': 0}, False),
        ({'quantity': 2}, False),
        ({key: 'opponent'}, False),
        ({key: None}, None),
        ({'origin': None}, None),
        ({'origin': 'hand'}, False),
        ({'quantity': 1}, True),
    ]:
        proposal = Observation(event, dict(facts, object='a', actor='you') | delta, OBJECTS, producer_key=price.key)
        _verify(graph, proposal, expected)


@pytest.mark.parametrize('event', [EXILE, RETURN])
@pytest.mark.parametrize('quantity', [2, 3])
def test_every_member_must_independently_meet_the_price(event, quantity):
    graph = _move(event, quantity)
    (price,) = graph.payment_components
    if event == EXILE:
        first = Member('a', 'object', owner='you', zone='graveyard')
        conflicts = [({'owner': 'opponent'}, False), ({'owner': None}, None), ({'token': True}, False)]
    else:
        first = Member('a', 'object', controller='you', owner='opponent', zone='battlefield')
        conflicts = [({'controller': 'opponent'}, False), ({'controller': None}, None)]
    group = tuple(replace(first, identity=key) for key in 'abc'[:quantity])
    objects = OBJECTS | {price.object_id: {'type_line': 'Artifact Creature'}, 'land': {'type_line': 'Land'}}
    facts = {'actor': 'you', 'quantity': quantity}
    proof = ParticipantEvidence(price, {'object': group}, {}, 'you')
    proposal = Observation(event, facts, objects, producer_key=price.key, participants=proof)
    _verify(graph, proposal, True)
    for members, expected in [(group[:-1], None), ((*group, replace(first, identity='extra')), False)]:
        _verify(graph, replace(proposal, participants=replace(proof, assignments={'object': members})), expected)
    for index, member in enumerate(group):
        for changes, expected in [
            *conflicts,
            ({'identity': group[index - 1].identity}, False),
            ({'identity': 'land'}, False),
            ({'identity': 'unknown'}, None),
            ({'identity': price.object_id}, event == RETURN),
            ({'zone': 'hand'}, False),
            ({'zone': None}, None),
            ({'kind': 'player'}, False),
        ]:
            selected = list(group)
            selected[index] = replace(member, **changes)
            evidence = replace(proof, assignments={'object': tuple(selected)})
            _verify(graph, replace(proposal, participants=evidence), expected)
    _verify(graph, proposal, True)


@pytest.mark.parametrize('event', [EXILE, RETURN])
def test_scalar_count_cannot_supply_a_second_object_or_its_evidence(event):
    graph = _move(event, 2)
    (price,) = graph.payment_components
    if event == EXILE:
        first = {'object_owner': 'you', 'origin': 'graveyard'}
        second = {'second_owner': 'you', 'second_origin': 'graveyard'}
        key = 'second_owner'
    else:
        first = {'object_controller': 'you', 'origin': 'battlefield'}
        second = {'second_controller': 'you', 'second_origin': 'battlefield'}
        key = 'second_controller'
    facts = dict(first, object='a', actor='you', quantity=2)
    proposal = Observation(event, facts, OBJECTS | {'land': {'type_line': 'Land'}}, producer_key=price.key)
    pair = dict(facts, second='b', **second)
    for supplied, expected in [
        (pair, True),
        (facts, None),
        (dict(pair, second='a'), False),
        (dict(pair, second='land'), False),
        (dict(pair, second_origin=None), None),
        (pair | {key: None}, None),
        (pair | {key: 'opponent'}, False),
        (pair, True),
    ]:
        _verify(graph, replace(proposal, facts=supplied), expected)


@pytest.mark.parametrize('route', ['activated', 'required', 'contingent'])
@pytest.mark.parametrize('field', ['object_owner', 'chosen_type', 'object_controller'])
def test_member_and_observed_predicate_must_agree(route, field):
    if field == 'chosen_type':
        graph = offer(route, CHARGE, CHOSEN)
        good, bad = True, False
    else:
        guard = dict(
            OTHER,
            condition='event.controller == event.actor'
            if field == 'object_controller'
            else 'candidate.owner == actor.identity',
        )
        graph = offer(route, 'a creature', guard)
        good, bad = 'you', 'opponent'
    assert not graph.gaps
    (price,) = graph.payment_components
    for typed, observed, expected in [
        (good, good, True),
        (bad, good, False),
        (good, bad, False),
        (good, None, True),
        (bad, None, False),
        (None, None, None),
        (good, good, True),
    ]:
        member = Member(
            'a',
            'object',
            zone='battlefield',
            controller=typed if field == 'object_controller' else 'you',
            owner=typed if field == 'object_owner' else 'you',
            facts={'chosen_type': typed} if field == 'chosen_type' else {},
        )
        proof = ParticipantEvidence(price, {'object': (member,)}, {}, 'you')
        facts = {'actor': 'you', 'cast_id': 'first', 'caster': 'a', field: observed}
        proposal = Observation('permanent-sacrificed', facts, OBJECTS, producer_key=price.key, participants=proof)
        _verify(graph, proposal, expected)


@pytest.mark.parametrize('symbol', [True, False])
def test_only_a_source_tap_reserves_the_source(symbol):
    tap = {'event': 'became-tapped', 'subject': dict(FIELD, fragment='t:artifact'), 'symbol': None, 'quantity': 1}
    line = 'Tap an untapped artifact you control'
    graph = _activation('{T}, ' + line, TAP, tap) if symbol else _activation(line, tap)
    selected = graph.payment_components[-1]
    objects = {key: {'type_line': 'Artifact'} for key in ('a', selected.object_id)}
    facts = {'actor': 'you', 'object_controller': 'you', 'origin': 'battlefield', 'tapped': False}
    self_tap = Observation(
        'became-tapped', dict(facts, object=selected.object_id), objects, producer_key=graph.payment_components[0].key
    )
    for obj, expected in [('a', True), (selected.object_id, not symbol), ('a', True)]:
        paid = Observation('became-tapped', dict(facts, object=obj), objects, producer_key=selected.key)
        _verify(graph, paid, expected, *([self_tap] if symbol else []))


@pytest.mark.parametrize('field', ['controller', 'object_controller', 'object_owner'])
def test_conflicting_member_facts_cannot_override_a_payment_role(field):
    graph = offer('activated', 'a creature', dict(OTHER, condition='candidate.owner == actor.identity'))
    (price,) = graph.payment_components
    facts = {'actor': 'you', 'object': 'a', 'object_controller': 'you', 'object_owner': 'you'}
    for value, expected in [('you', True), ('opponent', False), ('you', True)]:
        member = Member('a', 'object', controller='you', owner='you', facts={field: value})
        proof = ParticipantEvidence(price, {'object': (member,)}, {}, 'you')
        proposed = Observation('permanent-sacrificed', facts, OBJECTS, producer_key=price.key, participants=proof)
        _verify(graph, proposed, expected)


@pytest.mark.parametrize('event', [EXILE, RETURN])
def test_payment_cannot_hide_a_conflicting_observation_in_an_assignment(event):
    graph = _move(event, 2)
    (price,) = graph.payment_components
    if event == EXILE:
        first = Member('a', 'object', zone='graveyard', owner='you')
        conflicts = [{'second_token': True}, {'second_owner': 'opponent'}, {'token': True}]
    else:
        first = Member('a', 'object', zone='battlefield', controller='you', owner='opponent')
        conflicts = [{'owner': 'you'}, {'second_controller': 'opponent'}, {'second_owner': 'you'}]
    members = (first, replace(first, identity='b'))
    proof = ParticipantEvidence(price, {'object': members}, {}, 'you')
    for changes in [{}, *conflicts, {}]:
        proposal = Observation(event, {'actor': 'you', **changes}, OBJECTS, participants=proof, producer_key=price.key)
        _verify(graph, proposal, not changes)


def test_second_card_cannot_borrow_the_first_cards_relative_owner():
    graph = _move(EXILE, 2)
    (price,) = graph.payment_components
    first = Member('a', 'object', zone='graveyard', owner='you')
    for owner, expected in [('you', True), ('Ada', None), ('opponent', False), ('you', True)]:
        members = (first, replace(first, identity='b', owner=owner))
        proof = ParticipantEvidence(price, {'object': members}, {}, 'you')
        proposal = Observation(EXILE, {'actor': 'you'}, OBJECTS, participants=proof, producer_key=price.key)
        _verify(graph, proposal, expected)


@pytest.mark.parametrize('role', ['owner', 'object_owner', 'second_owner'])
def test_a_named_graveyard_owner_needs_a_seat_to_confirm_a_relative_owner(role):
    graph = _move(EXILE, 2)
    (price,) = graph.payment_components
    for typed, observed, expected in [
        ('you', 'you', True),
        ('you', 'Ada', None),
        ('Ada', 'you', None),
        ('Ada', 'Ben', False),
        ('opponent', 'Ada', False),
        ('you', 'you', True),
    ]:
        members = [Member(key, 'object', owner='you', zone='graveyard') for key in 'ab']
        index = 1 if role == 'second_owner' else 0
        members[index] = replace(members[index], owner=typed)
        proof = ParticipantEvidence(price, {'object': tuple(members)}, {}, 'you')
        proposal = Observation(
            EXILE, {'actor': 'you', role: observed}, OBJECTS, participants=proof, producer_key=price.key
        )
        _verify(graph, proposal, expected)


@pytest.mark.parametrize(
    ('field', 'correct', 'wrong'),
    [
        ('origin', 'battlefield', 'hand'),
        ('owner', 'you', 'opponent'),
        ('object_owner', 'you', 'opponent'),
        ('controller', 'you', 'opponent'),
        ('object_controller', 'you', 'opponent'),
    ],
)
def test_member_facts_cannot_disappear_when_the_corresponding_attribute_is_absent(field, correct, wrong):
    graph = offer('activated', 'a creature', dict(OTHER, condition='candidate.owner == actor.identity'))
    (price,) = graph.payment_components
    for top in (True, False):
        flat = {'actor': 'you', 'object': 'a'}
        if top:
            flat[field] = correct
        for value, expected in [(correct, True), (wrong, False), (correct, True)]:
            member = Member(
                'a',
                'object',
                controller=None if 'controller' in field else 'you',
                owner=None if 'owner' in field else 'you',
                facts={field: value},
            )
            proof = ParticipantEvidence(price, {'object': (member,)}, {}, 'you')
            fee = Observation('permanent-sacrificed', flat, OBJECTS, producer_key=price.key, participants=proof)
            _verify(graph, fee, expected)


@pytest.mark.parametrize('event', [EXILE, RETURN, 'permanent-sacrificed'])
def test_zone_evidence_belongs_to_each_member_of_a_group(event):
    if event == 'permanent-sacrificed':
        from pipeline.transforms.strategy.tests.test_wc_payment_contract import sacrifice

        graph = _activation('Sacrifice three creatures', sacrifice(quantity=3))
    else:
        graph = _move(event, 3)
    (price,) = graph.payment_components
    zone = 'graveyard' if event == EXILE else 'battlefield'
    group = [Member(k, 'object', controller='you', owner='you', zone=zone) for k in 'abc']
    for index, member in enumerate(group):
        for origin, expected in [
            (zone, True),
            ('hand', False),
            (None, True if event == 'permanent-sacrificed' else None),
            (zone, True),
        ]:
            altered = group.copy()
            altered[index] = replace(member, zone=None, facts={'origin': origin})
            proof = ParticipantEvidence(price, {'object': tuple(altered)}, {}, 'you')
            fee = Observation(event, {'actor': 'you'}, OBJECTS, producer_key=price.key, participants=proof)
            _verify(graph, fee, expected)
