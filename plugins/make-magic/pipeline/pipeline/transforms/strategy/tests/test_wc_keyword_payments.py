"""One keyword price binds its own amount and every participant before the spell can be cast."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import CastPaymentTotal, Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member, ParticipantEvidence
from pipeline.transforms.strategy.tests.test_ability_compiler import BASE, card, packet
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Requires the canonical direct contract')
SINGLE = 'Flashback—Sacrifice a creature.'
PAIR = 'Flashback—Sacrifice two creatures.'
LIFE = 'Flashback—{1}{U}, Pay 3 life.'
ESCAPE = 'Escape—{W}, Exile two other cards from your graveyard.'
EVOKE = 'Evoke—Exile a white card from your hand.'
WEB = 'Web-slinging {2}'
FIELD = {'object': 'one', 'origin': 'battlefield', 'object_controller': 'you'}
GRAVE = {'object': 'one', 'origin': 'graveyard', 'object_owner': 'you'}
HAND = {'object': 'one', 'origin': 'hand', 'object_owner': 'you'}
RETURN = dict(FIELD, tapped=True, destination='hand', object_owner='opponent')
CREATURE = {'type_line': 'Creature', 'colors': ['W']}
CAST = {'actor': 'you', 'cast_id': 'first', 'caster': 'a'}


def _price(clause, **facts):
    name = clause.partition('—')[0].split()[0].lower()
    source = card('Spell', 'Instant' if name == 'flashback' else 'Creature', clause, mana_cost='{1}')
    keyword = dict(BASE, line=1, keyword={'name': name, 'clause': clause})
    graph = deck((source, packet(keywords=[keyword])))
    assert not graph.gaps and not graph.incomplete
    (price,) = graph.payment_components
    assert price.output
    objects = {price.object_id: source, 'one': CREATURE, 'two': CREATURE, 'three': CREATURE}
    receipt = CastPaymentTotal('first', price.object_id, 'a', 0)
    fee = Observation(price.output.event, CAST | facts, objects, producer_key=price.key, cast_payment=receipt)
    return graph, fee


def _verify(graph, fee, expected, count):
    (price,) = graph.payment_components
    (cast,) = graph.select(Selector(0, 'spell-cast'))
    assert cast.output and cast.payment_id == price.payment_id
    facts = dict(CAST, object=price.object_id, origin=cast.output.origin or 'hand')
    move = Observation('spell-cast', facts, fee.objects, cast_payment=fee.cast_payment)
    valid, bound = graph.bind_pending(price, fee)
    paid = graph.replace_pending(price, fee, [])
    result = graph.replace_pending(cast, move, [], payments=[fee])
    assert (valid, paid.permitted, result.permitted) == (expected,) * 3
    for outcome in (paid, result):
        assert bool(outcome.observed and outcome.observed.completed) is (expected is True)
    if expected is True:
        assert paid.observed and paid.observed.facts['amount'] == bound.facts['amount'] == count


@pytest.mark.parametrize(
    ('clause', 'count', 'facts'),
    [
        (SINGLE, 1, FIELD),
        (PAIR, 2, dict(FIELD, second='two', second_controller='you')),
        (LIFE, 3, {'object': 'you'}),
        (ESCAPE, 2, dict(GRAVE, second='two', second_origin='graveyard', second_owner='you')),
        (EVOKE, 1, HAND),
        (WEB, 1, RETURN),
    ],
)
def test_keyword_supplies_the_count_without_trusting_the_proposal(clause, count, facts):
    graph, fee = _price(clause, **facts)
    for delta, expected in [
        ({'amount': count}, True),
        ({'amount': count - 1}, False),
        ({'amount': count + 1}, False),
        ({'quantity': count + 1}, False),
        ({'amount': count, 'quantity': count + 1}, False),
        ({'object': None}, None),
        ({}, True),
    ]:
        _verify(graph, replace(fee, facts=fee.facts | delta), expected, count)


@pytest.mark.parametrize(
    ('clause', 'facts', 'checks'),
    [
        (SINGLE, FIELD, [('object_controller', 'opponent')]),
        (
            PAIR,
            dict(FIELD, second='two', second_controller='you'),
            [('second_controller', 'opponent'), ('second', 'one')],
        ),
        (WEB, RETURN, [('origin', 'hand'), ('tapped', False), ('object_controller', 'opponent')]),
        (EVOKE, HAND, [('origin', 'graveyard'), ('object_owner', 'opponent')]),
        (
            ESCAPE,
            dict(GRAVE, second='two', second_origin='graveyard', second_owner='you'),
            [('second_origin', 'hand'), ('second_owner', 'opponent'), ('second', 'one')],
        ),
    ],
)
def test_keyword_requires_every_selected_role(clause, facts, checks):
    count = 2 if clause in (PAIR, ESCAPE) else 1
    graph, fee = _price(clause, amount=count, **facts)
    _verify(graph, fee, True, count)
    for field, bad in checks:
        for value, expected in [(bad, False), (None, None)]:
            _verify(graph, replace(fee, facts=fee.facts | {field: value}), expected, count)
    identity = 'second' if count == 2 else 'object'
    (price,) = graph.payment_components
    # Even without the spell's characteristics, its identity rules it out of every slot.
    other = {k: v for k, v in fee.objects.items() if k != price.object_id}
    _verify(graph, replace(fee, facts=fee.facts | {identity: price.object_id}, objects=other), False, count)
    if clause != ESCAPE:
        obj = facts[identity]
        wrong = {'type_line': 'Land', 'colors': ['R']}
        _verify(graph, replace(fee, objects=fee.objects | {obj: wrong}), False, count)
        _verify(graph, replace(fee, objects={k: v for k, v in fee.objects.items() if k != obj}), None, count)
    _verify(graph, fee, True, count)


@pytest.mark.parametrize(
    'clause', ['Escape—{W}, Exile three other cards from your graveyard.', 'Flashback—Sacrifice three creatures.']
)
def test_price_reaches_members_beyond_the_two_event_roles(clause):
    graph, fee = _price(clause, quantity=3)
    (price,) = graph.payment_components
    if clause.startswith('Escape'):
        first = Member('one', 'object', owner='you', zone='graveyard')
        conflicts = [
            ({'owner': 'opponent'}, False),
            ({'owner': None}, None),
            ({'token': True}, False),
            ({'owner': 'a'}, True),
            ({'owner': 'b'}, False),
        ]
    else:
        first = Member('one', 'object', controller='you', zone='battlefield')
        conflicts = [({'controller': 'opponent'}, False), ({'controller': None}, None)]
    group = (first, replace(first, identity='two'), replace(first, identity='three'))

    def check(members, expected):
        proof = ParticipantEvidence(price, {'object': members}, {}, 'you')
        _verify(graph, replace(fee, participants=proof), expected, 3)

    check(group, True)
    check(group[:-1], None)
    check((*group, replace(first, identity='extra')), False)
    for index, member in enumerate(group):
        for delta, expected in [
            *conflicts,
            ({'zone': 'hand'}, False),
            ({'identity': price.object_id}, False),
            ({'identity': group[index - 1].identity}, False),
            ({'identity': None}, None),
        ]:
            changed = list(group)
            changed[index] = replace(member, **delta)
            check(tuple(changed), expected)
    check(group, True)


@pytest.mark.parametrize('clause', [EVOKE, WEB])
def test_singleton_assignment_supplies_the_selected_object_and_its_state(clause):
    graph, fee = _price(clause)
    (price,) = graph.payment_components
    if clause == WEB:
        member = Member('one', 'object', controller='you', zone='battlefield', facts={'tapped': True})
        conflict = {'tapped': False}
    else:
        member = Member('one', 'object', owner='you', zone='hand')
        conflict = {'token': True}
    proof = ParticipantEvidence(price, {'object': (member,)}, {}, 'you')
    paid = replace(fee, participants=proof)
    _verify(graph, paid, True, 1)
    _verify(graph, replace(paid, facts=CAST | conflict), False, 1)
    extra = replace(proof, assignments={'object': (member, replace(member, identity='two'))})
    _verify(graph, replace(paid, participants=extra), False, 1)
    _verify(graph, replace(paid, participants=replace(proof, assignments={'object': ()})), None, 1)
    _verify(graph, paid, True, 1)


@pytest.mark.parametrize('clause', [EVOKE, ESCAPE])
def test_first_card_owner_evidence_survives_a_group_assignment(clause):
    zone = 'hand' if clause == EVOKE else 'graveyard'
    members = (Member('one', 'object', zone=zone),)
    if clause == ESCAPE:
        members += (Member('two', 'object', zone=zone, owner='you'),)
    graph, fee = _price(clause)
    (price,) = graph.payment_components
    proof = ParticipantEvidence(price, {'object': members}, {}, 'you')
    for extra, valid in (
        ({'owner': 'you'}, True),
        ({'owner': 'a'}, True),
        ({'origin_player': 'a'}, True),
        ({'owner': 'b'}, False),
        ({}, None),
        ({'object_owner': 'you'}, True),
    ):
        _verify(graph, replace(fee, facts=fee.facts | extra, participants=proof), valid, len(members))


def test_delve_requires_the_same_card_on_both_forms_of_evidence():
    from pipeline.transforms.strategy.tests.test_wc_payment_ban import check, offer

    graph, _ = _price('Delve')
    (price,) = graph.payment_components
    original = offer(graph, 'one', amount=1)
    for owner, identity, valid in [
        ('a', 'one', True),
        ('opponent', 'one', False),
        ('b', 'one', False),
        ('you', 'two', False),
        ('you', 'one', True),
    ]:
        group = (Member(identity, 'object', owner=owner, zone='graveyard'),)
        paid = replace(original, participants=ParticipantEvidence(price, {'object': group}, {}, 'you'))
        assert graph.bind_pending(price, paid)[0] is valid
        assert graph.replace_pending(price, paid, []).permitted is valid
        assert check(graph, paid, origin='hand').paid is valid


@pytest.mark.parametrize('method', ['Convoke', 'Improvise'])
def test_contribution_controller_matches_the_supplying_member(method):
    graph, fee = _price(method, object='one', origin='battlefield', object_controller='you', tapped=False, amount=1)
    (price,) = graph.payment_components
    cards = fee.objects | {'one': {'type_line': 'Artifact Creature'}}
    for actor, expected in (('you', True), ('opponent', False), ('you', True)):
        member = Member('one', 'object', controller=actor, zone='battlefield', facts={'tapped': False})
        proof = ParticipantEvidence(price, {'object': (member,)}, {}, 'you')
        paid = replace(fee, objects=cards, participants=proof)
        assert graph.bind_pending(price, paid)[0] is expected
        assert graph.replace_pending(price, paid, []).permitted is expected
