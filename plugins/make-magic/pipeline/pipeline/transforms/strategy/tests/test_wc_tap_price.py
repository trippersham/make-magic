"""A supplied tap price needs each permanent's state before payment."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import CandidatePool, Member, ParticipantEvidence
from pipeline.transforms.strategy.tests.test_ability_compiler import BASE as LINE
from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, OBJ, card, packet
from pipeline.transforms.strategy.tests.test_cost_events import BASE, TAP
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, effect
from pipeline.transforms.strategy.tests.test_wc_payment_ban import check
from pipeline.transforms.strategy.tests.test_wc_payment_contract import activate

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Requires the canonical direct contract')
EVENT = 'became-tapped'
CAST = {'cast_id': 'first', 'caster': 'a'}
FIELD = {'actor': 'you', 'object': 'a', 'origin': 'battlefield', 'object_controller': 'you', 'tapped': False}
CREATURES = {name: {'type_line': 'Creature'} for name in 'abc'}


def selection(count):
    subject = dict(OBJ, controller='you', zone='battlefield', fragment='t:creature')
    return dict(BASE, events=[{'event': EVENT, 'subject': subject, 'symbol': None, 'quantity': count}])


def spell(count=None, noun='an untapped creature'):
    text = f'As an additional cost to cast this spell, tap {noun} you control.\nDraw a card.'
    fee = {'id': 'fee', 'line': 1, 'optional': False, 'cost': selection(count)}
    row = dict(ACTION, kind='spell', participants=[], line=2, additional=fee, effects=[effect(DRAW)])
    return card('Offering', 'Instant', text, mana_cost='{G}'), packet(row)


def verify(graph, payment, expected):
    (tap,) = graph.payment_components
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    move = Observation('draw-a-card', dict(CAST, actor='you', object='you'), payment.objects)
    result = graph.replace_pending(draw, move, [], payments=[payment])
    assert result.permitted is expected
    assert bool(result.observed and result.observed.completed) is (expected is True)
    assert graph.bind_pending(tap, payment)[0] is expected
    assert graph.replace_pending(tap, payment, []).permitted is expected
    if tap.casting:
        cast = check(graph, 'G', spent=1, origin='hand', extras=[payment])
        assert cast.route is True and cast.paid is expected and cast.permitted is expected


def test_selected_tap_requires_raw_prepayment_evidence():
    graph = deck(spell())
    assert not graph.gaps
    (tap,) = graph.payment_components
    paid = Observation(EVENT, FIELD | CAST, CREATURES, producer_key=tap.key)
    verify(graph, paid, True)
    for field in FIELD:
        verify(graph, replace(paid, facts={k: v for k, v in paid.facts.items() if k != field}), None)
    for change, expected in [
        ({'origin': 'hand'}, False),
        ({'actor': 'opponent', 'object_controller': 'opponent'}, False),
        ({'controller': 'opponent'}, False),
        ({'object_controller': 'opponent'}, False),
        ({'tapped': True}, False),
        ({'tapped': 0}, None),
        ({'tapped': None, 'origin': 'graveyard'}, False),
        ({'object_owner': 'opponent'}, True),
    ]:
        verify(graph, replace(paid, facts=paid.facts | change), expected)
    verify(graph, paid, True)


def test_pair_does_not_borrow_the_first_permanents_state():
    source = card('Device', 'Artifact', 'Tap two untapped creatures you control: Draw a card.')
    graph = deck((source, packet(activate(selection(2)))))
    assert not graph.gaps
    (tap,) = graph.payment_components
    facts = dict(FIELD, second='b', second_controller='you')
    pair = Observation(EVENT, facts, CREATURES, producer_key=tap.key)
    verify(graph, pair, None)
    complete = dict(facts, second_tapped=False, second_origin='battlefield')
    for changes, expected in [
        ({}, True),
        ({'second_origin': None}, None),
        ({'second_origin': 'hand'}, False),
        ({'second_tapped': True}, False),
        ({'second_tapped': 0}, None),
        ({'second_controller': 'opponent'}, False),
        ({'second': 'a'}, False),
        ({'tapped': True, 'second_tapped': None}, False),
        ({}, True),
    ]:
        verify(graph, replace(pair, facts=complete | changes), expected)


@pytest.mark.parametrize(('count', 'word'), [(2, 'two'), (3, 'three')])
def test_assignment_checks_each_selected_permanent(count, word):
    source = card('Device', 'Artifact', f'Tap {word} untapped creatures you control: Draw a card.')
    graph = deck((source, packet(activate(selection(count)))))
    assert not graph.gaps
    (tap,) = graph.payment_components
    group = tuple(
        Member(name, 'object', zone='battlefield', controller='you', facts={'tapped': False}) for name in 'abc'[:count]
    )
    proof = ParticipantEvidence(tap, {'object': group}, {}, 'you')
    paid = Observation(EVENT, {'actor': 'you'}, CREATURES, producer_key=tap.key, participants=proof)
    verify(graph, paid, True)
    for pool, expected in (
        (CandidatePool(group, complete=True), True),
        (CandidatePool(group[:-1], complete=True), False),
        (CandidatePool(group[:-1], complete=False), True),
    ):
        verify(graph, replace(paid, participants=replace(proof, pools={'object': pool})), expected)
    for index, slot in enumerate(('tapped', 'second_tapped')):
        partial = list(group)
        partial[index] = replace(partial[index], facts={})
        assigned = replace(proof, assignments={'object': tuple(partial)})
        for state, expected in [(True, False), (None, None), (False, True)]:
            verify(graph, replace(paid, participants=assigned, facts={'actor': 'you', slot: state}), expected)
    for index, member in enumerate(group):
        for changes, expected in [
            ({'zone': None}, None),
            ({'controller': None}, None),
            ({'controller': 'opponent'}, False),
            ({'zone': 'graveyard'}, False),
            ({'facts': {}}, None),
            ({'facts': {'tapped': True}}, False),
            ({'identity': group[index - 1].identity}, False),
        ]:
            members = list(group)
            members[index] = replace(member, **changes)
            evidence = replace(proof, assignments={'object': tuple(members)})
            verify(graph, replace(paid, participants=evidence), expected)
    verify(graph, replace(paid, objects=CREATURES | {group[-1].identity: {'type_line': 'Land'}}), False)
    verify(graph, replace(paid, facts=FIELD | {'object': 'b'}), False)
    verify(graph, replace(paid, participants=replace(proof, actor='opponent')), False)
    verify(graph, replace(paid, participants=replace(proof, edge=replace(tap))), False)
    verify(graph, replace(paid, participants=None, facts=dict(FIELD, quantity=count)), None)
    verify(graph, paid, True)


def test_tap_symbol_remains_a_source_payment():
    source = card('Device', 'Artifact', '{T}: Draw a card.')
    graph = deck((source, packet(activate(dict(BASE, events=[TAP])))))
    assert not graph.gaps
    (tap,) = graph.payment_components
    verify(graph, Observation(EVENT, {'actor': 'you', 'object': tap.object_id}, {}, producer_key=tap.key), True)


@pytest.mark.parametrize(('keyword', 'kind'), [('Convoke', 'Creature'), ('Improvise', 'Artifact')])
def test_contribution_taps_keep_their_unit_and_selector(keyword, kind):
    source = card('Offering', 'Creature', keyword, mana_cost='{1}')
    method = dict(LINE, keyword={'name': keyword.lower(), 'clause': keyword})
    graph = deck((source, packet(keywords=[method])))
    assert not graph.gaps
    (tap,) = graph.payment_components
    unit = Observation(EVENT, FIELD | CAST, {'a': {'type_line': kind}}, producer_key=tap.key)
    for value, expected in [(False, True), (None, None), (True, False), (False, True)]:
        pending = replace(unit, facts=dict(unit.facts, tapped=value))
        assert graph.bind_pending(tap, pending)[0] is expected
        assert check(graph, pending, origin='hand').permitted is expected


def test_selected_tap_supplied_as_a_member_keeps_the_same_cast_verdict():
    graph = deck(spell())
    (tap,) = graph.payment_components
    member = Member('a', 'object', zone='battlefield', controller='you', facts={'tapped': False})
    evidence = ParticipantEvidence(tap, {'object': (member,)}, {}, 'you')
    paid = Observation(EVENT, dict(CAST, actor='you'), CREATURES, producer_key=tap.key, participants=evidence)
    verify(graph, paid, True)
    verify(graph, replace(paid, facts=dict(paid.facts, tapped=True)), False)
    verify(graph, replace(paid, facts=dict(paid.facts, actor=None)), None)
    verify(graph, paid, True)


def test_convoke_cannot_use_a_selected_member_twice():
    source = card('Offering', 'Creature', 'Convoke', mana_cost='{1}{G}')
    graph = deck((source, packet(keywords=[dict(LINE, keyword={'name': 'convoke', 'clause': 'Convoke'})])))
    assert not graph.gaps
    (tap,) = graph.payment_components
    cards = {name: {'type_line': 'Creature', 'colors': ['G']} for name in 'ab'}

    def unit(name):
        member = Member(name, 'object', zone='battlefield', controller='you', facts={'tapped': False})
        evidence = ParticipantEvidence(tap, {'object': (member,)}, {}, 'you')
        return Observation(EVENT, dict(CAST, actor='you'), cards, producer_key=tap.key, participants=evidence)

    for name, expected in [('b', True), ('a', False), ('b', True)]:
        assert check(graph, unit('a'), unit(name), origin='hand').permitted is expected


def test_explicit_one_is_a_quantity_on_the_selected_tap():
    for noun, valid in [
        ('an untapped creature', True),
        ('two untapped creatures', False),
        ('an untapped land', False),
        ('an untapped creature', True),
    ]:
        graph = deck(spell(1, noun))
        if not valid:
            assert graph.gaps and not graph.payment_components
            continue
        assert not graph.gaps
        (tap,) = graph.payment_components
        assert tap.quantity == 1
        paid = Observation(EVENT, FIELD | CAST, CREATURES, producer_key=tap.key)
        verify(graph, paid, True)
        verify(graph, replace(paid, facts=dict(paid.facts, quantity=2)), False)
        verify(graph, paid, True)


def test_implicit_one_is_not_permission_to_supply_a_different_count():
    graph = deck(spell())
    (tap,) = graph.payment_components
    for n, expected in ((1, True), (2, False), (0, False), (1, True)):
        payment = Observation(EVENT, dict(FIELD | CAST, quantity=n), CREATURES, producer_key=tap.key)
        verify(graph, payment, expected)
    contradictory = deck(spell(None, 'two untapped creatures'))
    assert contradictory.gaps and not contradictory.payment_components


def test_second_tap_also_respects_the_prohibition():
    from pipeline.transforms.strategy.tests.test_ability_compiler import trigger
    from pipeline.transforms.strategy.tests.test_wc_participant_contract import STATIC

    source = card('Device', 'Artifact', 'Tap two untapped creatures you control: Draw a card.')
    line = "Artifacts can't be tapped."
    rule = {
        'kind': 'pending',
        'clause': line,
        'match': trigger(EVENT, actor='either', fragment='t:artifact')['match'],
        'disposition': {'kind': 'prohibit'},
    }
    ban = card('Rule', 'Enchantment', line), packet(dict(STATIC, effects=[effect(replace=rule)]))
    graph = deck((source, packet(activate(selection(2)))), ban)
    assert not graph.gaps and graph.modifiers
    (tap,) = graph.payment_components
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    for key, expected in [(None, True), ('a', False), ('b', False), (None, True)]:
        cards = {name: {'type_line': 'Artifact Creature' if name == key else 'Creature'} for name in ('a', 'b')}
        facts = dict(FIELD, second='b', second_controller='you', second_origin='battlefield', second_tapped=False)
        payment = Observation(EVENT, facts, cards, producer_key=tap.key)
        move = Observation('draw-a-card', {'actor': 'you', 'object': 'you'}, cards)
        assert graph.replace_pending(draw, move, graph.modifiers, payments=[payment]).permitted is expected
        assert graph.replace_pending(tap, payment, graph.modifiers).permitted is expected
