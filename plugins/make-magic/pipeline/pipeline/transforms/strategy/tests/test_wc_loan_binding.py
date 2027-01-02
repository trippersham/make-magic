"""Propose payments and results only on the qualified holder of a linked action."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.ability_restrictions import RestrictionFacts
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.participant_assignments import Member, ParticipantEvidence
from pipeline.transforms.strategy.tests.test_ability_compiler import card, packet
from pipeline.transforms.strategy.tests.test_cost_events import BASE, PUT, UNTAP
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_grant_shapes import INHERIT, STATIC, grant, inheritance_parts
from pipeline.transforms.strategy.tests.test_wc_movement_evidence import GREEN, activation

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical direct author')


@pytest.fixture
def linked():
    source, holder, exile, _, response = inheritance_parts()
    static = dict(STATIC, effects=[grant({'inherit': INHERIT}, subject=holder)])
    relic = source, packet(static, exile, response)
    text = '{T}: Add {G}.\nPut a -1/-1 counter on this creature: Untap this creature.'
    druid = card('Devoted Druid', 'Creature — Elf Druid', text)
    actions = packet(activation(GREEN), activation(UNTAP, cost=dict(BASE, events=[PUT]), line=2))
    elf = card('Llanowar Elves', 'Creature — Elf Druid', '{T}: Add {G}.')
    graph = deck(relic, (druid, actions), (card('Ally', 'Creature'), packet()), (elf, packet(activation(GREEN))))
    rows = {str(i): c for i, c in enumerate(graph.cards)}
    routes = {
        (loan.donor.position, loan.donor.output.event): loan
        for loan in graph.traverse().inherited_activations
        if loan.recipient.participant == ('printed', 2) and loan.donor.output
    }

    def evidence(loan, *, selected=None):
        move = loan.exile
        who = loan.donor.object_id
        position = loan.donor.position if selected is None else selected
        target = Member(who, 'object', position, zone='graveyard', owner='you', token=False)
        (slot,) = move.declaration.targets
        proof = ParticipantEvidence(move, {slot.id: (target,)}, {}, 'you')
        (tap,) = [p for p in graph.payment_components if p.payment_id == move.payment_id]
        facts = {'actor': 'you', 'object': '0', 'origin': 'battlefield', 'activation_id': 'deposit', 'tapped': False}
        price = Observation('became-tapped', facts, rows, producer_key=tap.key)
        selected = {
            'actor': 'you',
            'object': who,
            'origin': 'graveyard',
            'object_owner': 'you',
            'destination': 'exile',
            'source_controller': 'you',
            'token': False,
            'activation_id': 'deposit',
        }
        proposal = Observation('card-exiled', selected, rows, rows, participants=proof)
        receipt = graph.replace_pending(move, proposal, (), payments=[price])
        assert receipt.observed and receipt.observed.completed
        state = {
            'actor': 'you',
            'object': '2',
            'source': '0',
            'origin': 'battlefield',
            'token': False,
            'counter_kind': '+1/+1',
            'counter_count': 1,
            'source_controller': 'you',
            'object_controller': 'you',
        }
        current = Observation('ability-granted', state, rows, rows)
        source = RestrictionFacts(loan.grant.source_id, '0', zone_at_resolution='battlefield', source_remained=True)
        return {'current': current, 'donor': replace(target, zone='exile'), 'exile': receipt, 'source': source}

    return graph, rows, routes, evidence


@pytest.mark.parametrize('position,event', [(1, 'mana-produced'), (1, 'untap'), (3, 'mana-produced')])
def test_self_price_and_output_share_only_the_loaned_occurrence(linked, position, event):
    graph, rows, routes, evidence = linked
    loan = routes[position, event]
    view, action, price = loan.for_recipient(graph, **evidence(loan))
    assert price.object_id == action.object_id == '2'
    assert action.payment_id == price.payment_id != loan.donor.payment_id
    assert action.granted_by == price.granted_by == loan.grant.key
    assert action.declaration is loan.donor.declaration and action.production == loan.donor.production
    assert action not in graph.abilities and price not in graph.payments
    common = {
        'actor': 'you',
        'object': '2',
        'origin': 'battlefield',
        'token': False,
        'activation_id': 'use',
        'object_controller': 'you',
        'source_controller': 'you',
    }
    mana = event == 'mana-produced'
    payment = {'tapped': False} if mana else {'counter_kind': '-1/-1', 'amount': 1}
    fee = Observation(price.output.event, common | payment, rows, producer_key=price.key)
    body = Observation(event, common | ({'amount': 1} if mana else {'tapped': True}), rows)

    def use(cost=fee, result=body):
        return view.replace_pending(action, result, (), payments=[cost])

    assert use().observed.facts['source'] == '2'
    for changes in [
        {'object': '1'},
        {'object': '3'},
        {'object_controller': 'opponent'},
        {'actor': 'opponent'},
        {'source_controller': 'opponent'},
        {'activation_id': 'other'},
        {'origin': 'exile'},
        {'token': True},
        {'tapped': True} if mana else {'counter_kind': '+1/+1'},
    ]:
        assert use(replace(fee, facts=fee.facts | changes)).permitted is False
    for changes in [
        {'source': '1'},
        {'object': '3'},
        {'actor': 'opponent'},
        {'source_controller': 'opponent'},
        {'object_controller': 'opponent'},
        {'origin': 'exile'},
        {'token': True},
    ]:
        assert use(result=replace(body, facts=body.facts | changes)).permitted is False
    (original,) = [p for p in graph.payment_components if p.payment_id == loan.donor.payment_id]
    assert use(replace(fee, producer_key=original.key)).permitted is False
    assert graph.bind_pending(original, replace(fee, producer_key=original.key))[0] is False
    if mana:
        for keywords, expected in [(['Haste'], True), ([], False), (['Haste'], True)]:
            face = dict(rows['2'], keywords=keywords)
            fresh = replace(fee, facts=fee.facts | {'entered_this_turn': True}, objects=rows | {'2': face})
            assert view.bind_pending(price, fresh)[0] is expected
        sibling = routes[3 if position == 1 else 1, 'mana-produced']
        _, _, sibling_price = sibling.for_recipient(graph, **evidence(sibling))
        assert use(replace(fee, producer_key=sibling_price.key)).permitted is False
    assert use().observed.producer_key == action.key


def test_loan_requires_current_holder_and_the_same_admitted_exile(linked):
    graph, _, routes, evidence = linked
    loan = routes[1, 'mana-produced']
    other = routes[3, 'mana-produced']
    facts = evidence(loan)
    current = facts['current']
    assert loan.for_recipient(graph, **facts)
    for changes in [
        {'counter_count': 0},
        {'counter_kind': 'charge'},
        {'object': '3'},
        {'object_controller': 'opponent'},
    ]:
        altered = replace(current, facts=current.facts | changes)
        assert loan.for_recipient(graph, **(facts | {'current': altered})) is None
    assert loan.for_recipient(graph, **(facts | {'exile': evidence(other)['exile']})) is None
    assert loan.for_recipient(graph, **(facts | {'donor': replace(facts['donor'], zone='graveyard')})) is None
    assert loan.for_recipient(graph, **(facts | {'source': replace(facts['source'], source_remained=False)})) is None
    # Keep the same occurrence label while selecting a different card.
    wrong_card = evidence(loan, selected=3)['exile']
    assert loan.for_recipient(graph, **(facts | {'exile': wrong_card})) is None
    receipt = facts['exile']
    altered = replace(receipt.observed, facts=receipt.observed.facts | {'activation_id': 'foreign'})
    assert loan.for_recipient(graph, **(facts | {'exile': replace(receipt, observed=altered)})) is None
    missing = replace(graph, payments=tuple(p for p in graph.payments if p.payment_id != loan.donor.payment_id))
    assert loan.for_recipient(missing, **facts) is None
    assert loan.for_recipient(graph, **facts)
