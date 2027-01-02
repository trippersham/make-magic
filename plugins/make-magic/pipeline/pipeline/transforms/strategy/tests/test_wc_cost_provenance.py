"""A partial graph cannot establish provenance from an isolated result."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import CastPaymentTotal, Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member, stack_target
from pipeline.transforms.strategy.tests.test_ability_compiler import MAKE, OBJ, card, packet, trigger
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_produced_mana_allocation import allocate
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, effect

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical production receipts')


def test_payment_assertion_needs_the_target_cast():
    target = Member('H', 'spell', controller='p', zone='stack')
    assert stack_target('R', target) is True
    assert stack_target('R', replace(target, facts={'paid': True})) is None
    assert stack_target('R', replace(target, facts={'paid': True, 'cast_id': 'H'})) is True
    assert stack_target('R', replace(target, facts={'paid': True, 'cast_id': 'S'})) is False


def vibranium():
    source = card(
        "T'Challa, the Black Panther",
        'Legendary Creature — Human Noble Hero',
        "Whenever T'Challa attacks, create a tapped Vibranium token.",
    )
    create = effect(
        MAKE,
        definition=None,
        rule='vibranium',
        tapped=True,
        quantity=1,
        subject=dict(OBJ, token=True, controller='you'),
    )
    action = dict(
        ACTION,
        kind='triggered',
        triggers=[trigger('creature-attacks', subject='self')],
        created_by=None,
        missing_trigger=None,
        participants=[],
        effects=[create],
    )
    return source, packet(action)


def test_completed_token_unit_requires_surviving_maker_and_tap():
    target = dict(card('Solemn Simulacrum', 'Artifact Creature — Golem', mana_cost='{4}'), cmc=4)
    graph = deck(vibranium(), (target, packet()))
    (producer,) = graph.select(Selector(0, 'mana-produced'))
    (maker,) = (a for a in graph.abilities if a.key == producer.holder)
    (tap,) = graph.payment_components
    total = CastPaymentTotal('S', '1', 'a', 4)
    obj = producer.object_id
    face = {obj: graph.tokens[0].subject()}
    actor = {'source': obj, 'object': obj, 'activation_id': 'tap', 'token': True, 'actor': 'you'}
    cost = dict(actor, object_controller='you', tapped=False, origin='battlefield')
    pay = Observation('became-tapped', cost, face, producer_key=tap.key)
    result = Observation('mana-produced', dict(actor, mana_symbol='C'), face, cast_payment=total)
    unit = graph.replace_pending(producer, result, (), payments=[pay]).observed
    assert unit
    # A permission-only production proposal cannot supply a committed allocation.
    bare = graph.replace_pending(producer, replace(result, cast_payment=None), ())
    assert bare.permitted is True and bare.observed
    assert allocate(graph, total, (replace(bare.observed, cast_payment=total), 'C', 'G', 'G')) is None
    assert graph.replace_pending(producer, result, ()).permitted is None
    unidentified = replace(pay, facts=dict(pay.facts, activation_id=None))
    assert graph.replace_pending(producer, result, (), payments=[unidentified]).permitted is None
    foreign = replace(pay, facts=dict(pay.facts, activation_id='other'))
    assert graph.replace_pending(producer, result, (), payments=[foreign]).permitted is False
    units = (unit, 'G', 'G', 'G')
    assert allocate(graph, total, units) is True
    for edge in (maker, tap, producer):
        partial = replace(graph, abilities=tuple(a for a in graph.abilities if a is not edge))
        assert allocate(partial, total, units) is None
        assert allocate(replace(graph, _withheld=frozenset({edge.key})), total, units) is None
        assert allocate(partial, total, ('C', 'G', 'G', 'G')) is True
    assert allocate(replace(graph, tokens=()), total, units) is None
    assert allocate(replace(graph, payments=()), total, units) is None
    wrong = replace(unit, facts=dict(unit.facts, token=False))
    assert allocate(graph, total, (wrong, 'G', 'G', 'G')) is False
    for partial_unit in (replace(unit, cause=None), replace(unit, action=None)):
        assert allocate(graph, total, (partial_unit, 'G', 'G', 'G')) is None
    assert allocate(graph, total, units) is True


def test_ability_payment_does_not_inherit_a_cast_filter():
    from functools import partial

    from pipeline.transforms.strategy.casting_payments import allocate_ability_mana

    allocate_mana = partial(allocate_ability_mana, actor='you')

    graph = deck(
        vibranium(),
    )
    (producer,) = graph.select(Selector(0, 'mana-produced'))
    (tap,) = graph.payment_components
    obj = producer.object_id
    face = {obj: graph.tokens[0].subject()}
    facts = {'source': obj, 'object': obj, 'activation_id': 'produce', 'token': True, 'actor': 'you'}
    paid = Observation(
        'became-tapped',
        dict(facts, object_controller='you', tapped=False, origin='battlefield'),
        face,
        producer_key=tap.key,
    )
    proposal = Observation('mana-produced', dict(facts, mana_symbol='C'), face)
    unit = graph.replace_pending(producer, proposal, (), payments=[paid]).observed
    assert unit is not None
    assert allocate_mana(graph, '{1}', (unit,)) is True
    assert allocate_mana(graph, '{1}', (unit,), actor='other') is False
    assert allocate_mana(graph, '{U}', (unit,)) is False
    assert allocate_mana(graph, '{1}', (replace(unit, cast_payment=CastPaymentTotal('S', '1', 'a', 4)),)) is False
    assert allocate_mana(graph, '{2}', (unit, unit)) is False
    assert allocate_mana(replace(graph, tokens=()), '{1}', (unit,)) is None
    assert allocate_mana(graph, '{1}', (unit,)) is True


def test_priority_and_payment_are_different_windows():
    from pipeline.transforms.strategy.ability_restrictions import RestrictionFacts

    graph = deck(vibranium())
    (maker,) = graph.select(Selector(0, 'mana-produced'))
    facts = RestrictionFacts(maker.source_id, maker.object_id, 'p', 'q', 'p')

    def window(seat, outside):
        return graph.check_restrictions(maker, replace(facts, priority=seat, outside_payment=outside)).possible

    assert window('p', True) is True
    assert window('q', True) is False
    assert window(None, True) is None
    assert window('q', False) is True
    assert window('p', True) is True
