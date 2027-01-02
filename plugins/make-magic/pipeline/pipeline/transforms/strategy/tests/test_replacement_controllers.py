"""A pending hit and its placements keep one identity across opposing static rules."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import replacement_rules
from pipeline.transforms.strategy.tests.test_ability_compiler import card
from pipeline.transforms.strategy.tests.test_damage_prevention import guard
from pipeline.transforms.strategy.tests.test_damage_rules import MAGE, VIGOR, counters, damage, proposed, shield
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_pending_replacement import BATCH, MINUS, VIZIER, static
from pipeline.transforms.strategy.tests.test_pending_replacement import proposed as batch
from pipeline.transforms.strategy.tests.test_wc_pending_contract import document


@pytest.fixture
def graph(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')

    def rule(name, clause, match, change):
        return card(name, 'Creature', clause), document(static(clause, match, change))

    guards = [guard('event.controller == "you"', slot='source'), guard('!event.combat')]
    convert = damage('opponent', fragment='t:creature', guards=guards)
    protect = damage('you', 'other', fragment='t:creature')
    result = deck(
        rule('Soul-Scar Mage', MAGE, convert, {'kind': 'substitute', 'result': counters('-1/-1')}),
        rule('Vizier of Remedies', VIZIER, BATCH, MINUS),
        rule('Vigor', VIGOR, protect, shield(counters('+1/+1'))),
    )
    assert not result.gaps
    return result


def hit(graph, dealer, recipient):
    pending = proposed(dealer='spell', dealer_controller=dealer, actor=recipient, object_controller=recipient, amount=2)
    objects = {
        str(i): dict(c, zone='battlefield', controller=dealer if i == 0 else recipient)
        for i, c in enumerate(graph.cards)
    }
    objects['spell'] = {'type_line': 'Instant', 'zone': 'stack', 'controller': dealer}
    objects['body'] = {'type_line': 'Creature', 'zone': 'battlefield', 'controller': recipient}
    return replace(pending, objects=objects)


@pytest.mark.parametrize(('dealer', 'recipient'), [('you', 'opponent'), ('opponent', 'you')])
def test_substitution_and_reduction_use_their_own_controllers(graph, dealer, recipient):
    mage, vizier, _ = graph.modifiers
    pending = hit(graph, dealer, recipient)
    result = graph.external_damage(pending, (vizier, mage))
    assert result.status == 'substituted' and result.observed is None
    assert result.applied == (mage.key, vizier.key)
    (placed,) = result.consequences
    assert placed.trigger is result.proposed and placed.producer_key == mage.key
    assert placed.trigger.facts == pending.facts and placed.trigger.facts['dealer'] == 'spell'
    assert placed.facts['actor'] == placed.facts['object_controller'] == recipient
    assert placed.facts['object'] == 'body' and placed.facts['placer'] == dealer
    assert (placed.facts['counter_kind'], placed.facts['amount']) == ('-1/-1', 1)
    moved = dict(pending.objects['1'], controller=dealer)
    switched = replace(pending, objects={**pending.objects, '1': moved})
    for event, rules in ((switched, (mage, vizier)), (pending, (mage,))):
        full = graph.external_damage(event, rules)
        assert full.applied == (mage.key,) and full.consequences[0].facts['amount'] == 2
    plain = graph.external_damage(pending, (vizier,))
    assert plain.observed and plain.observed.facts['marked'] == 2 and not plain.consequences


def test_opposing_vigor_keeps_order_and_prevention_receipt(graph):
    mage, vizier, vigor = graph.modifiers
    pending = hit(graph, 'you', 'opponent')
    first = graph.external_damage(pending, (vigor, mage, vizier))
    assert first.applied == (vigor.key,) and first.prevented == 2
    receipt, placed = first.consequences
    assert receipt.trigger is first.proposed and placed.trigger is receipt
    assert receipt.facts['actor'] == placed.facts['placer'] == 'opponent'
    assert (placed.facts['counter_kind'], placed.facts['amount']) == ('+1/+1', 2)
    second = graph.external_damage(pending, (mage, vigor))
    assert second.applied == (mage.key,) and second.prevented == 0


def test_placement_depends_on_recipient_even_with_an_opposing_placer(graph):
    _, vizier, _ = graph.modifiers
    pending = batch(3, actor='opponent', object_controller='opponent', placer='you')
    objects = {**pending.objects, '1': dict(graph.cards[1], controller='opponent')}
    result = replacement_rules.apply_pending(None, replace(pending, objects=objects), (vizier,))
    assert result.observed and result.observed.facts == dict(pending.facts, amount=2)
    for changes in ({'actor': 'you', 'object_controller': 'you'}, {'counter_kind': '+1/+1'}):
        wrong = replace(pending, objects=objects, facts={**pending.facts, **changes})
        assert replacement_rules.match_modifier(vizier, wrong) is False


def test_dealer_control_is_independent_of_instruction_and_recipient(graph):
    mage, vizier, _ = graph.modifiers
    pending = hit(graph, 'opponent', 'you')
    for changes, expected in (
        ({'source': 'instruction', 'source_controller': 'opponent', 'dealer_controller': 'you'}, 'unchanged'),
        ({'combat': True}, 'unchanged'),
        ({'actor': 'opponent', 'object_controller': 'opponent'}, 'unchanged'),
        ({'object_controller': 'opponent'}, 'rejected'),
        ({'dealer_controller': None}, 'unknown'),
        ({'combat': None}, 'unknown'),
    ):
        event = replace(pending, facts={**pending.facts, **changes})
        result = graph.external_damage(event, (mage, vizier))
        assert result.status == expected and not result.applied and not result.consequences


def test_unresolved_holder_cannot_supply_a_side_or_restore_replaced_damage(graph):
    mage, vizier, _ = graph.modifiers
    pending = hit(graph, 'you', 'opponent')
    for holder, applied in ((mage, ()), (vizier, (mage.key,))):
        key = holder.object_id
        objects = {**pending.objects, key: dict(pending.objects[key], controller=None)}
        outcome = graph.external_damage(replace(pending, objects=objects), (mage, vizier))
        assert outcome.status == 'unknown' and outcome.applied == applied
        assert outcome.observed is None and not outcome.consequences
