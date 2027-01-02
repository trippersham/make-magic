"""One surviving hit can change several kinds of counters on the same permanent."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import watcher
from pipeline.transforms.strategy.tests.test_damage_rules import events, mage, proposed, spark, vigor
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_pending_replacement import prohibitions
from pipeline.transforms.strategy.tests.test_wc_lifelink import shield_one
from pipeline.transforms.strategy.tests.test_wc_payment_occurrence import listener as canonical_listener


def removal(**kwargs):
    if CANONICAL:
        return canonical_listener('remove a counter', 'counter-removed', **kwargs)
    return watcher('counter-removed', **kwargs)


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def hit(line, *, card=None, **facts):
    proposal = proposed(**facts)
    proposal.objects['body'] = dict(card or {}, type_line=line)
    return proposal


@pytest.mark.parametrize('role,kind', [('planeswalker', 'loyalty'), ('battle', 'defense')])
def test_removal_needs_both_type_and_stock_and_does_not_consume_the_hit(role, kind):
    graph = deck(removal(fragment='t:' + role))
    (listener,) = graph.select(Selector(0, 'draw-a-card'))
    stock = {'counter_kind': kind, 'counters': 2}
    for line, victim, placed, removed in [
        (role.title(), role, False, True),
        ('Creature', 'creature', True, False),
        (role.title() + ' Creature', role, True, True),
        (role.title() + ' Creature', 'creature', True, True),
    ]:
        result = graph.external_damage(hit(line, card=stock, victim_type=victim, wither=True), graph.modifiers)
        assert result.observed and result.observed.facts['amount'] == 3
        assert result.observed.facts.get('marked') == (0 if placed else None)
        expected = [('counter-placed', '-1/-1', 3)] if placed else []
        if removed:
            expected.append(('counter-removed', kind, 2))
        assert events(result) == expected
        assert graph.matches_outcome(listener, result) is removed
        for child in result.consequences:
            assert child.completed and child.trigger is result.observed
            assert child.facts['object'] == 'body' and child.facts['origin'] == 'battlefield'


@pytest.mark.skipif(CANONICAL, reason='Legacy spell and prevention fixtures')
def test_partial_prevention_and_placement_ban_leave_independent_removals():
    graph, edge = spark(shield_one(), vigor(), prohibitions())
    one, all_damage, _, ban = graph.modifiers
    pending = hit('Planeswalker Creature', counter_kind='loyalty', counter_count=5, wither=True)
    result = graph.replace_pending(edge, pending, [one, ban])
    assert events(result) == [('damage-prevented', 'loyalty', 1), ('counter-removed', 'loyalty', 2)]
    assert result.observed and result.observed.facts['marked'] == 0
    assert result.consequences[-1].producer_key == edge.key
    assert events(graph.replace_pending(edge, pending, [all_damage])) == [
        ('damage-prevented', 'loyalty', 3),
        ('counter-placed', '+1/+1', 3),
    ]
    other = deck(mage())
    target = replace(pending, facts=dict(pending.facts, actor='opponent', object_controller='opponent'))
    assert events(other.external_damage(target, other.modifiers)) == [('counter-placed', '-1/-1', 3)]


def test_unproved_removal_keeps_mark_and_lifelink_but_cannot_confirm_or_exclude_a_listener():
    graph = deck(removal())
    (listener,) = graph.select(Selector(0, 'draw-a-card'))
    for card, fields in [
        ({}, {}),
        ({'counter_kind': 'loyalty', 'counters': 9}, {}),
        ({'counter_kind': 'defense', 'counter_count': 5}, {'counter_kind': 'defense', 'counter_count': 2}),
        *[({}, {'counter_kind': 'defense', 'counter_count': x}) for x in (-1, True, None, '4', 0)],
    ]:
        result = graph.external_damage(hit('Battle Creature', card=card, lifelink=True, **fields), ())
        assert result.observed and result.observed.facts['marked'] == 3
        assert events(result) == [('lifegain', None, 3)]
        zero = type(fields.get('counter_count')) is int and fields['counter_count'] == 0
        assert graph.matches_outcome(listener, result) is (False if zero else None)


def test_missing_loyalty_does_not_obscure_an_unmodified_hit():
    graph = deck(removal())
    (listener,) = graph.select(Selector(0, 'draw-a-card'))
    pending = hit('Planeswalker', victim_type='planeswalker', card={'loyalty': '4'})
    result = graph.external_damage(pending, ())
    assert result.status == 'unchanged' and result.observed and not result.consequences
    assert graph.matches_outcome(listener, result) is None


@pytest.mark.parametrize('subject', ['self', 'other'])
def test_unknown_loyalty_only_leaves_removal_on_the_damaged_holder_open(subject):
    graph = deck(removal(subject=subject), removal(subject=subject))
    (first,) = graph.select(Selector(0, 'draw-a-card'))
    (second,) = graph.select(Selector(1, 'draw-a-card'))
    for victim, other in [(first, second), (second, first)]:
        objects = {'spell': {'type_line': 'Instant'}, victim.object_id: {'type_line': 'Planeswalker'}}
        eligible, excluded = (victim, other) if subject == 'self' else (other, victim)
        for balance, expected in [(3, True), (0, False), (None, None)]:
            pending = proposed(dealer='spell', object=victim.object_id, victim_type='planeswalker')
            if balance is not None:
                pending.facts.update(counter_kind='loyalty', counter_count=balance)
            outcome = graph.external_damage(replace(pending, objects=objects), ())
            assert graph.matches_outcome(eligible, outcome) is expected
            assert graph.matches_outcome(excluded, outcome) is False
