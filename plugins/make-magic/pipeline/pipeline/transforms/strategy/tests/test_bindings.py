"""A guard uses only the participants and characteristics of one occurrence."""

from decimal import Decimal

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy.bindings import Guard, conjunction


def test_conjunction_requires_evidence_for_every_guard() -> None:
    assert conjunction(iter(())) is True
    assert conjunction(iter([True, True])) is True
    assert conjunction(iter([True, None])) is None
    assert conjunction(iter([None, False])) is False
    assert conjunction(iter([False, None])) is False


def test_bindings_compare_holder_identity_on_each_occurrence() -> None:
    guard = Guard(condition='event.object != event.listener && event.controller == event.owner && !event.tapped')
    facts = {'object': 'a', 'owner': 'p', 'controller': 'p', 'tapped': False}
    assert guard.check(facts, {}) is None
    assert guard.check({**facts, 'listener': 'a'}, {}) is False
    assert guard.check({**facts, 'listener': 'b'}, {}) is True
    assert guard.check({**facts, 'controller': 'q'}, {}) is False


def test_in_accepts_a_known_match_but_preserves_unresolved_alternatives() -> None:
    guard = Guard(condition='event.actor == event.owner || event.actor == "p"')
    assert guard.check({'actor': 'p'}, {}) is True
    assert guard.check({'actor': 'q'}, {}) is None
    assert guard.check({'actor': 'q', 'owner': 'q'}, {}) is True
    assert guard.check({'actor': 'q', 'owner': 'r'}, {}) is False


def test_numeric_bounds_are_inclusive_and_allow_fact_references() -> None:
    guard = Guard(condition='candidate.objects.power >= event.cost && event.cost <= 3 && event.count == 0')
    facts = {'object': 'p', 'cost': 3, 'count': 0}
    assert guard.check(facts, {'p': {'power': 3.0}}) is True
    assert guard.check(facts, {'p': {'power': 2.5}}) is False
    assert guard.check({**facts, 'cost': 4}, {'p': {'power': 5}}) is False
    assert guard.check({'object': 'p', 'count': 0}, {'p': {'power': 3}}) is None


@pytest.mark.parametrize(
    ('rule', 'key', 'actual', 'other'),
    [
        ('event.paid', 'paid', 1, None),
        ('event.count != 0', 'count', False, None),
        ('event.count in [1,2]', 'count', True, None),
        ('event.count >= 0', 'count', True, None),
        ('event.count <= event.cost', 'count', 2, '3'),
        ('event.actor != event.owner', 'actor', 'a', []),
        ('event.actor != "q"', 'actor', ' ', None),
        ('event.count != 1', 'count', float('nan'), None),
        ('event.count >= 1', 'count', float('inf'), None),
    ],
)
def test_invalid_observations_never_prove_a_comparison(rule, key, actual, other):
    assert Guard(condition=rule).check({key: actual, 'owner': other, 'cost': other}, {}) is None


@pytest.mark.parametrize('value', [False, 0, ' ', None, []])
def test_only_nonblank_strings_identify_participants(value) -> None:
    facts = {'listener': value, 'object': value, 'source': value}
    assert Guard(condition='event.object == event.source').check(facts, {}) is None
    assert Guard(condition='event.source == event.listener').check(facts, {}) is None


def test_selected_slot_and_snapshot_cannot_borrow_another_objects_properties() -> None:
    guard = Guard(fragment='t:artifact', slot='target', snapshot='resolution')
    facts = {'object': 'a', 'target': 'b'}
    objects = {'a': {'type_line': 'Artifact'}, 'b': {'type_line': 'Artifact'}}
    assert guard.check(facts, objects) is None
    assert guard.check(facts, objects, {'a': objects['a']}) is None
    assert guard.check(facts, objects, {'b': {'type_line': 'Land'}}) is False
    assert guard.check(facts, {}, objects) is True


def test_mana_value_and_fragment_use_the_same_bound_card() -> None:
    guard = Guard(fragment='t:creature', condition='candidate.objects.mana_value > event.counters')
    objects = {'a': {'type_line': 'Creature', 'cmc': 2.0}, 'b': {'type_line': 'Land', 'cmc': 5}}
    assert guard.check({'object': 'a', 'counters': 1}, objects) is True
    assert guard.check({'object': 'a', 'counters': 2, 'cmc': 5}, objects) is False
    assert guard.check({'object': 'b'}, objects) is False
    assert guard.check({'counters': 0}, objects) is None
    for count in (None, False, -1, 1.0, '1', 10**12):
        assert guard.check({'object': 'a', 'counters': count}, objects) is None


def test_definite_contradiction_blocks_even_when_other_inputs_are_missing() -> None:
    guard = Guard(fragment='-t:land', condition='event.token')
    assert guard.check({}, {}) is None
    assert guard.check({'token': False}, {}) is False
    assert guard.check({'object': 'a'}, {'a': {'type_line': 'Land'}}) is False


def test_validated_guards_round_trip_without_coercion() -> None:
    assert Guard().check({}, {}) is True
    guard = Guard(condition='event.owner == event.actor && event.count >= 0 && event.paid')
    restored = Guard.model_validate_json(guard.model_dump_json())
    assert restored.check({'owner': 'p', 'actor': 'p', 'count': 0, 'paid': 1}, {}) is None
    with pytest.raises(ValidationError):
        restored.slot = 'source'


@pytest.mark.parametrize(
    'data',
    [
        {'extra': True},
        {'fragment': b't:land'},
        {'fragment': 'actor:you'},
        {'snapshot': 'later'},
        {'slot': 'target.id'},
        {'mv_above': '$count'},
        {'bind': {'bad key': 'ok'}},
        {'bind': {'x': '$'}},
        {'bind': {'x': ' '}},
        {'bind': {'x': None}},
        {'bind': {'x': {'unknown': 1}}},
        {'bind': {'x': {'min': 1, 'max': 2}}},
        {'bind': {'x': {'min': True}}},
        {'bind': {'x': {'max': '1'}}},
        {'bind': {'x': {'min': float('inf')}}},
        {'bind': {'x': {'eq': Decimal('1.00000000000000001')}}},
        {'bind': {'x': {'in': []}}},
        {'bind': {'x': {'in': 'ab'}}},
        {'bind': {'x': {'in': ['a', '$invalid.name']}}},
        {'bind': {'x': {'eq': ['a']}}},
    ],
)
def test_invalid_guard_is_rejected_before_evaluation(data: dict) -> None:
    with pytest.raises(ValidationError):
        Guard.model_validate(data)
