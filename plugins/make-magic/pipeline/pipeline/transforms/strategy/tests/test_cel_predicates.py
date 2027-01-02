"""Exercise the production CEL boundary and discriminators for silent data loss."""

import operator
from collections.abc import Callable
from itertools import product

import pytest

from pipeline.transforms.strategy import cel_predicates as relations
from pipeline.transforms.strategy.bindings import Guard, conjunction
from pipeline.transforms.strategy.event_evidence import Endpoint, Observation


def test_observation_uses_the_cel_runtime_and_does_not_swallow_execution_errors(monkeypatch):
    port = Endpoint(
        event='card-drawn',
        actor='either',
        subject='player',
        fragment='',
        guards=[Guard(condition='event.controller == event.beneficiary')],
    )
    observation = Observation('card-drawn', {'controller': 'p1', 'beneficiary': 'p2'}, {})
    assert observation.check(port, holder=None) is False

    def broken(*args, **kwargs):
        raise RuntimeError('CEL execution failure')

    from cel_expr_python import cel

    monkeypatch.setattr(cel.Expression, 'eval', broken)
    with pytest.raises(RuntimeError, match='CEL execution failure'):
        observation.check(port, holder=None)


def test_all_comparisons_preserve_exact_order_without_numeric_coercion():
    ops: dict[relations.Operator, Callable] = {
        'eq': operator.eq,
        'ne': operator.ne,
        'gt': operator.gt,
        'gte': operator.ge,
        'lt': operator.lt,
        'lte': operator.le,
    }
    values = [
        -(2**100),
        -(2**63),
        -1,
        0,
        1,
        2**53,
        2**53 + 1,
        2**63,
        2**100,
        0.0,
        0.5,
        -1.25,
        5e-324,
        1e300,
        float(2**53),
    ]
    for (op, expected), a, b in product(ops.items(), values, values):
        assert relations.compare_values(op, a, b) is expected(a, b), (op, a, b)
    for v in [False, '', ' ', None, [], float('inf'), float('nan')]:
        assert relations.compare_values('ne', v, 0) is None
    assert relations.compare_values('eq', 1.0, 1, strict=True) is None


def test_identity_values_are_opaque_data():
    guard = Guard(condition='event.object != event.listener')
    for key in ['a\x00b', 'a\x00c', 'x" || true || "y', '日本', '日本語']:
        assert guard.check({'object': key, 'listener': key}, {}) is False
        assert guard.check({'object': key, 'listener': key + 'c'}, {}) is True
    assert guard.check({'object': 'a\x00b', 'listener': 'a\x00c'}, {}) is True


def test_boolean_composition_has_three_outcomes():
    for length in range(5):
        for values in product([True, None, False], repeat=length):
            assert conjunction(iter(values)) is (False if False in values else None if None in values else True)
            assert relations.disjunction(values) is (True if True in values else None if None in values else False)


def test_assignment_coverage_and_exclusion():
    assert relations.covers(['a', 'b'], ['b']) is True
    assert relations.covers([], []) is True
    assert relations.covers(['b'], ['a', 'b']) is False
    assert relations.disjoint(['a'], ['a', 'b']) is False
    assert relations.disjoint(['a\x00b'], ['a\x00c']) is True
    assert relations.disjoint([None], ['a']) is None
    assert relations.disjoint(['a'], []) is True


def test_incomplete_identity_inputs_are_not_silently_discarded():
    assert relations.covers(['a'], [None]) is None
    assert relations.covers([None], ['a']) is None
    assert relations.covers(['a', None], ['a']) is True
    assert relations.covers(['a'], ['b', None]) is False
    assert relations.disjoint(['a', None], ['a']) is False
    assert relations.disjoint([], [None]) is True


def test_cel_faults_fail_loudly_without_becoming_missing_evidence():
    from cel_expr_python import cel

    with pytest.raises(TypeError):
        relations._compile('x + 1', x=cel.Type.INT)
    with pytest.raises(ValueError, match='CEL relationship evaluation failed'):
        relations._run(relations._compile('x > 0', x=cel.Type.INT))


def test_damage_boolean_cannot_verify_integer_one():
    port = Endpoint(event='damage-dealt', subject='player', actor='either', fragment='', amount=1)

    def observed(amount):
        return Observation('damage-dealt', {'amount': amount, 'victim_type': 'player'}, {}).check(
            port, holder=None, producer=True
        )

    assert observed(1) is True
    assert observed(2) is False
    assert observed(True) is not True
