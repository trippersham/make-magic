"""Evaluate numerical results and relationship predicates with CEL on already bound graph evidence.

Only module-owned programs compile. Neither a reference name nor an inference
value can become source code. The adapters protect the wire domains and preserve
missing evidence independently of CEL evaluation failures.
"""

import math
from collections.abc import Iterable
from functools import cache, lru_cache
from typing import Literal, TypeGuard

from cel_expr_python import cel

type Operator = Literal['eq', 'ne', 'lt', 'lte', 'gt', 'gte']
_SYMBOLS = {'eq': '==', 'ne': '!=', 'lt': '<', 'lte': '<=', 'gt': '>', 'gte': '>='}


def _compile(source: str, *, result_type: cel.Type = cel.Type.BOOL, **variables: cel.Type) -> cel.Expression:
    """Type-check trusted programs once. A misconfigured program must fail loudly."""
    expression = cel.NewEnv(variables=variables).compile(source)
    if expression.return_type() != result_type:
        raise TypeError(f'Expected a CEL result of type {result_type}: {source}')
    return expression


def _run(expression: cel.Expression, **facts: object) -> bool:
    result = expression.eval(data=facts)
    # A CEL Value object is truthy even when its payload is false or an error.
    if result.type() != cel.Type.BOOL:
        raise ValueError(f'CEL relationship evaluation failed: {result}')
    return result.plain_value() is True


# The program text is fixed here. The graph supplies only evidence that it
# has already bound to one action, selection or occurrence.
_INT = cel.Type.INT
_SCALE = _compile('amount * rate', result_type=_INT, amount=_INT, rate=_INT)
_ADJUST = _compile('amount + delta < 0 ? 0 : amount + delta', result_type=_INT, amount=_INT, delta=_INT)
_SIZE = _compile('members.size()', result_type=_INT, members=cel.Type.List(cel.Type.STRING))


def _integer(program: cel.Expression, **facts: object) -> int:
    """Keep a failed calculation distinct from zero and from unavailable evidence."""
    result = program.eval(data=facts)
    if result.type() != _INT:
        if 'integer overflow' in str(result):
            raise OverflowError('CEL integer overflow')
        raise ValueError(f'CEL quantity evaluation failed: {result}')
    value = result.plain_value()
    if type(value) is not int:
        raise TypeError('Expected an integer CEL value')
    return value


def _operand(value: int) -> int:
    """Prevent implicit bool conversions and narrowing in the native integer adapter."""
    if type(value) is not int:
        raise TypeError('An integer CEL operand is required')
    if not -(1 << 63) <= value < 1 << 63:
        raise OverflowError('CEL arithmetic requires signed 64-bit operands')
    return value


def scale(amount: int, rate: int) -> int:
    """Apply the printed signed rate to a bound count or the multiplier to a batch."""
    return _integer(_SCALE, amount=_operand(amount), rate=_operand(rate))


def adjust(amount: int, delta: int) -> int:
    """A printed offset changes a selection limit or batch. A reduction stops at zero."""
    return _integer(_ADJUST, amount=_operand(amount), delta=_operand(delta))


def population_size(members: tuple[str, ...]) -> int:
    """Only the graph can establish that this set is complete and its identities distinct."""
    return _integer(_SIZE, members=[_key(identity) for identity in members])


def number(value: object) -> TypeGuard[int | float]:
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _numbers(left: int | float, right: int | float) -> tuple[str, int | float | str, int | float | str]:
    """CEL int is signed 64-bit. Mixed comparisons must not round integers to double."""
    if type(left) is type(right) is float:
        return 'double', left, right
    # Integers and finite binary floats both admit an exact positive denominator.
    a, b = left.as_integer_ratio()
    c, d = right.as_integer_ratio()
    x, y = a * d, c * b
    if -(1 << 63) <= x < 1 << 63 and -(1 << 63) <= y < 1 << 63:
        return 'int', x, y
    # For wider integers, bias into the unsigned range. Equal-width hexadecimal
    # strings preserve numeric order in CEL, including for negative values.
    bits = max(x.bit_length(), y.bit_length()) + 1
    offset, width = 1 << (bits - 1), (bits + 3) // 4
    return 'string', f'{x + offset:0{width}x}', f'{y + offset:0{width}x}'


def _key(value: str) -> str:
    """Transport even embedded NULs through the C string boundary without collisions."""
    return value.encode('utf-8', 'surrogatepass').hex()


@cache
def _comparison(op: Operator, domain: str) -> cel.Expression:
    # Only the closed operator and scalar type sets can reach the cache.
    kind = cel.Type(domain)
    return _compile(f'left {_SYMBOLS[op]} right', left=kind, right=kind)


def compare_values(op: Operator, actual: object, expected: object, *, strict: bool = False) -> bool | None:
    """An unavailable or incompatible operand cannot prove even inequality."""
    if strict and type(actual) is not type(expected):
        return None
    if number(actual) and number(expected):
        domain, left, right = _numbers(actual, expected)
    elif op not in ('eq', 'ne'):
        return None
    elif type(actual) is type(expected) is bool:
        domain, left, right = 'bool', actual, expected
    elif type(actual) is str and type(expected) is str and actual.strip() and expected.strip():
        domain, left, right = 'string', _key(actual), _key(expected)
    else:
        return None
    return _run(_comparison(op, domain), left=left, right=right)


_FLAGS = cel.Type.List(cel.Type.BOOL)
_ALL = _compile('items.all(v, v)', items=_FLAGS)
_ANY = _compile('items.exists(v, v)', items=_FLAGS)
_IDS = cel.Type.List(cel.Type.STRING)
_COVERS = _compile('required.all(id, id in selected)', required=_IDS, selected=_IDS)
_ROOM = _compile(
    'required.filter(id, !(id in selected)).size() <= vacancies',
    required=_IDS,
    selected=_IDS,
    vacancies=cel.Type.INT,
)
_DISJOINT = _compile('!left.exists(id, id in right)', left=_IDS, right=_IDS)


@lru_cache(maxsize=256)
def _combine(values: tuple[bool | None, ...], *, every: bool) -> bool | None:
    """A decisive known result survives an unknown sibling. Never cache graph objects."""
    known = [item for item in values if item is not None]
    outcome = _run(_ALL if every else _ANY, items=known)
    return None if outcome is every and len(known) != len(values) else outcome


def conjunction(values: Iterable[bool | None]) -> bool | None:
    return _combine(tuple(values), every=True)


def sorcery_timing(priority: bool | None, own_main_phase: bool | None, empty_stack: bool | None) -> bool | None:
    """CR 307.5. A known timing conflict excludes even a partially known window."""
    return conjunction((priority, own_main_phase, empty_stack))


def disjunction(values: Iterable[bool | None]) -> bool | None:
    return _combine(tuple(values), every=False)


def _identities(items: Iterable[str | None]) -> tuple[list[str], int]:
    keys = []
    missing = 0
    for value in items:
        if value is None or not value.strip():
            missing += 1
        else:
            keys.append(_key(value))
    return keys, missing


def covers(selected: Iterable[str | None], required: Iterable[str | None]) -> bool | None:
    """A missing selected identity can account for an otherwise unmatched requirement."""
    supplied, partial = _identities(selected)
    needed, uncertain = _identities(required)
    if not _run(_COVERS, selected=supplied, required=needed):
        # A single unknown identity can account for at most one missing member.
        if partial and _run(_ROOM, selected=supplied, required=list(dict.fromkeys(needed)), vacancies=partial):
            return None
        return False
    return None if uncertain else True


def disjoint(left: Iterable[str | None], right: Iterable[str | None]) -> bool | None:
    """A known overlap disproves disjointness even with missing siblings."""
    a, partial_a = _identities(left)
    b, partial_b = _identities(right)
    if not _run(_DISJOINT, left=a, right=b):
        return False
    if (partial_a and (b or partial_b)) or (partial_b and a):
        return None
    return True


_POSSIBLE = _compile(
    'selected == limit || (selected < limit && selected == available)',
    selected=cel.Type.INT,
    limit=cel.Type.INT,
    available=cel.Type.INT,
)


def if_possible(selected: int, limit: int, available: int, *, complete: bool) -> bool | None:
    """Test 'choose N if possible' without asserting completeness of a partial pool."""
    # No list can exceed Python's index range. Cap only beyond any possible list size.
    bound = min(limit, max(selected, available) + 1)
    if selected < bound and not complete and available <= selected:
        return None
    return _run(_POSSIBLE, selected=selected, limit=bound, available=available)
