"""Strict native comparisons shared by authored guards and Event observations."""

import math
from typing import Literal, TypeGuard

type Operator = Literal['eq', 'ne', 'lt', 'lte', 'gt', 'gte']


def number(value: object) -> TypeGuard[int | float]:
    """Keep exact integers, finite floats and booleans in distinct domains."""
    return type(value) is int or (type(value) is float and math.isfinite(value))


def compare_values(op: Operator, actual: object, expected: object, *, strict: bool = False) -> bool | None:
    """Missing or incompatible values remain unknown; never coerce an operand."""
    numeric = number(actual) and number(expected)
    if strict and type(actual) is not type(expected):
        return None
    if op in ('lt', 'lte', 'gt', 'gte'):
        if not (number(actual) and number(expected)):
            return None
        if op == 'lt':
            return actual < expected
        if op == 'lte':
            return actual <= expected
        if op == 'gt':
            return actual > expected
        return actual >= expected
    if not numeric:
        if type(actual) is not type(expected) or type(actual) not in (str, bool):
            return None
        if isinstance(actual, str) and isinstance(expected, str) and (not actual.strip() or not expected.strip()):
            return None
    return actual != expected if op == 'ne' else actual == expected
