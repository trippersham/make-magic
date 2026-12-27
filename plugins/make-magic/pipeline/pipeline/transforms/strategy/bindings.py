"""Evaluate participant facts and card characteristics on one Event occurrence."""

import re
from collections.abc import Mapping
from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, field_validator

from pipeline.transforms.strategy.cel_predicates import Operator, compare_values, disjunction
from pipeline.transforms.strategy.cel_predicates import conjunction as conjunction
from pipeline.transforms.strategy.cel_predicates import number as _number
from pipeline.transforms.strategy.fragments import compile_fragment
from pipeline.transforms.strategy.typed_guards import Predicate, PredicateContext, evaluate

_OPERATORS: dict[str, Operator] = {'eq': 'eq', 'ne': 'ne', 'min': 'gte', 'max': 'lte'}
_NAME = r'[a-z][a-z0-9_]*'
_Role = Annotated[str, Field(pattern=f'^{_NAME}$')]
type _Scalar = str | bool | int | float
type _Rule = _Scalar | dict[Literal['eq', 'ne', 'min', 'max', 'in'], _Scalar | list[_Scalar]]


def _fact(facts: Mapping[str, Any], role: str) -> _Scalar | None:
    """Apply the same identity and scalar checks to both sides of a comparison."""
    value = facts.get(role)
    if isinstance(value, str):
        return value if value.strip() else None
    if role in ('object', 'listener'):
        return None
    return value if type(value) is bool or _number(value) else None


def _comparison(rule: _Rule) -> tuple[str, Any]:
    if not isinstance(rule, dict):
        return 'eq', rule
    if len(rule) != 1:
        raise ValueError('Each binding needs one comparison')
    return next(iter(rule.items()))


def _validate_rule(rule: _Rule) -> _Rule:
    """Check raw operands before a lossy conversion to float can change equality."""
    op, operand = _comparison(rule)
    if op == 'in' and (not isinstance(operand, list) or not operand):
        raise ValueError('Expected a nonempty list for in')
    for value in operand if op == 'in' else (operand,):
        if isinstance(value, str) and value.startswith('$'):
            if not re.fullmatch(_NAME, value[1:]):
                raise ValueError('Invalid participant reference')
        elif op in ('min', 'max') and not _number(value):
            raise ValueError('Expected a numeric threshold or reference')
        elif isinstance(value, str):
            if not value.strip():
                raise ValueError('Empty binding literal')
        elif type(value) is not bool and not _number(value):
            raise ValueError('Expected a string, boolean or finite number')
    return rule


def _bound_test(facts: Mapping[str, Any], role: str, rule: _Rule) -> bool | None:
    """Resolve the wire references before passing their values to CEL."""

    def resolve(value: _Scalar) -> _Scalar | None:
        return _fact(facts, value[1:]) if isinstance(value, str) and value.startswith('$') else value

    actual = _fact(facts, role)
    op, expected = _comparison(rule)
    if op == 'in':
        return disjunction(compare_values('eq', actual, resolve(item)) for item in expected)
    return compare_values(_OPERATORS[op], actual, resolve(expected))


class Guard(BaseModel):
    """Test one object and its participant facts.

    Bind a fact to a literal or $name for equality. Explicit comparisons accept
    eq, ne, inclusive min/max or in. The mv_above field names a counter fact.
    """

    model_config = ConfigDict(strict=True, frozen=True, extra='forbid')

    fragment: str = ''
    bind: dict[_Role, Annotated[_Rule, BeforeValidator(_validate_rule)]] = Field(default_factory=dict, max_length=32)
    slot: _Role = 'object'
    snapshot: Literal['objects', 'resolution'] = 'objects'
    mv_above: _Role | None = None
    predicates: list[Predicate] = Field(default_factory=list, max_length=32)
    # Each branch is a conjunction on the same occurrence. The compiler creates
    # this grouping for homogeneous selection alternatives; inference cannot.
    any_of: list[list['Guard']] = Field(default_factory=list, max_length=64)

    @field_validator('any_of')
    @classmethod
    def nonempty_branches(cls, branches: list[list['Guard']]) -> list[list['Guard']]:
        if any(not branch for branch in branches):
            raise ValueError('A guard alternative needs its complete predicate')
        return branches

    @field_validator('fragment')
    @classmethod
    def supported(cls, text: str) -> str:
        compile_fragment(text)
        return text

    def check(
        self,
        facts: Mapping[str, Any],
        objects: Mapping[str, dict],
        resolution: Mapping[str, dict] | None = None,
        *,
        context: PredicateContext | None = None,
    ) -> bool | None:
        """The caller matches the Event and supplies the listener for this ability."""
        snapshot = objects if self.snapshot == 'objects' else resolution
        subject = _fact(facts, self.slot)
        card = snapshot.get(subject) if snapshot is not None and isinstance(subject, str) else None
        if not isinstance(card, Mapping):
            card = {}

        results = [compile_fragment(self.fragment)(card)]
        if self.mv_above is not None:
            count = facts.get(self.mv_above)
            # Retain the supported counter domain without synthesizing a search query.
            valid = type(count) is int and 0 <= count < 10**12
            value = card.get('cmc')
            results.append(compare_values('gt', value, count) if valid and _number(value) and value >= 0 else None)
        results.extend(_bound_test(facts, role, rule) for role, rule in self.bind.items())
        bound = context or PredicateContext(facts, objects, resolution)
        results.extend(evaluate(predicate, bound) for predicate in self.predicates)
        if self.any_of:
            results.append(
                disjunction(
                    conjunction(guard.check(facts, objects, resolution, context=bound) for guard in branch)
                    for branch in self.any_of
                )
            )
        return conjunction(results)
