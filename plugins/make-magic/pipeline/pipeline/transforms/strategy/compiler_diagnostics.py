"""Compiler feedback is separate from the model-authored unsupported declarations.

Pointers address the submitted JSON (RFC 6901). Lines are one-based Oracle
citations. Derivation can combine declarations, so a line alone cannot
identify the failed operand.
"""

from collections.abc import Iterator
from dataclasses import dataclass, replace
from typing import Literal

from pydantic import BaseModel, RootModel

# The declaration may be valid even when a single edge cannot represent the joint check.
# Retain the diagnostic and avoid asking the author to discard that restriction.
GRAPH_LIMITATIONS = frozenset(
    {
        'joint-assignment-required',
        'trigger-target-x-unsupported',
        'joint-result-unsupported',
        'copy-template-unsupported',
        'delayed-upkeep-unsupported',
        'granted-result-unsupported',
    }
)


class AuthorOmission(ValueError):
    """An explicit model-authored omission, never an independent compiler finding."""


class RuleViolation(ValueError):
    """Attach the failed predicate and an optional JSON pointer suffix within the checked declaration."""

    def __init__(self, reason: str, *, code: str, expected: str, observed: str, suffix: str = '') -> None:
        super().__init__(reason)
        self.code = code
        self.expected = expected
        self.observed = observed
        self.suffix = suffix

    def nested(self, prefix: str) -> 'RuleViolation':
        """Retain the failed predicate when a validated operand has its own object."""
        return RuleViolation(
            str(self), code=self.code, expected=self.expected, observed=self.observed, suffix=prefix + self.suffix
        )


@dataclass(frozen=True, slots=True)
class Diagnostic:
    """A typed explanation of evidence that the compiler could not establish."""

    code: str
    line: int
    pointer: str | None
    reason: str
    expected: str
    observed: str
    source: Literal['compiler', 'author'] = 'compiler'

    def nested(self, prefix: str) -> 'Diagnostic':
        """An uncovered local line has source text but no declaration to cite."""
        fallback = f'/lines/{self.line - 1}' if self.code == 'uncovered-line' else ''
        return replace(self, pointer=prefix + (self.pointer or fallback))


def unresolved_guards(value: object, line: int, pointer: str) -> Iterator[Diagnostic]:
    """Locate author-declared gaps even when an earlier failure kept the port from compiling."""
    from pipeline.transforms.strategy.ability_participants import UnresolvedGuard

    if isinstance(value, UnresolvedGuard):
        yield Diagnostic('unresolved-guard', line, pointer, value.unavailable, '', '', 'author')
    elif isinstance(value, RootModel):
        yield from unresolved_guards(value.root, line, pointer)
    elif isinstance(value, BaseModel):
        citation = getattr(value, 'line', None) or line
        for name, field in type(value).model_fields.items():
            child = getattr(value, name)
            if isinstance(child, (BaseModel, list, tuple)):
                key = field.serialization_alias or name
                yield from unresolved_guards(child, citation, f'{pointer}/{key}')
    elif isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            yield from unresolved_guards(item, line, f'{pointer}/{i}')


class IncompleteToken(ValueError):
    """Carry local findings through the maker's all-or-nothing token check."""

    def __init__(self, diagnostics: list[Diagnostic]) -> None:
        super().__init__('Incomplete token action')
        self.diagnostics = tuple(diagnostics)


def describe(
    line: int,
    pointer: str | None,
    reason: str,
    *,
    error: ValueError | None = None,
    code: str = 'invalid-declaration',
    expected: str = '',
    observed: str = '',
) -> Diagnostic:
    """Preserve a validator's operands through a trigger or route wrapper."""
    if isinstance(error, AuthorOmission):
        return Diagnostic('declared-unavailable', line, pointer, reason, '', '', 'author')
    if error is not None:
        violation = error if isinstance(error, RuleViolation) else error.__cause__
        if isinstance(violation, RuleViolation):
            code, expected, observed = violation.code, violation.expected, violation.observed
            if pointer is not None:
                pointer += violation.suffix
    return Diagnostic(code, line, pointer, reason, expected, observed)
