"""Apply a Scryfall selector and a checked CEL condition to one binding."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from pipeline.transforms.strategy.cel_predicates import conjunction as conjunction
from pipeline.transforms.strategy.cel_predicates import disjunction
from pipeline.transforms.strategy.cel_program import FieldRef, Program, compile_condition
from pipeline.transforms.strategy.counter_evidence import COUNTER_KEYS, HOLDER_ALIASES
from pipeline.transforms.strategy.fragments import compile_fragment
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.typed_guards import OBJECT_FIELDS, PredicateContext, Slot, domains


class Guard(BaseModel):
    """A compiled participant filter. A joint assignment owns any named selection.

    Keep the expression intact even when a consumer needs proof of a single
    property. A fragment can test one snapshot, but cannot supply a value to CEL.
    """

    model_config = ConfigDict(strict=True, frozen=True, extra='forbid')
    fragment: str = ''
    slot: Slot = 'object'
    snapshot: Literal['objects', 'resolution'] = 'objects'
    condition: str | None = Field(default=None, min_length=1, max_length=2048)
    selection: str | None = Field(default=None, pattern=r'^[a-z][a-z0-9_]*$')
    any_of: list[list[Guard]] = Field(default_factory=list, max_length=64)
    if TYPE_CHECKING or CANONICAL:
        unavailable: str | None = Field(default=None, min_length=1)
    else:

        @property
        def unavailable(self) -> None:
            return None

    @field_validator('any_of')
    @classmethod
    def nonempty_branches(cls, branches: list[list[Guard]]) -> list[list[Guard]]:
        if any(not branch for branch in branches):
            raise ValueError('A guard alternative needs its complete predicate')
        return branches

    @field_validator('fragment')
    @classmethod
    def supported(cls, text: str) -> str:
        compile_fragment(text)
        return text

    @model_validator(mode='after')
    def compiled(self) -> Self:
        if self.condition:
            compile_condition(self.condition, replay=True)
        return self

    @property
    def program(self) -> Program | None:
        return compile_condition(self.condition, replay=True) if self.condition else None

    @property
    def names(self) -> frozenset[str]:
        return self.program.names if self.program else frozenset()

    @property
    def requirements(self) -> dict[str, Any]:
        """Return only mandatory Event facts for compiler evidence checks.

        The graph cannot infer a requirement from one optional arm. The
        original CEL program remains the sole evaluator for every arm.
        """
        result: dict[str, Any] = {}
        program = self.program
        if not program:
            return result
        for field, op, operand in program.mandatory:
            if op != '==' or not field.startswith('event.') or isinstance(operand, FieldRef):
                continue
            key = field.removeprefix('event.')
            if key in result and result[key] != operand:
                return {}
            result[key] = operand
        return result

    def same_constraints(self, other: Guard) -> bool:
        """Recognize identical selectors and proven CEL conjunctions, independent of spelling.

        Keep the original program for evaluation. A partial proof cannot
        stand in for a disjunction or silently discard an extra condition.
        """
        if self == other:
            return True
        if self.model_copy(update={'condition': other.condition}) != other:
            return False
        left, right = self.program, other.program
        if not left or not right or not left.exact or not right.exact:
            return False

        def claims(program: Program) -> set[tuple[str, str, object]]:
            result = set()
            for name, op, value in program.mandatory:
                if op in ('==', '!=') and isinstance(value, FieldRef) and value.name < name:
                    name, value = value.name, FieldRef(name)
                result.add((name, op, value))
            return result

        return claims(left) == claims(right)

    def links(self, left: str, right: str, *, different: bool = False) -> bool:
        """Does every admitted branch require this relationship between Event roles?"""
        program = self.program
        return program is not None and program.requires_same('event.' + left, 'event.' + right, different=different)

    @property
    def needs_evidence(self) -> bool:
        """Every alternative lacks a declared test, even before choosing a subject."""
        return bool(
            self.unavailable or (self.any_of and all(any(g.needs_evidence for g in arm) for arm in self.any_of))
        )

    @property
    def only_facts(self) -> bool:
        """True when an exact conjunction can be projected without losing any other test."""
        program = self.program
        return (
            not self.unavailable
            and not self.any_of
            and (not program or (program.exact and len(program.mandatory) == len(self.requirements)))
        )

    @classmethod
    def equals(cls, key: str, value: str, **kwargs: Any) -> Self:
        """Construct a derived equality with a quoted literal, never executable source from a card."""
        return cls(condition=f'event.{key} == {json.dumps(value, ensure_ascii=False)}', **kwargs)

    def renamed(self, mapping: dict[str, str], *, replacement: str | None = None) -> Self:
        """Rebind resolved Event fields in a particular participant role.

        CEL resolves each identifier before we project its supplier. Use the
        checked source offsets so quoted names and other fields stay intact.
        """
        if not self.condition or not self.program:
            return self
        names = {'event.' + k: replacement or 'event.' + v for k, v in mapping.items()}
        if not self.names.intersection(names):
            return self
        source = self.program.rebind(self.condition, names)
        return self.model_copy(update={'condition': source})

    def check(
        self,
        facts: Mapping[str, Any],
        objects: Mapping[str, dict],
        resolution: Mapping[str, dict] | None = None,
        *,
        context: PredicateContext | None = None,
    ) -> bool | None:
        """Supply only this occurrence. A missing value stays unknown until CEL decides."""
        snapshot = objects if self.snapshot == 'objects' else resolution
        subject = facts.get(self.slot)
        card = snapshot.get(subject) if snapshot is not None and isinstance(subject, str) and subject.strip() else None
        results = [compile_fragment(self.fragment)(card if isinstance(card, Mapping) else {})]
        # An unresolved conjunct cannot authorize a match. A known exclusion
        # still rules it out, and another complete alternative can still win.
        if self.unavailable:
            results.append(None)
        if self.program:
            binding = context or PredicateContext(facts, objects, resolution)
            scoped = facts
            if self.selection:
                selected = facts.get('selection_' + self.selection)
                scoped = {**facts, 'selected_controller': selected, 'selected_object': selected}
            results.append(self.program.evaluate(replace(binding, event_facts=scoped)))
        if self.any_of:
            results.append(
                disjunction(
                    conjunction(guard.check(facts, objects, resolution, context=context) for guard in branch)
                    for branch in self.any_of
                )
            )
        return conjunction(results)


# A named result can also resolve to self. Apply the same holder vocabulary
# after resolving the reference as on a direct self requirement.
HOLDER_STATE = frozenset(
    name
    for name, kind in domains().items()
    if kind in ('bool', 'int', 'text')
    and name.startswith('event.')
    and name.removeprefix('event.') in OBJECT_FIELDS | {'charge_counters'}
)
if CANONICAL:
    HOLDER_STATE = (HOLDER_STATE - HOLDER_ALIASES).union(COUNTER_KEYS)


class HolderGuard(Guard):
    """Read the holder at the requested window, independently of the Event recipient."""

    def check(
        self,
        facts: Mapping[str, Any],
        objects: Mapping[str, dict],
        resolution: Mapping[str, dict] | None = None,
        *,
        context: PredicateContext | None = None,
    ) -> bool | None:
        holder = facts.get('source')
        if not isinstance(holder, str) or not holder.strip():
            return None
        # Do not splice an incomplete snapshot together with another view.
        # Only an Event on the holder itself can supply its state inline.
        inline = facts if facts.get('object') == holder else {}
        state = (
            objects.get(holder, {})
            if self.snapshot == 'objects'
            else (resolution.get(holder, {}) if resolution is not None else inline)
        )
        if not isinstance(state, Mapping):
            return None
        # A holder balance is relative to the requested window. Scope its
        # CEL operand without changing any other participant's resolution.
        if self.snapshot == 'objects' and self.names.intersection(COUNTER_KEYS):
            context = context or PredicateContext(facts, objects, resolution)
            context = replace(context, resolution=objects)
        return super().check({**state, 'source': holder}, objects, resolution, context=context)
