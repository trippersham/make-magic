"""Finite typed operands with explicit suppliers and no authored expressions.

The host binds one Event and an optional triggering Event. A reference can read
only that binding; it cannot search other cards, actions or snapshots for a value.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from pipeline.transforms.strategy.cel_predicates import Operator, compare_values, number

if TYPE_CHECKING:
    from pipeline.transforms.strategy.event_evidence import SourceAbilityId


class Closed(BaseModel):
    """Every wire field is required; each union branch rejects extra fields."""

    model_config = ConfigDict(extra='forbid', strict=True, frozen=True, serialize_by_alias=True, allow_inf_nan=False)


type ObjectSource = Literal['candidate', 'source', 'listener', 'trigger']


class ValueRef[Supplier, Property](Closed):
    """One value on a bound supplier. The enclosing field limits the available properties."""

    origin: Supplier = Field(
        alias='from', description='Which Event, Participant, announcement or payment supplies the value.'
    )
    property: Property = Field(description='Read this property on that exact binding. Never write an expression.')


class Characteristic(ValueRef[ObjectSource, Literal['mana_value', 'power']]):
    """Read one characteristic from the specified object's own snapshot."""

    snapshot: Literal['objects', 'resolution'] = Field(
        description='Use the specified snapshot even if a different snapshot has a known value.'
    )


class NumericLiteral(Closed):
    """A finite number is a value, never an inferred action supplier."""

    origin: Literal['literal'] = Field(alias='from', description='Use a literal only for a fixed number.')
    value: int | float = Field(description='Number printed in the condition.')


class ObjectIdentity(Closed):
    """Identify a bound object even when several objects have identical printed characteristics."""

    origin: ObjectSource = Field(
        alias='from', description='Object bound in this comparison. Trigger reads the incoming Event.'
    )
    property: Literal['identity'] = Field(description='Compare the objects themselves.')


class PlayerRelationship(Closed):
    """Keep ownership, current control and control before a move separate."""

    origin: ObjectSource = Field(alias='from', description='Object supplying the player relationship.')
    property: Literal['controller', 'owner', 'controller-before-move'] = Field(
        description='Use controller-before-move for control immediately before a zone change.'
    )


class ActorIdentity(Closed):
    """The acting player belongs to the current Event, not its ability holder."""

    origin: Literal['actor'] = Field(alias='from', description='Acting player of the bound Event.')
    property: Literal['identity'] = Field(description='Compare this player directly.')


class AbilityIdentity(Closed):
    """Distinguish an Event's immediate cause from the ability being checked."""

    origin: Literal['event', 'action'] = Field(
        alias='from', description='Event selects its immediate cause. Action selects the ability being checked.'
    )
    property: Literal['source_ability'] = Field(
        description='Compare full source ability identities, including holder, grant and occurrence.'
    )


class NumericComparison(Closed):
    """Numeric operators accept only numeric operands."""

    left: Characteristic | NumericLiteral = Field(description='First number in the comparison.')
    op: Operator = Field(description='Compare left to right using the printed relation.')
    right: Characteristic | NumericLiteral = Field(description='Second number from its own binding.')


class ObjectComparison(Closed):
    """Objects compare only with objects, independently of their controllers."""

    left: ObjectIdentity = Field(description='First object in the comparison.')
    op: Literal['eq', 'ne'] = Field(description='Use eq for the same object and ne for a different one.')
    right: ObjectIdentity = Field(description='Second object from its own binding.')


class PlayerComparison(Closed):
    """A player relationship compares with another player identity."""

    left: PlayerRelationship | ActorIdentity = Field(description='First player in the comparison.')
    op: Literal['eq', 'ne'] = Field(description='Use eq for the same player and ne for a different one.')
    right: PlayerRelationship | ActorIdentity = Field(description='Second player from its own binding.')


class CauseComparison(Closed):
    """Ability identity includes the holder, grant, clause and occurrence."""

    left: AbilityIdentity = Field(description='First ability in the comparison.')
    op: Literal['eq', 'ne'] = Field(description='Use eq for the same ability and ne for a different one.')
    right: AbilityIdentity = Field(description='Second ability from its own binding.')


type Predicate = NumericComparison | ObjectComparison | PlayerComparison | CauseComparison


@dataclass(frozen=True)
class PredicateContext:
    """Only the host supplies occurrence bindings, never the inference response."""

    facts: Mapping[str, Any]
    objects: Mapping[str, dict]
    resolution: Mapping[str, dict] | None = None
    cause: SourceAbilityId | None = None
    action: SourceAbilityId | None = None
    trigger: PredicateContext | None = None
    event: str | None = None


def _binding(origin: ObjectSource, context: PredicateContext) -> tuple[str, PredicateContext | None]:
    if origin == 'trigger':
        return 'object', context.trigger
    return {'candidate': 'object', 'source': 'source', 'listener': 'listener'}[origin], context


def _identity(value: object) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def _operand(
    value: Characteristic | NumericLiteral | ObjectIdentity | PlayerRelationship | ActorIdentity | AbilityIdentity,
    context: PredicateContext,
) -> object:
    if isinstance(value, NumericLiteral):
        return value.value
    if isinstance(value, AbilityIdentity):
        from pipeline.transforms.strategy.event_evidence import SourceAbilityId

        identity = context.cause if value.origin == 'event' else context.action
        return identity if isinstance(identity, SourceAbilityId) else None
    if isinstance(value, ActorIdentity):
        actor = _identity(context.facts.get('actor'))
        return None if actor == 'either' else actor
    slot, bound = _binding(value.origin, context)
    if bound is None:
        return None
    identity = _identity(bound.facts.get(slot))
    if identity is None:
        return None
    if isinstance(value, ObjectIdentity):
        return identity
    if isinstance(value, PlayerRelationship):
        suffix = {'controller': 'controller', 'owner': 'owner', 'controller-before-move': 'controller_before_move'}[
            value.property
        ]
        player = _identity(bound.facts.get(f'{slot}_{suffix}'))
        return None if player == 'either' else player
    snapshot = bound.objects if value.snapshot == 'objects' else bound.resolution
    card = (snapshot or {}).get(identity, {})
    field = 'cmc' if value.property == 'mana_value' else 'power'
    actual = card.get(field)
    if field == 'power' and isinstance(actual, str) and re.fullmatch(r'-?[0-9]+(?:\.[0-9]+)?', actual):
        actual = float(actual) if '.' in actual else int(actual)
    if not number(actual) or (field == 'cmc' and actual < 0):
        return None
    return actual


def evaluate(predicate: Predicate, context: PredicateContext) -> bool | None:
    """A valid missing supplier leaves only this comparison unresolved."""
    left, right = _operand(predicate.left, context), _operand(predicate.right, context)
    if left is None or right is None:
        return None
    if isinstance(predicate, CauseComparison):
        return compare_values(predicate.op, json.dumps(left), json.dumps(right))
    return compare_values(predicate.op, left, right)


def needs_trigger(predicate: Predicate) -> bool:
    """Let traversal defer only predicates that read an incoming Event."""
    return predicate.left.origin == 'trigger' or predicate.right.origin == 'trigger'
