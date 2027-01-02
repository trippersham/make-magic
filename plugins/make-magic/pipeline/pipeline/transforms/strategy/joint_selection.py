"""Bind two selected objects to one checked, finite CEL membership condition."""

from functools import lru_cache
from typing import Any, Literal, get_args

from pydantic import Field, create_model, field_validator

from pipeline.transforms.strategy import ability_participants as p
from pipeline.transforms.strategy.ability_events import Color
from pipeline.transforms.strategy.cel_program import compile_scoped, evaluate_scoped, membership_pair, scoped_operands
from pipeline.transforms.strategy.fragments import _LAND_TYPES, _has_type
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.result_references import ResultName

# CR 110.4. Kindred and supertypes do not qualify even on a permanent.
type PermanentType = Literal['artifact', 'battle', 'creature', 'enchantment', 'land', 'planeswalker']
type Characteristic = Literal['permanent_types', 'colors', 'land_types']

_DOMAINS = {'permanent_types': PermanentType.__value__, 'colors': Color.__value__}


if CANONICAL:
    _DOMAINS['land_types'] = Literal[tuple(sorted(_LAND_TYPES))]


def overlap(field: Characteristic, snapshot: p.Snapshot = 'objects') -> str:
    """Generate schema examples and consumer conditions from the same finite domain."""
    return ' || '.join(
        f'("{value}" in left.{snapshot}.{field} && "{value}" in right.{snapshot}.{field})'
        for value in get_args(_DOMAINS[field])
    )


SHARED_PERMANENT_TYPE = overlap('permanent_types')
SHARED_COLOR = overlap('colors')


def _operands() -> dict[str, Any]:
    return {
        f'{side}.{snapshot}.{field}': (list[domain], Field(max_length=len(get_args(domain))))
        for side in ('left', 'right')
        for snapshot in get_args(p.Snapshot.__value__)
        for field, domain in _DOMAINS.items()
    }


_Scope = create_model('JointScope', **_operands())


@lru_cache(maxsize=128)
def operands(source: str) -> tuple[str, str]:
    """Require a single characteristic and snapshot across all terms."""
    return membership_pair(compile_scoped(source, _Scope))


class JointParticipant(p.NamedParticipant):
    """The right selection names its distinct earlier left selection on this action."""

    joint_with: ResultName = Field(
        description=(
            'Name the earlier selection here and in distinct_from. Both select one ungrouped object. '
            'The earlier selection must be shared or in this mode.'
            if CANONICAL
            else 'Earlier exact-one object selection also named in distinct_from.'
        )
    )
    joint_condition: str = Field(
        description=(
            'Pair left (earlier) and right (this selection) with && on the same literal, snapshot and field. '
            'Use || between qualifying pairs. CEL operands — ' + scoped_operands(_Scope)
            if CANONICAL
            else 'Use the shared type or color disjunction. Use resolution on both sides for a resolution test.'
        ),
        examples=[SHARED_PERMANENT_TYPE, SHARED_COLOR],
    )

    @field_validator('joint_condition')
    @classmethod
    def checked(cls, source: str) -> str:
        operands(source)
        return source


def validate_pairs(slots: list[p.Declaration]) -> None:
    """Resolve references before projection can split the action into edges."""
    earlier = {}
    for right in slots:
        if isinstance(right, JointParticipant):
            left = earlier.get(right.joint_with)
            if (
                left is None
                or left.id == right.id
                or left.id not in right.distinct_from
                or left.mode not in (None, right.mode)
            ):
                raise ValueError('A joint selection requires a distinct earlier selection in the same mode')
            for slot in (left, right):
                if (
                    not isinstance(slot, p.NamedParticipant)
                    or slot.group_by
                    or any(o.kind != 'object' for o in slot.options)
                ):
                    raise ValueError('A joint selection requires ungrouped objects')
                count = slot.count
                if not (
                    (isinstance(count, p.BoundedCount) and count.kind == 'exact' and count.amount == 1)
                    or (isinstance(count, p.CountRange) and count.minimum == count.maximum == 1)
                ):
                    raise ValueError('A joint selection requires exactly one member per slot')
        earlier[right.id] = right


def _values(card: dict, field: str) -> list[str] | None:
    """Project only complete evidence. Never promote a subtype to a card type."""
    domain = get_args(_DOMAINS[field])
    if field == 'colors':
        colors = card.get('colors')
        if not isinstance(colors, list) or len(colors) > len(domain) or any(c not in domain for c in colors):
            return None
        return colors if len(set(colors)) == len(colors) else None
    line = card.get('type_line')
    if not isinstance(line, str) or _has_type(line, 'artifact') is None:
        return None
    head = line.lower().partition('—')[0].split()
    if len(set(head)) != len(head):
        return None
    if field == 'land_types':
        tail = line.lower().partition('—')[2].split()
        if len(set(tail)) != len(tail) or any(item not in domain for item in tail):
            return None
        return tail if 'land' in head else []
    return [item for item in domain if item in head]


def evaluate(source: str, left: dict, right: dict) -> bool | None:
    """Supply the two effective cards, leaving incomplete lists unbound."""
    snapshot, field = operands(source)
    values = {}
    for side, card in (('left', left), ('right', right)):
        if (items := _values(card, field)) is not None:
            values[f'{side}.{snapshot}.{field}'] = items
    return evaluate_scoped(source, _Scope, values)
