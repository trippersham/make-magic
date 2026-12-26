"""Participants and selectors for intrinsic abilities.

A selection introduces an identity. A reference carries that identity to another
role, possibly through a relationship such as the controller before a move.
"""

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from pipeline.transforms.strategy import bindings
from pipeline.transforms.strategy.fragments import object_fragment
from pipeline.transforms.strategy.result_references import ResultName
from pipeline.transforms.strategy.token_rules import RuleId

Line = Annotated[int, Field(ge=1)]
Text = Annotated[str, Field(min_length=1)]
type Side = Literal['you', 'opponent', 'either']
type Snapshot = Literal['objects', 'resolution']
type DiscardOrigin = Literal['hand'] | None
type DiscardDestination = Literal['graveyard'] | None
type Zone = Literal['battlefield', 'hand', 'library', 'graveyard', 'exile', 'stack']
type Role = Literal[
    'subject',
    'source',
    'recipient',
    'action',
    'target',
    'original',
    'copy',
    'first',
    'second',
    'exploiter',
    'sacrificed',
    'destination',
    'blocker',
    'library_owner',
    'choice',
    'placer',
    'found',
]


class Closed(BaseModel):
    """All keys appear on the wire. An explicit null preserves unknown evidence."""

    model_config = ConfigDict(extra='forbid', strict=True, frozen=True, serialize_by_alias=True, allow_inf_nan=False)


# The set of executable Scryfall predicates belongs to the graph consumer.
# Check it when resolving this specific selector, alongside the underlying
# guard, cost, or endpoint. Unsupported syntax cannot reject other abilities.
type Fragment = str


type Attachment = Literal['enchanted', 'equipped']
type Ownership = Literal['controller', 'owner', 'controller-before-move']
type Relationship = Attachment | Ownership


class Ref[Via: Relationship | None](Closed):
    """Several suppliers are alternatives for one role, never separate required roles."""

    origin: ResultName | Annotated[list[ResultName], Field(min_length=2)] = Field(alias='from')
    role: Role | None
    via: Via

    @model_validator(mode='after')
    def distinct_suppliers(self) -> Self:
        if isinstance(self.origin, list) and len(set(self.origin)) != len(self.origin):
            raise ValueError('Each alternative must name a distinct supplier')
        return self


# Narrow the wire contract at the point of use. A compound participant can
# still name a role. Its existence and scope require the actual supplier.
DirectRef = Ref[None]
ObjectRef = Ref[Attachment | None]
# Auras can enchant players. Keep this relationship explicit even when
# a particular graph has no witness for the enchanted player.
PlayerRef = Ref[Ownership | Literal['enchanted'] | None]


class Operation[Name: Role](Closed):
    """One action or result must succeed. No participant transformation applies."""

    origin: ResultName = Field(alias='from')
    role: Name | None
    via: None


# A list of typed comparisons closes the wire schema even though production
# guards index comparisons by arbitrary fact names.
Fact = Annotated[str, Field(pattern=r'^[a-z][a-z0-9_]*$')]
type Scalar = Text | bool | int | float


class Comparison(Closed):
    fact: Fact
    op: Literal['eq', 'ne']
    value: Scalar


class Threshold(Closed):
    fact: Fact
    op: Literal['min', 'max']
    value: int | float | Annotated[str, Field(pattern=r'^\$[a-z][a-z0-9_]*$')]


class Membership(Closed):
    fact: Fact
    op: Literal['in']
    value: list[Scalar] = Field(min_length=1)


class Guard(Closed):
    """Keep the production guard evaluator authoritative for participant comparisons."""

    fragment: Fragment
    bind: list[Comparison | Threshold | Membership] = Field(max_length=32)
    slot: Fact
    snapshot: Snapshot
    mv_above: Fact | None

    def as_guard(self) -> bindings.Guard:
        rules = {b.fact: b.value if b.op == 'eq' else {b.op: b.value} for b in self.bind}
        if len(rules) != len(self.bind):
            raise ValueError('Only one comparison per fact is allowed in a guard')
        return bindings.Guard.model_validate(
            {**self.model_dump(exclude={'bind'}), 'fragment': object_fragment(self.fragment), 'bind': rules}
        )


Guards = Annotated[list[Guard], Field(max_length=8)]


class Filter[K](Closed):
    """Choose the participant before describing which members qualify."""

    kind: K
    fragment: Fragment
    guards: Guards


class _Object[Origin: Zone | None, Destination: Zone | None](Filter[Literal['object']]):
    zone: Origin
    destination: Destination
    token: bool | None
    snapshot: Snapshot


class Object[Origin: Zone | None, Destination: Zone | None](_Object[Origin, Destination]):
    controller: Side | None


class LinkedToken(_Object):
    """The controller depends on another participant. The created object has its own identity."""

    controller: PlayerRef


class Player(Closed):
    kind: Literal['player']
    player: Side
    guards: Guards


class _Spell(Filter[Literal['spell']]):
    zone: Zone | None


class Spell(_Spell):
    controller: Side | None


class AbilityParticipant(Filter[Literal['ability']]):
    controller: Side | None


type Participant = Object | Player | Spell | AbilityParticipant


class Selection(Closed):
    """The identity and multiplicity belong to the slot, including a choice of kinds."""

    id: ResultName
    minimum: int = Field(ge=0)
    maximum: Line
    mode: RuleId | None
    distinct_from: list[ResultName]


class _ControlledSelection(Selection):
    controller: Side | PlayerRef | None


class ObjectSelection(_ControlledSelection, _Object):
    pass


class PlayerSelection(Selection, Player):
    pass


class SpellSelection(_ControlledSelection, _Spell):
    pass


class AbilitySelection(_ControlledSelection, Filter[Literal['ability']]):
    pass


class MixedTarget(Closed):
    """Both branches of a player-or-permanent selection must be supplied."""

    player: Player
    permanent: Object


class Alternatives(Selection):
    one_of: MixedTarget | Annotated[list[Object | Spell | AbilityParticipant], Field(min_length=2)]

    @property
    def options(self) -> list[Participant]:
        if isinstance(self.one_of, MixedTarget):
            return [self.one_of.player, self.one_of.permanent]
        return list(self.one_of)


type Slot = ObjectSelection | PlayerSelection | SpellSelection | AbilitySelection | Alternatives
