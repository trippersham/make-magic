"""Participants and selectors for intrinsic abilities.

A selection introduces an identity. A reference carries that identity to another
role, possibly through a relationship such as the controller before a move.
"""

from typing import Annotated, Generic, Literal, Self

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator
from pydantic.json_schema import SkipJsonSchema
from typing_extensions import TypeVar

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
    bind: list[Comparison | Threshold | Membership | bindings.Predicate] = Field(max_length=32)
    slot: Fact
    snapshot: Snapshot
    mv_above: Fact | None

    def as_guard(self) -> bindings.Guard:
        old = [b for b in self.bind if isinstance(b, (Comparison, Threshold, Membership))]
        predicates = [b for b in self.bind if not isinstance(b, (Comparison, Threshold, Membership))]
        rules = {b.fact: b.value if b.op == 'eq' else {b.op: b.value} for b in old}
        if len(rules) != len(old):
            raise ValueError('Only one comparison per fact is allowed in a guard')
        return bindings.Guard.model_validate(
            {
                **self.model_dump(exclude={'bind'}),
                'fragment': object_fragment(self.fragment),
                'bind': rules,
                'predicates': predicates,
            }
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


OriginT = TypeVar('OriginT', bound=Zone | None)
DestinationT = TypeVar('DestinationT', bound=Zone | None)
ControllerT = TypeVar('ControllerT', covariant=True, default=Side | None)


class Object(_Object[OriginT, DestinationT], Generic[OriginT, DestinationT, ControllerT]):
    controller: ControllerT


class LinkedToken(_Object):
    """The controller depends on another participant. The created object has its own identity."""

    controller: PlayerRef


class Player(Closed):
    kind: Literal['player']
    player: Side
    guards: Guards


class _Spell(Filter[Literal['spell']]):
    zone: Zone | None


class Spell(_Spell, Generic[ControllerT]):
    controller: ControllerT


class AbilityParticipant(Filter[Literal['ability']], Generic[ControllerT]):
    controller: ControllerT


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


class CountReference(Closed):
    """A scalar supplied at announcement or by an earlier operation, never an invented bound."""

    origin: ResultName | Literal['X'] = Field(alias='from')
    at: Literal['announcement', 'result', 'payment']


class AddedCountReference(CountReference):
    """Add a printed literal to a named scalar, such as one target plus paid additions."""

    plus: Annotated[int, Field(ge=0)]


type CountOperand = Annotated[int, Field(ge=0)] | CountReference | AddedCountReference


class BoundedCount(Closed):
    kind: Literal['exact', 'up-to']
    amount: CountOperand


class CountRange(Closed):
    kind: Literal['range']
    minimum: Annotated[int, Field(ge=0)]
    maximum: Annotated[int, Field(ge=0)]

    @model_validator(mode='after')
    def ordered(self) -> Self:
        if self.minimum > self.maximum:
            raise ValueError('Participant count has reversed bounds')
        return self


class UnboundedCount(Closed):
    kind: Literal['any', 'each']


class PossibleCount(Closed):
    kind: Literal['if-possible']
    amount: Annotated[int, Field(ge=1)]


class ManaValueBudget(Closed):
    """Choose a group whose summed characteristic does not exceed one supplied limit."""

    kind: Literal['total-mana-value']
    maximum: CountOperand
    snapshot: Snapshot


def _boolean(value: object) -> object:
    # Python equates 1 and True, while the wire schema distinguishes them.
    if type(value) is not bool:
        raise ValueError('Expected a boolean')
    return value


TrueFlag = Annotated[Literal[True], BeforeValidator(_boolean)]
FalseFlag = Annotated[Literal[False], BeforeValidator(_boolean)]


class LibraryOwner(PlayerRef):
    """One earlier battlefield object's controller supplies the library owner.

    Closed freezes these fields, so their narrower relationship is immutable.
    """

    origin: ResultName = Field(alias='from')  # pyright: ignore[reportIncompatibleVariableOverride]
    role: None  # pyright: ignore[reportIncompatibleVariableOverride]
    via: Literal['controller-before-move']  # pyright: ignore[reportIncompatibleVariableOverride]


class LibraryThrough(Closed):
    """Select the prefix through the first matching card, including that card."""

    through: Text


class LibraryCount(Closed):
    """An ordered prefix per library owner, bounded by available library evidence."""

    kind: Literal['library']
    owner: Literal['you', 'each-player'] | LibraryOwner
    top: Annotated[int, Field(ge=1, strict=True)] | LibraryThrough


type ChoiceCount = BoundedCount | CountRange | UnboundedCount | PossibleCount | ManaValueBudget
type Count = ChoiceCount | LibraryCount


type EligibleObject = Object[Zone | None, Zone | None, Side | PlayerRef | None]
type EligibleSpell = Spell[Side | PlayerRef | None]
type EligibleAbility = AbilityParticipant[Side | PlayerRef | None]
type Eligible = EligibleObject | Player | EligibleSpell | EligibleAbility


class EligibleAlternatives(Closed):
    """All alternatives establish one identity, not independently chosen participants."""

    one_of: MixedTarget | Annotated[list[EligibleObject | EligibleSpell | EligibleAbility], Field(min_length=2)]

    @property
    def options(self) -> list[Eligible]:
        if isinstance(self.one_of, MixedTarget):
            return [self.one_of.player, self.one_of.permanent]
        return list(self.one_of)


class NamedParticipant(Closed):
    """A scoped declaration; references reuse its identity and multiplicity.

    Targeting is independent of both eligibility and grouping. A choice can
    establish an identity even when a later optional group contains no members.
    """

    id: ResultName
    eligible: Eligible | EligibleAlternatives
    count: ChoiceCount
    targeting: bool
    mode: RuleId | None
    distinct_from: list[ResultName]
    group_by: Literal['controller', 'owner'] | None

    @property
    def options(self) -> list[Eligible]:
        return self.eligible.options if isinstance(self.eligible, EligibleAlternatives) else [self.eligible]


class LibraryCard(Closed):
    """A stopping predicate limits the prefix, never which preceding cards are taken."""

    kind: Literal['object']
    fragment: Literal['']
    guards: list[Guard] = Field(max_length=0)
    zone: Literal['library']
    destination: Zone | None
    token: FalseFlag
    snapshot: Literal['objects']
    controller: None


class LibraryParticipant(Closed):
    """An ordered prefix cannot also be targeted, filtered or independently grouped."""

    id: ResultName
    eligible: LibraryCard
    count: LibraryCount
    targeting: FalseFlag
    mode: RuleId | None
    distinct_from: list[ResultName] = Field(max_length=0)
    group_by: None

    @property
    def options(self) -> list[Eligible]:
        return [Object.model_validate(self.eligible.model_dump())]


NamedSlot = NamedParticipant | LibraryParticipant


# Archived slots retain their exact wire form for replay. Schema generation
# exposes only named declarations to prevent new replies from losing count semantics.
type Declaration = NamedSlot | SkipJsonSchema[Slot]
