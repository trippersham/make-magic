"""Participants and selectors for intrinsic abilities.

A selection introduces an identity. A reference carries that identity to another
role, possibly through a relationship such as the controller before a move.
"""

from typing import TYPE_CHECKING, Annotated, Generic, Literal, Self

from pydantic import BeforeValidator, Field, model_validator
from pydantic.json_schema import SkipJsonSchema
from typing_extensions import TypeVar

from pipeline.transforms.strategy import bindings, typed_guards
from pipeline.transforms.strategy.cel_program import (
    Condition,
    compile_condition,
    compile_scoped,
    evaluate_scoped,
    guard_guidance,
    scoped_operands,
)
from pipeline.transforms.strategy.counter_evidence import COUNTER_KEYS
from pipeline.transforms.strategy.fragments import object_fragment
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.result_references import ResultName
from pipeline.transforms.strategy.token_rules import RuleId
from pipeline.transforms.strategy.typed_guards import SELECTION_FIELDS, ValueRef
from pipeline.transforms.strategy.typed_guards import Slot as GuardSlot
from pipeline.transforms.strategy.typed_guards import Zone as Zone

Line = Annotated[int, Field(ge=1)]
Text = Annotated[str, Field(min_length=1)]
type Side = Literal['you', 'opponent', 'either']
type Snapshot = Literal['objects', 'resolution']
type DiscardOrigin = Literal['hand'] | None
type DiscardDestination = Literal['graveyard'] | None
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


class Closed(typed_guards.Closed):
    """All keys appear on the wire. An explicit null preserves unknown evidence."""


def author_example(model: type[Closed], fields: dict) -> dict:
    """Use the same wire order in the prompt and the example. Preserve archived prompt bytes."""
    if not CANONICAL:
        return fields
    return model.model_validate(fields).model_dump(mode='json', by_alias=True)


class PopulationFacts(Closed):
    """Bound size of a qualifying selection at its declared snapshot."""

    count: int = Field(ge=0)


class CountCondition(Closed):
    """Evaluate a CEL predicate on a complete count supplied by the graph."""

    condition: Text = Field(description='Boolean CEL over count. Use count >= 2 for two or more qualifying members.')

    @model_validator(mode='after')
    def bound_count(self) -> Self:
        compile_scoped(self.condition, PopulationFacts)
        return self

    def matches(self, count: int | None) -> bool | None:
        return None if count is None else evaluate_scoped(self.condition, PopulationFacts, {'count': count})


# The set of executable Scryfall predicates belongs to the graph consumer.
# Check it when resolving this specific selector, alongside the underlying
# guard, cost, or endpoint. Unsupported syntax cannot reject other abilities.
type Fragment = str


type Attachment = Literal['enchanted', 'equipped']
type Ownership = Literal['controller', 'owner', 'controller-before-move']
type Relationship = Attachment | Ownership


class Ref[Via: Relationship | None](Closed):
    """Several suppliers are alternatives for one role, never separate required roles."""

    origin: ResultName | Annotated[list[ResultName], Field(min_length=2)] = Field(
        alias='from', description='Name the supplier. A list permits any one of the distinct earlier suppliers.'
    )
    role: Role | None = Field(description='Select a role the supplier provides. Null uses its subject.')
    via: Via = Field(
        description=(
            'Keep the same participant with null. Follow a relationship only where permitted and printed.'
            if CANONICAL
            else 'Follow a printed relationship such as ownership, or null to keep the participant.'
        )
    )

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


class DirectRole[Name: Role | None](Closed):
    """Select the indicated role of exactly one earlier result, without changing participants."""

    origin: ResultName = Field(alias='from', description='Name one earlier ability or result in scope.')
    role: Name = Field(
        description=(
            'Choose the permitted role on this supplier. Null uses the default where allowed.'
            if CANONICAL
            else 'Use action for the operation itself. Otherwise name the supplied participant.'
        )
    )
    via: None = Field(description='A direct reference cannot follow a relationship.')


class Operation[Name: Role](DirectRole[Name | None]):
    """Identify one action or result. Null selects the default role of the dependency."""


# Stable template names keep each example beside the right binding in the prompt.
GUARD_EXAMPLES = {
    'player_recipient': 'event.kind == "player"',
    'hand_entry': 'event.cast && event.caster == "you" && event.cast_origin == "hand"',
    'nonmana': '!event.mana_ability',
    'tap_mana': 'event.tapped_for_mana',
    'other_cause': 'event.source_ability != action.source_ability',
    'other_object': 'event.object != event.source',
    'already_attacking': 'event.attacking && !event.declared',
    'player_destination': 'event.attack_target_kind == "player"',
    **({'keyword_activation': 'event.keyword == "cycling"'} if CANONICAL else {}),
}


class Guard(Closed):
    """Apply the filter and the CEL condition to one binding. Missing evidence leaves a comparison unknown."""

    fragment: Fragment = Field(
        description='Scryfall filter on the selected object. Use an empty string for no restriction.'
    )
    slot: GuardSlot = Field(description='Bound subject of the Scryfall filter, usually object.')
    snapshot: Snapshot = Field(
        description='Use resolution for a filter at resolution, otherwise objects. CEL fields name their own snapshots.'
    )
    condition: Condition | None = Field(
        description=(
            guard_guidance()
            if CANONICAL
            else 'Write one Boolean CEL expression using only the listed fields on this occurrence. '
            'Use null when the filter alone suffices. Never put Oracle prose here.'
        ),
        examples=list(GUARD_EXAMPLES.values()),
    )

    @model_validator(mode='after')
    def supplied_roles(self) -> Self:
        if self.condition:
            names = compile_condition(self.condition, replay=True).names
            if SELECTION_FIELDS.intersection(names):
                raise ValueError('Use a named Participant reference to supply a selected object or its controller')
            if self.reads_holder_counters and not isinstance(self, ResultGuard):
                raise ValueError('Use a self participant requirement at resolution for holder counters')
        return self

    @property
    def reads_holder_counters(self) -> bool:
        """Resolve the operand before folding a participant test into a recipient filter."""
        return bool(self.condition and compile_condition(self.condition, replay=True).names & COUNTER_KEYS.keys())

    def as_guard(self) -> bindings.Guard:
        return bindings.Guard(
            fragment=object_fragment(self.fragment),
            slot=self.slot,
            snapshot=self.snapshot,
            condition=self.condition,
        )


if TYPE_CHECKING or CANONICAL:

    class ResultGuard(Guard):
        """A result requirement can check the resolving holder before the requested result."""

        condition: Condition | None = Field(
            description='Use a Boolean Guard expression. For counters on self at resolution, '
            'index holder.counters by a supported printed kind.',
            examples=['holder.counters["charge"] >= 4'],
        )
else:
    ResultGuard = Guard


class UnresolvedGuard(Guard):
    """When an eligibility test cannot be expressed, add an unavailable guard at its binding.
    Keep each known fragment and CEL condition in a separate ordinary guard.
    Use the trigger for a shared trigger restriction,
    the participant for selection eligibility, or the result for a local prerequisite.
    A line warning alone cannot restrict an interaction. Do not repeat this guard in unsupported.
    """

    if not TYPE_CHECKING:
        fragment: Literal[''] = Field(description='Keep known filters in the participant or an ordinary guard.')
        condition: None = Field(description='Keep known CEL conditions in their own guards.')

    unavailable: Text = Field(
        pattern=r'\S',
        description=(
            'Identify the missing eligibility condition on this exact participant, trigger or result. '
            'An empty fragment alone allows every subject. A missing runtime value for a known test '
            'still uses the ordinary CEL condition.'
        ),
        examples=['The required relationship to the earlier choice has no available binding.'],
    )

    def as_guard(self) -> bindings.Guard:
        return bindings.Guard(slot=self.slot, snapshot=self.snapshot, unavailable=self.unavailable)


if TYPE_CHECKING or not CANONICAL:
    GuardEvidence = Guard
else:
    type GuardEvidence = Guard | UnresolvedGuard
Guards = Annotated[list[GuardEvidence], Field(max_length=8)]


class Filter[K](Closed):
    """Choose the participant before describing which members qualify."""

    kind: K = Field(description='Choose the participant kind before its restrictions.')
    fragment: Fragment = Field(
        description=(
            'Scryfall filter on this participant. Empty adds no restriction.'
            if CANONICAL
            else 'Additional Scryfall filter. Leave empty for a permanent. Use -t:land for nonland.'
        ),
    )
    guards: Guards = Field(description='Additional tests on the same binding.')


class _Object[Origin: Zone | None, Destination: Zone | None](Filter[Literal['object']]):
    if CANONICAL:
        fragment: Fragment = Field(
            description='Scryfall filter on this object. Empty adds no restriction.',
            examples=['t:permanent', '-t:land'],
        )
    zone: Origin = Field(description='Zone of the selected object before a move, if specified.')
    destination: Destination = Field(description='Zone it moves to, if specified.')
    token: bool | None = Field(description='True for tokens, false for nontokens, null if unrestricted.')
    snapshot: Snapshot = Field(description='When to read characteristics of the object.')


OriginT = TypeVar('OriginT', bound=Zone | None)
DestinationT = TypeVar('DestinationT', bound=Zone | None)
ControllerT = TypeVar('ControllerT', covariant=True, default=Side | None)


class Object(_Object[OriginT, DestinationT], Generic[OriginT, DestinationT, ControllerT]):
    """Select a card, permanent or token by its own characteristics.

    For a card from your hand or graveyard, use controller either and
    token false. Use event.object_owner == event.actor in an object guard
    on each eligible alternative. Choose a target in objects. For a card chosen
    as the effect resolves, use resolution for the type test.
    """

    guards: Guards = Field(
        description='Apply all guards to the same object. For a search, put eligibility tests on found.',
        examples=[
            [
                {
                    'fragment': '',
                    'slot': 'object',
                    'snapshot': 'resolution',
                    'condition': 'candidate.resolution.mana_value <= action.effective_x',
                }
            ]
        ],
    )
    controller: ControllerT = Field(
        description='Keep control separate from ownership. Use either for unrestricted control.'
    )


class LinkedToken(_Object):
    """The controller depends on another participant. The created object has its own identity."""

    controller: PlayerRef = Field(description='Bind the printed controller through the supplying participant.')


class Player(Closed):
    """A player has a side and restrictions independent of the objects they control."""

    kind: Literal['player'] = Field(description='Select the player directly.')
    player: Side = Field(description='Use either when either side qualifies.')
    guards: Guards = Field(description='Apply these tests to the selected player.')


def is_unguarded_you(value: Player | PlayerRef | None) -> bool:
    """Match the intrinsic player without replacing the declaration or following a relationship.

    A null role selects the supplier's subject. A named selection can impose
    further constraints even when its player filter alone would match.
    """
    if isinstance(value, Ref):
        return value.origin == 'you' and value.role in (None, 'subject') and value.via is None
    return type(value) is Player and value.player == 'you' and not value.guards


class _Spell(Filter[Literal['spell']]):
    zone: Zone | None = Field(description='Zone restriction on the spell, if specified.')


class Spell(_Spell, Generic[ControllerT]):
    """Select a spell separately from the card that became that spell."""

    controller: ControllerT = Field(description='Player controlling the spell.')


class AbilityParticipant(Filter[Literal['ability']], Generic[ControllerT]):
    """Select an ability independently of its source object."""

    controller: ControllerT = Field(description='Player controlling the ability.')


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

    player: Player = Field(description='Eligible player branch.' if CANONICAL else None)
    permanent: Object = Field(description='Eligible permanent branch.' if CANONICAL else None)


class Alternatives(Selection):
    one_of: MixedTarget | Annotated[list[Object | Spell | AbilityParticipant], Field(min_length=2)]

    @property
    def options(self) -> list[Participant]:
        if isinstance(self.one_of, MixedTarget):
            return [self.one_of.player, self.one_of.permanent]
        return list(self.one_of)


type Slot = ObjectSelection | PlayerSelection | SpellSelection | AbilitySelection | Alternatives


# Targets are chosen at announcement. A selection at resolution can instead
# use the modified value. Other scalars stay with their own named supplier.
ChosenX = ValueRef[Literal['action'], Literal['chosen_x']]
EffectiveX = ValueRef[Literal['action'], Literal['effective_x']]
type ScalarName = ResultName


class Offset[Supplier, Property](ValueRef[Supplier, Property]):
    """A printed addition to a supplied selection bound, such as one plus the number paid for."""

    plus: Annotated[int, Field(ge=0, description='Fixed extra choices in addition to the supplied count.')]


type NamedValue = (
    ChosenX
    | EffectiveX
    | ValueRef[Literal['announcement', 'result', 'payment'], ScalarName]
    | Offset[Literal['action'], Literal['chosen_x', 'effective_x']]
    | Offset[Literal['announcement', 'result', 'payment'], ScalarName]
)
type CountOperand = Annotated[int, Field(ge=0)] | NamedValue


class BoundedCount(Closed):
    """Keep the printed bound separate from the actual number chosen."""

    if CANONICAL:
        __doc__ = """Use payment.action for the number of kicker elections on this cast.
        Cite the printed keyword separately. Use plus for a printed offset.
        Other payments use their own id. Never infer elections from mana spent."""

    kind: Literal['exact', 'up-to'] = Field(description='Use up-to when zero through the bound are legal.')
    amount: CountOperand = Field(
        description=(
            'For X use from action with property chosen_x at announcement or effective_x at resolution. '
            'For a named supplier use its id as property.'
            if CANONICAL
            else 'Use action.chosen_x for targets locked on the stack and action.effective_x for X at resolution. '
            'Other counts name their own supplier.'
        ),
        examples=[1, {'from': 'action', 'property': 'chosen_x'}, {'from': 'payment', 'property': 'action', 'plus': 1}],
    )


class CountRange(Closed):
    """The printed minimum and maximum are both inclusive."""

    kind: Literal['range'] = Field(description='A choice between two bounds.')
    minimum: Annotated[int, Field(ge=0)] = Field(description='Fewest participants allowed.')
    maximum: Annotated[int, Field(ge=0)] = Field(description='Most participants allowed.')

    @model_validator(mode='after')
    def ordered(self) -> Self:
        if self.minimum > self.maximum:
            raise ValueError('Participant count has reversed bounds')
        return self


class UnboundedCount(Closed):
    """Preserve an unlimited selection without guessing a count."""

    kind: Literal['any', 'each'] = Field(description='Any permits zero. Each includes every eligible member.')


class PossibleCount(Closed):
    """A required choice limited by availability."""

    kind: Literal['if-possible'] = Field(description='Use for a choice required if possible.')
    amount: Annotated[int, Field(ge=1)] = Field(description='Printed count before checking available choices.')


class ManaValueBudget(Closed):
    """Choose a group whose summed characteristic does not exceed one supplied limit."""

    kind: Literal['total-mana-value'] = Field(
        description='Limit the sum, regardless of group size.' if CANONICAL else None
    )
    maximum: CountOperand = Field(description='Upper bound shared by the whole selection.')
    snapshot: Snapshot = Field(description='When to read mana values for the group.')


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

    origin: ResultName = Field(  # pyright: ignore[reportIncompatibleVariableOverride]
        alias='from', description='Earlier battlefield object.' if CANONICAL else None
    )
    role: None = Field(  # pyright: ignore[reportIncompatibleVariableOverride]
        description='Use the supplied subject.' if CANONICAL else None
    )
    via: Literal['controller-before-move'] = Field(  # pyright: ignore[reportIncompatibleVariableOverride]
        description='Read control immediately before the move.' if CANONICAL else None
    )


class LibraryThrough(Closed):
    """Select the prefix through the first matching card, including that card."""

    through: Text = Field(
        description='Scryfall filter on the stopping card. Include all preceding cards.' if CANONICAL else None,
        examples=['-t:land'] if CANONICAL else None,
    )


class LibraryCount(Closed):
    """An ordered prefix per library owner, bounded by available library evidence."""

    kind: Literal['library'] = Field(description='Take cards in library order.' if CANONICAL else None)
    owner: Literal['you', 'each-player'] | LibraryOwner = Field(
        description='Apply the prefix separately to each indicated library.' if CANONICAL else None
    )
    top: Annotated[int, Field(ge=1, strict=True)] | LibraryThrough = Field(
        description='Read from the top to this many cards or through a first match.' if CANONICAL else None
    )


type ChoiceCount = BoundedCount | CountRange | UnboundedCount | PossibleCount | ManaValueBudget
type Count = ChoiceCount | LibraryCount


type EligibleObject = Object[Zone | None, Zone | None, Side | PlayerRef | None]
type EligibleSpell = Spell[Side | PlayerRef | None]
type EligibleAbility = AbilityParticipant[Side | PlayerRef | None]
type Eligible = Annotated[
    EligibleObject | Player | EligibleSpell | EligibleAbility,
    Field(description='Use one participant kind and apply all its restrictions together.' if CANONICAL else None),
]


class EligibleAlternatives(Closed):
    """All alternatives establish one identity, not independently chosen participants."""

    one_of: MixedTarget | Annotated[list[EligibleObject | EligibleSpell | EligibleAbility], Field(min_length=2)] = (
        Field(description='Alternative ways to qualify for this one selection.')
    )

    @property
    def options(self) -> list[Eligible]:
        if isinstance(self.one_of, MixedTarget):
            return [self.one_of.player, self.one_of.permanent]
        return list(self.one_of)


class NamedParticipant(Closed):
    """One selection can supply many results. Keep it even if another group may be empty."""

    id: ResultName = Field(
        description='Local name for this selection. Reuse it whenever the same participants are required.'
    )
    eligible: Eligible | EligibleAlternatives = Field(
        description='Who or what qualifies. Put alternatives for the same selection in one_of.'
    )
    count: ChoiceCount = Field(description='Number to select, independent of how many results succeed.')
    targeting: bool = Field(description='True only for a target. A choice alone does not cause targeting.')
    mode: RuleId | None = Field(description='Mode owning this selection, or null if shared.')
    distinct_from: list[ResultName] = Field(
        description='Exclude self or earlier selections only where the text requires distinct participants.'
    )
    group_by: Literal['controller', 'owner'] | None = Field(
        description='Apply the count separately per owner or controller, or null for one group.'
    )

    @property
    def options(self) -> list[Eligible]:
        return self.eligible.options if isinstance(self.eligible, EligibleAlternatives) else [self.eligible]


class CastOperands(Closed):
    """Announcement evidence, before targets or payment (CR 601.2b)."""

    kicker_count: int = Field(ge=0)
    controls_commander: bool


class BoundChange[Bound](Closed):
    """Replace only the count when this printed condition holds on the proposed spell."""

    clause: Text = Field(description='Quote the condition on the spell or its modal header.')
    condition: Text = Field(
        description='Boolean CEL at announcement over '
        + scoped_operands(CastOperands)
        + '. Count elections before payment. Check control, independent of ownership.',
        examples=['kicker_count > 0', 'controls_commander'],
    )
    count: Bound = Field(description='Full replacement bounds. Keep the ordinary bounds on the same declaration.')

    def applies(self, kicker_count: int | None, controls_commander: bool | None) -> bool | None:
        values = {'kicker_count': kicker_count, 'controls_commander': controls_commander}
        return evaluate_scoped(self.condition, CastOperands, {k: v for k, v in values.items() if v is not None})

    @model_validator(mode='after')
    def checked(self) -> Self:
        if not compile_scoped(self.condition, CastOperands).names:
            raise ValueError('A change of bounds must reference a cast operand')
        return self


class ConditionalTarget(NamedParticipant):
    """Declare one target group even when the cast permits a different number."""

    change: BoundChange[BoundedCount | CountRange | UnboundedCount] = Field(
        description='For a change in the number of targets keep one selection. Use any to include zero.'
    )

    @model_validator(mode='after')
    def target(self) -> Self:
        if not self.targeting or self.change.count.kind == 'each':
            raise ValueError('A conditional target count needs a targeted choice')
        return self


class LibraryCard(Closed):
    """A stopping predicate limits the prefix, never which preceding cards are taken."""

    kind: Literal['object'] = Field(description='Take the actual card.' if CANONICAL else None)
    fragment: Literal[''] = Field(description='Leave empty to keep every card in the prefix.' if CANONICAL else None)
    guards: list[Guard] = Field(
        max_length=0, description='Put the stopping test on top.through.' if CANONICAL else None
    )
    zone: Literal['library'] = Field(description='Read cards in the indicated library.' if CANONICAL else None)
    destination: Zone | None = Field(description='Where these cards move, if specified.' if CANONICAL else None)
    token: FalseFlag = Field(description='Library cards are nontokens.' if CANONICAL else None)
    snapshot: Literal['objects'] = Field(description='Read the ordered library cards.' if CANONICAL else None)
    controller: None = Field(description='The library owner determines the source.' if CANONICAL else None)


class LibraryParticipant(Closed):
    """An ordered prefix cannot also be targeted, filtered or independently grouped."""

    id: ResultName = Field(description='Refer to this ordered selection by name.' if CANONICAL else None)
    eligible: LibraryCard = Field(description='Keep the whole prefix.' if CANONICAL else None)
    count: LibraryCount = Field(description='Identify the library and stopping point.' if CANONICAL else None)
    targeting: FalseFlag = Field(description='Taking a prefix does not target its cards.' if CANONICAL else None)
    mode: RuleId | None = Field(description='Owning mode, or null if shared.' if CANONICAL else None)
    distinct_from: list[ResultName] = Field(
        max_length=0, description='No exclusions within the prefix.' if CANONICAL else None
    )
    group_by: None = Field(description='Library ownership already partitions the cards.' if CANONICAL else None)

    @property
    def options(self) -> list[Eligible]:
        return [Object.model_validate(self.eligible.model_dump())]


NamedSlot = NamedParticipant | LibraryParticipant


# Archived slots retain their exact wire form for replay. Schema generation
# exposes only named declarations to prevent new replies from losing count semantics.
if TYPE_CHECKING or not CANONICAL:
    type Declaration = NamedSlot | SkipJsonSchema[Slot]
else:
    type Declaration = NamedSlot
