"""The intrinsic, source-cited response for one card and its custom tokens.

Use Extraction.model_json_schema() for generation and Extraction.model_validate_json()
for intake. The caller owns card identity and numbered lines across faces. The
compiler resolves references, checks citations and derives the qualified results.
"""

from copy import deepcopy
from typing import TYPE_CHECKING, Annotated, Literal, Self

from pydantic import ConfigDict, Field, RootModel, model_validator
from pydantic.json_schema import DEFAULT_REF_TEMPLATE, GenerateJsonSchema, JsonSchemaMode, JsonSchemaValue

from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy import keyword_rules
from pipeline.transforms.strategy.ability_costs import ActivationCost
from pipeline.transforms.strategy.ability_costs import Cost as Cost
from pipeline.transforms.strategy.ability_events import Color, Effect, Endpoint, Evidence
from pipeline.transforms.strategy.ability_participants import (
    BoundChange,
    Closed,
    ConditionalTarget,
    CountRange,
    Declaration,
    FalseFlag,
    Guards,
    Line,
    NamedParticipant,
    Object,
    ObjectRef,
    Operation,
    Ref,
    Role,
    Side,
    Text,
    author_example,
)
from pipeline.transforms.strategy.casting_costs import _SYMBOL
from pipeline.transforms.strategy.cel_program import Condition
from pipeline.transforms.strategy.compiler_diagnostics import RuleViolation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.joint_selection import JointParticipant, validate_pairs
from pipeline.transforms.strategy.keyword_names import NumberedName, PlainPrintedName
from pipeline.transforms.strategy.result_references import ResultName
from pipeline.transforms.strategy.token_rules import RuleId


class _Keyword(Closed):
    """Each standalone operation has one source for its printed parameters."""

    def as_keyword(self) -> keyword_rules.KeywordUse:
        return keyword_rules.KeywordUse.model_validate(self.model_dump())


class PrintedKeyword(_Keyword):
    """Cite a standalone rule once for each printed occurrence, even on a second face."""

    if TYPE_CHECKING or not CANONICAL:
        name: RuleId = Field(
            description='Lowercase keyword slug with hyphens. Keep commander-ninjutsu distinct from ninjutsu.'
        )
    else:
        name: PlainPrintedName = Field(
            description=(
                'Lowercase keyword slug with hyphens. Keep commander-ninjutsu distinct from ninjutsu. '
                'Use this form only when the keyword has no dedicated declaration.'
            )
        )
    clause: Text = Field(
        description=(
            'For a plain printed keyword copy the full clause including its fee, excluding reminder text. '
            + ('' if CANONICAL else 'Leave mana, land_type and value null. ')
            + 'Keep Assist, Bargain, Cleave, Fuse, Ninjutsu and Splice '
            'on the source. Shared rules supply their prices and consequences. Author the independent spell '
            'instructions separately, keeping bracketed Cleave text on its affected results.'
        )
    )
    if TYPE_CHECKING or not CANONICAL:
        mana: None
        land_type: None
        value: None


class NumberedKeyword(_Keyword):
    if CANONICAL:
        __doc__ = 'Record the positive printed parameter as value. A granted parameter belongs on the grant.'
        model_config = ConfigDict(json_schema_extra={'examples': [{'name': 'fabricate', 'value': 2}]})

    name: NumberedName
    value: Line
    if TYPE_CHECKING or not CANONICAL:
        clause: None
        mana: None
        land_type: None


class Cycling(_Keyword):
    if CANONICAL:
        __doc__ = 'Keep the cost. Ordinary cycling has land_type null. Landcycling specifies what to find.'
        model_config = ConfigDict(
            json_schema_extra={
                'examples': [
                    {'name': 'cycling', 'mana': '{2}', 'land_type': None},
                    {'name': 'cycling', 'mana': '{1}', 'land_type': 'basic land'},
                ]
            }
        )

    name: Literal['cycling']
    if TYPE_CHECKING or not CANONICAL:
        mana: Text
        land_type: Text | None
        clause: None
        value: None
    else:
        # Match the shared cycling receipt's mana alphabet and supported searches.
        mana: Annotated[str, Field(pattern=rf'^(\{{(?:{_SYMBOL.pattern})\}})+$')]
        land_type: Literal['basic land', 'land', 'desert', 'forest', 'island', 'mountain', 'plains', 'swamp'] | None


class Populate(_Keyword):
    if CANONICAL:
        __doc__ = 'The shared rule copies a creature token. Cite this form for a standalone instruction.'
        model_config = ConfigDict(json_schema_extra={'examples': [{'name': 'populate'}]})

    name: Literal['populate']
    if TYPE_CHECKING or not CANONICAL:
        value: None
        clause: None
        mana: None
        land_type: None


class StartingDeckCondition(Closed):
    """Each starting-deck card matching the Scryfall selector must satisfy the CEL condition."""

    kind: Literal['each']
    fragment: str = Field(description='Select cards with Scryfall, including commanders. Empty selects every card.')
    condition: Text = Field(description='Boolean CEL over mana_value for each selected starting-deck card.')


class CompanionKeyword(_Keyword):
    """Cite Companion in full and supply its starting-deck condition.

    The special action and price come from the shared rule. The starting
    deck includes the commander and excludes cards in the sideboard.
    """

    model_config = ConfigDict(
        json_schema_extra={
            'examples': [
                {
                    'name': 'companion',
                    'clause': 'Companion — Each creature card in your starting deck has mana value 3 or greater.',
                    **({} if CANONICAL else {'mana': None, 'land_type': None, 'value': None}),
                    'starting_deck': {'kind': 'each', 'fragment': 't:creature', 'condition': 'mana_value >= 3'},
                }
            ]
        }
    )
    name: Literal['companion']
    clause: Text
    if TYPE_CHECKING or not CANONICAL:
        mana: None
        land_type: None
        value: None
    starting_deck: StartingDeckCondition

    def as_keyword(self) -> keyword_rules.KeywordUse:
        return keyword_rules.KeywordUse(name=self.name, clause=self.clause)


type KeywordUse = NumberedKeyword | Cycling | Populate | CompanionKeyword | PrintedKeyword


class SubjectTrigger(Closed):
    """Observe the ordinary subject of one incoming Event."""

    match: Endpoint = Field(description='Restrict the incoming Event here, before choosing any results.')
    role: Literal['subject'] | None = Field(description='Null selects the Event subject.')
    same_as: ObjectRef | None = Field(
        description='Require the specific earlier result or attached object identified by the text.'
    )


if TYPE_CHECKING or CANONICAL:

    class CollectionTrigger(Closed):
        """Observe the matching objects together in one supplied Event occurrence."""

        match: ev.EventMatch[Literal['card-enters-graveyard', 'creature-attacks']] = Field(
            description='Apply the subject, fragment and guards to each member before grouping.'
        )
        role: Literal['collection'] = Field(
            description=(
                'Use collection for "one or more" qualifying cards arriving together or creatures attacking '
                'in one declaration across defenders. Use null for each individual object. '
                'Use player-is-attacked for a trigger on each attacked player. '
                'For "into your graveyard" use actor either with event.object_owner == "you" unless the text '
                'also restricts who acted. The owner can differ from the actor or former controller.'
            )
        )
        same_as: None = Field(
            description='Use null. A collection cannot bind a single earlier object or supply one member as trigger.'
        )

    _Subject = SubjectTrigger | CollectionTrigger
    _collection_examples = [
        author_example(
            CollectionTrigger,
            {
                'match': {
                    'event': 'card-enters-graveyard',
                    'actor': 'either',
                    'fragment': 't:land',
                    'origin': None,
                    'token': False,
                    'snapshot': 'objects',
                    'guards': [
                        {
                            'slot': 'object',
                            'fragment': '',
                            'snapshot': 'objects',
                            'condition': 'event.object_owner == "you"',
                        }
                    ],
                    'ordinal': None,
                    'subject': 'any',
                },
                'role': 'collection',
                'same_as': None,
            },
        )
    ]
else:
    _Subject = SubjectTrigger
    _collection_examples = []


class _NamedTrigger[Match: Endpoint, Name: Role](Closed):
    """Observe a particular participant of a compound Event."""

    match: Match = Field(description='Apply the selector to the named role of this Event.')
    role: Name = Field(
        description=(
            'Bind the observed role, such as the damage source. Report an independent blocker or counter '
            'placer as unsupported. Never substitute the attacker or counter holder.'
            if CANONICAL
            else 'Choose the participant the trigger observes, such as the damage source.'
        )
    )
    same_as: ObjectRef | None = Field(description='Link that role to the required object, or null if independent.')


class Trigger(
    RootModel[
        _Subject
        | _NamedTrigger[
            ev.DamageMatch | ev.FlexibleMatch[Literal['combat-damage-dealt']], Literal['source', 'recipient']
        ]
        | _NamedTrigger[ev.EventMatch[Literal['spell-copied']], Literal['original', 'copy']]
        | _NamedTrigger[ev.EventMatch[Literal['became-target']], Literal['target']]
        | _NamedTrigger[ev.EventMatch[Literal['creature-exploited']], Literal['exploiter']]
        | _NamedTrigger[ev.EventMatch[Literal['creature-becomes-blocked']], Literal['blocker']]
        | _NamedTrigger[ev.FlexibleMatch[Literal['counter-placed']], Literal['placer']]
    ]
):
    """Choose a role supplied by the incoming Event. A later result can have different roles."""

    model_config = ConfigDict(
        frozen=True,
        strict=True,
        json_schema_extra={
            'examples': [
                author_example(
                    SubjectTrigger,
                    {
                        'match': {
                            'event': 'permanent-enters-battlefield',
                            'subject': 'self',
                            'actor': 'you',
                            'fragment': '',
                            'origin': None,
                            'token': None,
                            'snapshot': 'objects',
                            'guards': [],
                            'ordinal': None,
                        },
                        'role': None,
                        'same_as': None,
                    },
                ),
                {
                    'match': author_example(
                        ev.EventMatch[Literal['became-target']],
                        {
                            'event': 'became-target',
                            'subject': 'any',
                            'actor': 'opponent',
                            'fragment': '',
                            'origin': 'battlefield',
                            'token': None,
                            'snapshot': 'objects',
                            'guards': [
                                {
                                    'slot': 'object',
                                    'fragment': '',
                                    'snapshot': 'objects',
                                    'condition': 'event.object_controller == "you"',
                                }
                            ],
                            'ordinal': None,
                        },
                    ),
                    'role': 'target',
                    'same_as': None,
                },
                author_example(
                    SubjectTrigger,
                    {
                        'match': {
                            'event': 'spell-cast',
                            'subject': 'any',
                            'actor': 'either',
                            'fragment': '',
                            'origin': 'hand',
                            'token': None,
                            'snapshot': 'objects',
                            'guards': [
                                {
                                    'slot': 'object',
                                    'fragment': '',
                                    'snapshot': 'objects',
                                    'condition': 'event.object_owner == event.actor',
                                }
                            ],
                            'ordinal': None,
                        },
                        'role': None,
                        'same_as': None,
                    },
                ),
                *_collection_examples,
            ]
        },
    )

    @property
    def match(self) -> Endpoint:
        return self.root.match

    @property
    def role(self) -> Role | Literal['collection'] | None:
        return self.root.role

    @property
    def same_as(self) -> Ref | None:
        return self.root.same_as


class Step(Closed):
    """A scheduled trigger names the step and whose turn supplies it."""

    step: Literal['beginning-of-combat', 'end-step', 'draw-step', 'precombat-main', 'postcombat-main', 'cleanup']
    player: Side


class InterveningStep(Step):
    """A single holder condition must hold when the step begins and again on resolution."""

    intervening_if: Condition = Field(
        description=(
            'Test holder state in CEL at the start of this step and again on resolution. '
            'Use requires on the result for a resolution-only check.'
        ),
        examples=['event.tapped', '!event.tapped'],
    )

    @model_validator(mode='after')
    def holder_only(self) -> Self:
        from pipeline.transforms.strategy.bindings import HOLDER_STATE, Guard

        names = Guard(condition=self.intervening_if).names
        if not names or not names <= HOLDER_STATE:
            raise ValueError(
                'intervening_if must read only the holder. Available fields: ' + ', '.join(sorted(HOLDER_STATE))
            )
        return self


_Scheduled = Step | InterveningStep
if not (TYPE_CHECKING or CANONICAL):
    _Scheduled = Step


class Payment(Closed):
    """Declare one price once. Paying it can enable several results even if a payment Event is replaced."""

    if CANONICAL:
        __doc__ = """Declare a payment once. A paid result names it in payment.
        For "counter target spell unless its controller pays", declare the
        optional mana price and use spell-countered with unless_controller_pays
        referencing that id, payment null, optional false and no unrestricted.
        For a triggered sacrifice unless paid, cite the exact unless clause on the
        result of declining. If another player's decline cannot be linked, mark
        the dependent result unavailable. Keep independent results."""

    id: ResultName = Field(description='Local name used by results that depend on accepting this price.')
    line: Line = Field(description='One-based line printing the price, even when the result is on another line.')
    cost: Cost
    if TYPE_CHECKING or not CANONICAL:
        sacrifice_guards: Guards = Field(description='Restrictions on what may be sacrificed for this price.')
    else:

        @property
        def sacrifice_guards(self) -> Guards:
            return self.cost.sacrifice_guards

    optional: bool = Field(description='True when the payer may decline. Do not predict the decision.')


class Mode(Closed):
    """Group selections and results that belong to one printed option."""

    id: RuleId = Field(description='Local mode name shared by its participants and results.')
    line: Line = Field(description='One-based line of this option under the modal header.')
    cost: Cost | None


class Choices(Closed):
    """Record the allowed choices without choosing modes for the player."""

    if CANONICAL:
        __doc__ = """Keep selections and effects local to their mode. Declare the base mode bounds.
        For conditional spell modes use change on this declaration. Keep both
        single modes legal when a condition allows choosing both."""

    options: list[Mode] = Field(min_length=1, description='Printed modes of this ability in source order.')
    minimum: int = Field(ge=0, description='Fewest modes the player must choose.')
    maximum: Line = Field(description='Most modes the player may choose.')
    repeatable: bool = Field(description='Whether the same mode can be chosen more than once.')


class ConditionalChoices(Choices):
    """Keep the same printed options. Change only how many may be chosen."""

    change: BoundChange[CountRange] = Field(
        description='Give the full conditional range of distinct unpriced modes at casting.'
    )


class Citation(Evidence):
    """Clause and occurrence distinguish actions sharing a numbered source line."""

    line: Line = Field(description='One-based source line across faces. Cite the header for modes or die rows.')
    source_clause: Text | None = Field(description='Verbatim embedded ability or scheduled clause, otherwise null.')
    occurrence: Line = Field(
        description='Number abilities on the same line from 1. A second result keeps its ability number.'
    )
    id: ResultName | None = Field(description='Local name for a referenced ability, distinct from its result IDs.')


class Keyword(Citation):
    if CANONICAL:
        __doc__ = (
            'Cite a printed keyword on its own line or in a list. Use a grant for abilities conferred by an effect.'
        )

    keyword: KeywordUse

    def declaration(self) -> keyword_rules.KeywordUse:
        """A redundant citation must agree with the rule's own printed claim.

        The shared keyword resolver still has to establish that the claim is
        standalone on the cited line. Mention in an ability or reminder fails.
        """
        if self.requires or self.conditions:
            raise RuleViolation(
                'Unsupported restriction on a standalone keyword',
                code='keyword-scope',
                expected='A standalone keyword declaration has empty requires and conditions.',
                observed=f'{len(self.requires)} requirements and {len(self.conditions)} conditions.',
            )
        return self.printed_use()

    def printed_use(self) -> keyword_rules.KeywordUse:
        """Check the citation independently of the holder's eligibility."""
        use = self.keyword.as_keyword()
        if self.source_clause:
            printed = use.clause or (use.name if use.value is None else f'{use.name} {use.value}')
            if self.source_clause.casefold() != printed.casefold():
                raise ValueError('Keyword citation conflicts with its declaration')
        return use


# References can only point backward. Give the author all inputs, selections
# and prices before asking it to declare their dependent results.
type _Results[T] = Annotated[
    list[T],
    Field(min_length=1, max_length=64, description='Keep each printed result, including gaps, after its suppliers.'),
]


if TYPE_CHECKING or not CANONICAL:
    type Results = _Results[Effect]
    ActivationResults = Results
else:
    from pipeline.transforms.strategy.provision_schema import ActivatedRegulation, SharedRegulation, StaticRegulation

    type Results = _Results[ev.EffectOf[SharedRegulation]]
    type ActivationResults = _Results[ev.EffectOf[ActivatedRegulation]]


class Shared[LibraryMove: bool | None](Citation):
    payments: list[Payment] = Field(description='Contingent prices shared by dependent results.')
    choices: Choices | None = Field(description='Printed mode choices, or null for a nonmodal ability.')
    if TYPE_CHECKING or not CANONICAL:
        moves_library: LibraryMove = Field(
            description='True for movement to or from a library in costs or results. Use false for none.'
        )
    else:

        @property
        def moves_library(self) -> bool | None:
            from pipeline.transforms.strategy.movement_evidence import library_movement

            return library_movement(self)


class Selecting[LibraryMove: bool | None](Shared[LibraryMove]):
    targets: list[JointParticipant | Declaration] = Field(
        alias='participants' if CANONICAL else None,
        description=(
            'In participants declare each selection once. Reuse its id for results affecting that selection.'
            if CANONICAL
            else 'In targets declare each selection once. Reuse its id for results affecting that selection.'
        ),
        examples=[
            [
                {
                    'id': 'target_1',
                    'eligible': author_example(
                        Object,
                        {
                            'kind': 'object',
                            'zone': 'battlefield',
                            'destination': None,
                            'controller': 'either',
                            'token': None,
                            'fragment': 't:creature',
                            'guards': [],
                            'snapshot': 'objects',
                        },
                    ),
                    'count': {'kind': 'exact', 'amount': 1},
                    'targeting': True,
                    'mode': None,
                    'distinct_from': [],
                    'group_by': None,
                },
                {
                    'id': 'chosen',
                    'eligible': author_example(
                        Object,
                        {
                            'kind': 'object',
                            'zone': 'battlefield',
                            'destination': None,
                            'controller': 'you',
                            'token': None,
                            'fragment': 't:artifact',
                            'guards': [],
                            'snapshot': 'objects',
                        },
                    ),
                    'count': {'kind': 'any'},
                    'targeting': False,
                    'mode': None,
                    'distinct_from': [],
                    'group_by': None,
                },
            ]
        ],
    )

    if CANONICAL:
        # Pydantic's JSON decoder can discard the Python field name as a
        # duplicate when the alias is also present. Reject both key orders.
        @model_validator(mode='before')
        @classmethod
        def reject_duplicate_selection(cls, data: object) -> object:
            if isinstance(data, dict) and 'targets' in data and 'participants' in data:
                raise ValueError('Declare selections only in participants')
            return data

    @model_validator(mode='after')
    def joint_references(self) -> Self:
        validate_pairs(self.targets)
        return self


class _AbilityKind[K](Closed):
    """Ask which kind of action this is before its price, participants or effects."""

    kind: K = Field(description='Classify the whole ability before listing its results.')


class SpellAbility(Selecting[bool | None], _AbilityKind[Literal['spell']]):
    """Group the instructions of a resolving spell with any additional casting payment."""

    if CANONICAL and not TYPE_CHECKING:
        choices: Choices | ConditionalChoices | None = Shared.model_fields['choices']
        targets: list[JointParticipant | ConditionalTarget | Declaration] = Selecting.model_fields['targets']

    additional: Payment | None
    effects: Results


class ActivatedAbility(Selecting[bool], _AbilityKind[Literal['activated']]):
    """Keep the full price before the colon and every result of that activation together."""

    if TYPE_CHECKING or not CANONICAL:
        cost: Cost
        sacrifice_guards: Guards
    else:
        cost: ActivationCost

        @property
        def sacrifice_guards(self) -> Guards:
            return self.cost.sacrifice_guards

    effects: ActivationResults


class TriggeredAbility(Selecting[bool | None], _AbilityKind[Literal['triggered']]):
    """One triggered ability can start in several ways. All alternatives share the same results and payments."""

    triggers: list[Trigger | _Scheduled] = Field(
        min_length=1,
        description='List every alternative Event or step. Use same_as to bind the specific result observed.',
        examples=[
            [
                author_example(
                    SubjectTrigger,
                    {
                        'match': {
                            'event': 'permanent-sacrificed',
                            'actor': 'you',
                            'subject': 'self',
                            'fragment': '',
                            'guards': [],
                            'snapshot': 'objects',
                            'origin': None,
                            'ordinal': None,
                            'token': None,
                        },
                        'role': None,
                        'same_as': {'from': 'paid', 'role': None, 'via': None},
                    },
                )
            ]
        ],
    )
    missing_trigger: Text | None = Field(description='Exact unsupported trailing alternative of a modal trigger.')
    created_by: Operation[Literal['action']] | None = Field(
        description=(
            'Name the action creating a delayed or reflexive trigger. Use null for an independent trigger. '
            'For a trigger when that mana is spent to cast, name the producing activation here. '
            'Match spell-cast with the printed filter. Keep the activation even if part of the trigger is unsupported.'
            if CANONICAL
            else 'Name the action creating a delayed or reflexive trigger. Use null for an independent trigger.'
        ),
        examples=[{'from': 'entry', 'role': 'action', 'via': None}],
    )
    effects: Results


class StaticAbility(Shared[bool | None], _AbilityKind[Literal['static']]):
    """A continuous rule or replacement can constrain an Event without causing it."""

    if TYPE_CHECKING or not CANONICAL:
        modifies: Trigger | None = Field(description='Incoming Event modified by this ability, if applicable.')
        effects: Results
    else:
        effects: _Results[ev.EffectOf[StaticRegulation] | ev.EntryState | ev.EntryCounters]

        @property
        def modifies(self) -> Trigger | None:
            """Project the one incoming selector from the operation that owns it."""
            for effect in self.effects:
                if isinstance(effect, (ev.EntryCopyResult, ev.EntryState, ev.EntryCounters)):
                    return Trigger.model_validate(
                        {'match': effect.replace.match.model_dump(by_alias=True), 'role': None, 'same_as': None}
                    )
                if isinstance(effect, ev.EntryResult) and ev.own_tapped_entry(effect):
                    return Trigger.model_validate(ev.entry_supplier(effect.event))
            return None

        @model_validator(mode='after')
        def one_incoming_entry(self) -> Self:
            results = [e for e in self.effects if not isinstance(e, ev.MissingResult)]
            entries = [
                e
                for e in results
                if isinstance(e, (ev.EntryCopyResult, ev.EntryState, ev.EntryCounters))
                or (isinstance(e, ev.EntryResult) and ev.own_tapped_entry(e))
            ]
            if len(entries) > 1:
                raise ValueError('An intrinsic tapped entry or entry copy requires a unique incoming entry')
            if entries and not isinstance(entry := entries[0], ev.EntryCopyResult):
                for result in results:
                    if result is entry:
                        continue
                    if type(entry) is not ev.EntryResult or not ev.accompanies_entry(result, entry):
                        raise ValueError('A sibling must place counters on the entrant or require that entry')
            return self


class StaticParticipant(NamedParticipant):
    """A static operation can use a collection or choose without targeting."""

    targeting: FalseFlag = Field(description='Static selections do not target.')  # pyright: ignore[reportIncompatibleVariableOverride]


class StaticSelection(StaticAbility, Selecting[bool | None]):
    """Continuous effects can refer to a non-targeting collection on their own holder."""

    targets: list[StaticParticipant] = Field(  # pyright: ignore[reportIncompatibleVariableOverride]
        alias='participants' if CANONICAL else None,
        min_length=1,
        description='Declare each non-targeted selection once for this static rule.',
    )


type Ability = SpellAbility | ActivatedAbility | TriggeredAbility | StaticAbility | StaticSelection


def participant_key() -> str:
    """The submitted selection field, including inside generated holder declarations."""
    return Selecting.model_fields['targets'].alias or 'targets'


class Capture(Closed):
    if CANONICAL:
        __doc__ = 'Name a Participant from the creating action for reuse inside its token abilities.'

    id: ResultName
    binding: Ref


class TokenDefinition(Closed):
    """A custom token owns its lines and actions. Creation routes cite its definition."""

    name: Text | None
    type_line: Text
    colors: list[Color] | None
    power: int | None
    toughness: int | None
    keywords: list[Text]
    lines: list[Text]
    abilities: list[Ability]
    captures: list[Capture]


class TokenCreation(Closed):
    if CANONICAL:
        __doc__ = 'Define each noncopy custom token once. Name this definition in every matching creation result.'

    definition: ResultName
    token: TokenDefinition


class Gap(Closed):
    """Identify a mechanical instruction the contract cannot express."""

    line: Line = Field(description='One-based line containing the unsupported text.')
    reason: Text = Field(description='Identify the missing operation or restriction.')


class _AuthorSchema(GenerateJsonSchema):
    """Keep field documentation outside bare references for strict structured output."""

    def sort(self, value: JsonSchemaValue, parent_key: str | None = None) -> JsonSchemaValue:
        """Preserve declaration order in examples as well as properties."""
        if CANONICAL:
            return deepcopy(value)
        return super().sort(value, parent_key)

    def handle_ref_overrides(self, json_schema: JsonSchemaValue) -> JsonSchemaValue:
        field = super().handle_ref_overrides(json_schema)
        if '$ref' in field and len(field) > 1:
            field = field.copy()
            field['anyOf'] = [{'$ref': field.pop('$ref')}]
        return field


class Extraction(Closed):
    """Account for every supplied line of one card. Keep supported results alongside specific gaps."""

    if CANONICAL:
        __doc__ = (
            'Account for every source line. Declare each selection with its own identity and count. '
            'Declare payment operations on their action. Report gaps alongside independent results.'
        )

    abilities: list[Ability] = Field(description='Declare each ability once, before anything that references it.')
    keywords: list[Keyword] = Field(description='Standalone printed keywords with shared rule definitions.')
    tokens: list[TokenCreation] = Field(description='Custom token definitions referenced by their creators.')
    unsupported: list[Gap] = Field(description='Report unrepresented mechanics without dropping independent evidence.')
    ignored: list[Line] = Field(description='Line numbers with no separate mechanical instruction.')

    @classmethod
    def model_json_schema(
        cls,
        by_alias: bool = True,
        ref_template: str = DEFAULT_REF_TEMPLATE,
        schema_generator: type[GenerateJsonSchema] = _AuthorSchema,
        mode: JsonSchemaMode = 'validation',
        *,
        union_format: Literal['any_of', 'primitive_type_array'] = 'any_of',
    ) -> JsonSchemaValue:
        return super().model_json_schema(by_alias, ref_template, schema_generator, mode, union_format=union_format)
