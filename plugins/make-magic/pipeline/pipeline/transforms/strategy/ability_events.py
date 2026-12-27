"""Closed Event shapes for ability inputs, earlier requirements and results.

The same name can be observed, required or produced. Each position has its
own evidence. In particular, a prior observation never declares a quantity.
"""

from typing import Literal, Self

from pydantic import Field, model_validator

from pipeline.transforms.strategy import card_rules, provision_schema
from pipeline.transforms.strategy.ability_participants import (
    AbilityParticipant,
    BoundedCount,
    Closed,
    DirectRef,
    DiscardDestination,
    DiscardOrigin,
    FalseFlag,
    Fragment,
    Guard,
    Guards,
    Line,
    LinkedToken,
    Object,
    ObjectRef,
    Operation,
    Participant,
    Player,
    PlayerRef,
    Ref,
    Role,
    Side,
    Snapshot,
    Spell,
    Text,
    TrueFlag,
    Zone,
)
from pipeline.transforms.strategy.fragments import object_fragment
from pipeline.transforms.strategy.mana_rules import Symbol
from pipeline.transforms.strategy.result_references import ResultName
from pipeline.transforms.strategy.token_rules import RuleId

# Keep names together when their roles and extra evidence agree. The catalog
# test checks all three unions against the installed vocabulary without doing
# any catalog I/O at import or schema-generation time.
ObjectEvent = Literal[
    'adapt',
    'became-monstrous',
    'became-tapped',
    'card-cloaked',
    'card-cycled',
    'card-enters-graveyard',
    'card-exiled',
    'card-manifested',
    'card-milled',
    'case-solved',
    'connive',
    'creature-attacks',
    'creature-becomes-blocked',
    'creature-evolved',
    'creature-goaded',
    'creature-suspected',
    'explore',
    'food-created',
    'permanent-destroyed',
    'permanent-dies',
    'permanent-exerted',
    'permanent-leaves-battlefield',
    'permanent-sacrificed',
    'permanent-transformed',
    'power-doubled',
    'power-toughness-changed',
    'regeneration-shield',
    'ring-bearer-chosen',
    'untap',
]
PlayerOnly = Literal[
    'amass-orcs',
    'citys-blessing',
    'discover',
    'extra-combat',
    'extra-turn',
    'investigate',
    'library-shuffled',
    'mana-doubled',
    'proliferate',
    'ring-tempts',
    'surveil',
    'upkeep-begins',
    'would-draw',
]
PlayerEvent = Literal[
    PlayerOnly, 'library-depleted', 'monarch', 'rad', 'poisoned', 'game-end', 'experience', 'energy', 'domain'
]
CountedEvent = Literal['draw-a-card', 'lifegain', 'life-loss-drain', 'mill', 'scry']
AbilityEvent = Literal['ability-activated', 'exhaust-activated']
SpellEvent = Literal['spell-cast', 'spell-on-stack']
Placement = Literal['counter-modified', 'counter-placed', 'counter-removed', 'counters-doubled']
Entry = Literal[
    'artifact-enters', 'creature-enters-battlefield', 'land-enters-battlefield', 'permanent-enters-battlefield'
]
Return = Literal['card-moved-from-exile', 'permanent-returned']
# These player Events can be observed only through their combat witnesses.
PlayerObservation = Literal[PlayerOnly, CountedEvent, 'vote', 'player-is-attacked', 'player-takes-combat-damage']
ObjectObservation = Literal[
    ObjectEvent,
    AbilityEvent,
    SpellEvent,
    Entry,
    'ability-countered',
    'became-target',
    'card-played',
    'card-revealed',
    'creature-copied',
    'creature-exploited',
    'creature-fought',
    'equipment-unattached',
    'mana-produced',
    'permanent-attached',
    'spell-copied',
    'spell-countered',
    'spell-or-ability-countered',
    'token-created',
    'counter-removed',
    'counters-doubled',
]
FlexibleEvent = Literal[
    'library-depleted',
    'monarch',
    'rad',
    'poisoned',
    'game-end',
    'experience',
    'energy',
    'domain',
    'counter-modified',
    'counter-placed',
    'combat-damage-dealt',
]
MoveEvent = Literal[Return, 'recursion-from-graveyard', 'search-library']
type Color = Literal['W', 'U', 'B', 'R', 'G']
type Duration = Literal['end-of-turn', 'next-turn', 'next-end-step', 'while-source-applies']


class _Event[E](Closed):
    """Place the operation before shared evidence on every provider and runtime shape.

    Pydantic collects fields in reverse base order. The rightmost base
    introduces the discriminator without a separate wire-schema rewrite.
    """

    event: E


class _Selector[Origin: Zone | None](Closed):
    actor: Side
    fragment: Fragment
    origin: Origin
    token: bool | None


class PriorEndpoint(
    _Selector[Zone | None], _Event[Literal[ObjectObservation, Return, 'recursion-from-graveyard', 'type-granted']]
):
    """A prerequisite points to one earlier participant, without a count or output fields."""

    subject: Literal['self', 'other', 'any']


class FlexiblePrior(
    _Selector[Zone | None], _Event[Literal[FlexibleEvent, 'search-library', 'ability-granted', 'damage-dealt']]
):
    subject: Literal['self', 'other', 'any', 'player']


class DiscardPrior(_Selector[DiscardOrigin], _Event[Literal['discard']]):
    subject: Literal['self', 'other', 'any', 'player']


class _PlayerSelector(Closed):
    event: PlayerObservation
    actor: Side
    fragment: Literal['']
    origin: None
    token: None


class PlayerPrior(_PlayerSelector):
    """A player cannot be selected by a card fragment, zone or token constraint."""

    subject: Literal['player']


class HolderEndpoint(Closed):
    """A counter kind on the holder has a different window from an Event this turn."""

    event: Literal['counter-placed']
    actor: Literal['either']
    fragment: Literal['']
    guards: list[Guard] = Field(min_length=1, max_length=1)
    subject: Literal['self']


class RequiredEvent(Closed):
    endpoint: PriorEndpoint | DiscardPrior | FlexiblePrior | PlayerPrior | HolderEndpoint
    window: Literal['this-turn', 'on-holder']
    clause: Text

    def as_required(self) -> card_rules.RequiredEvent:
        """Check graph representability during lowering, before using any dependent result.

        The graph requires a subtype for a type grant and a destination for a move
        from exile, yet disallows both details in a prior requirement. Conversion
        must surface that gap without invalidating unrelated actions at intake.
        """
        port = self.endpoint.model_dump()
        if isinstance(self.endpoint, HolderEndpoint):
            port['guards'] = [g.as_guard() for g in self.endpoint.guards]
        return card_rules.RequiredEvent.model_validate({'endpoint': port, 'window': self.window, 'clause': self.clause})

    @model_validator(mode='after')
    def check_window(self) -> Self:
        if isinstance(self.endpoint, HolderEndpoint) != (self.window == 'on-holder'):
            raise ValueError('The prior Event must match its window')
        return self


class _Observation(Closed):
    """A trigger or replacement observes a filtered role supplied by the incoming Event."""

    snapshot: Snapshot
    guards: Guards
    ordinal: Line | None

    def as_endpoint(self) -> card_rules.Endpoint:
        fields = self.model_dump(exclude={'guards'})
        if 'fragment' in fields:
            fields['fragment'] = object_fragment(fields['fragment'])
        return card_rules.Endpoint.model_validate({**fields, 'guards': [g.as_guard() for g in self.guards]})


class _Match[Origin: Zone | None](_Observation, _Selector[Origin]):
    pass


class EventMatch[E: ObjectObservation](_Match[Zone | None], _Event[E]):
    subject: Literal['self', 'other', 'any', 'deck']


class DiscardMatch(_Match[DiscardOrigin], _Event[Literal['discard']]):
    subject: Literal['self', 'other', 'any', 'player', 'deck']


class _FlexibleMatch(_Match[Zone | None]):
    subject: Literal['self', 'other', 'any', 'player', 'deck']


class FlexibleMatch[E: FlexibleEvent](_FlexibleMatch, _Event[E]):
    pass


class PlayerMatch(_Observation, _PlayerSelector):
    subject: Literal['player']


class MoveMatch(_FlexibleMatch, _Event[MoveEvent]):
    destination: Literal['hand', 'battlefield', 'library', 'exile'] | None


class DamageMatch(_FlexibleMatch, _Event[Literal['damage-dealt']]):
    amount: Line | None


class AbilityGrantMatch(_FlexibleMatch, _Event[Literal['ability-granted']]):
    granted_keyword: RuleId | None
    grant_amount: Line | None


class TypeGrantMatch(_FlexibleMatch, _Event[Literal['type-granted']]):
    granted_type: Text


type Endpoint = (
    EventMatch
    | DiscardMatch
    | FlexibleMatch
    | PlayerMatch
    | MoveMatch
    | DamageMatch
    | AbilityGrantMatch
    | TypeGrantMatch
)


class Threshold(Closed):
    """The operand and its snapshot come from the rule, never an authored expression."""

    kind: Literal['players-lost', 'unspent-mana', 'charge-counters']
    clause: Text
    minimum: Line


class SorceryTiming(Closed):
    kind: Literal['sorcery-timing']
    clause: Text


class DurationRestriction(Closed):
    kind: Literal['duration']
    clause: Text
    until: Literal['end-of-turn', 'while-source-on-battlefield']


type Restriction = Threshold | SorceryTiming | DurationRestriction


class Evidence(Closed):
    conditions: list[Text] = Field(max_length=16)
    requires: list[RequiredEvent | Restriction]

    @property
    def restrictions(self) -> tuple[Restriction, ...]:
        return tuple(r for r in self.requires if not isinstance(r, RequiredEvent))


class Test(Closed):
    participant: Ref
    guard: Guard


# A named choice shares an election, not a prerequisite on the first
# result succeeding. Null leaves older or uncertain evidence unclassified.
Optionality = bool | Operation[Literal['action']] | None


class _OutcomeFields(Evidence):
    """A result may cite a mode or depend on an earlier payment, result or participant."""

    line: Line | None
    result_id: ResultName | None
    mode: RuleId | None
    payment: ResultName | None
    guards: Guards
    after: list[Operation[Role]] = Field(max_length=1)
    check: list[Test]


class Outcome(_OutcomeFields):
    """An instruction can itself be elective or share an earlier election."""

    optional: Optionality


class TriggerAmount(Closed):
    """A property of the incoming occurrence on this route."""

    origin: Literal['trigger'] = Field(alias='from')
    property: Literal['amount', 'mana-spent']


class PowerOf(Closed):
    power_of: ObjectRef


class InheritedGrant(Closed):
    source: Ref
    eligible: Object
    kind: Literal['activated', 'triggered', 'static']


class ObjectResult(Outcome, _Event[Literal[ObjectEvent, Return]]):
    subject: Object | ObjectRef


class CollectionSize(Closed):
    """Read the whole eligible population from one named Participant."""

    members: DirectRef
    property: Literal['count']


class StatDelta(Closed):
    """Signed changes, optionally per member. Neither axis sets base characteristics."""

    power: int
    toughness: int
    per: CollectionSize | None


class StatChangeResult(Outcome, _Event[Literal['power-toughness-changed']]):
    subject: Object | ObjectRef
    delta: StatDelta


class PlayerResult(Outcome, _Event[PlayerEvent]):
    subject: Player | PlayerRef


class CountedResult(Outcome, _Event[CountedEvent]):
    subject: Player | PlayerRef
    quantity: Line | PowerOf | BoundedCount | None


class DiscardObject(Object[DiscardOrigin, DiscardDestination]):
    """CR 701.9a. A discard selects a card in hand even when the destination is implicit."""


class DiscardResult(Outcome, _Event[Literal['discard']]):
    subject: DiscardObject | DirectRef
    quantity: Line | PowerOf | None


class SpellResult(Outcome, _Event[SpellEvent]):
    subject: Spell | DirectRef


class ActivationResult(Outcome, _Event[AbilityEvent]):
    subject: AbilityParticipant | DirectRef


class CounterResult(Outcome):
    """Plain counters require an explicit claim checked against the command at admission."""

    unrestricted: TrueFlag


class CounterSpell(CounterResult, _Event[Literal['spell-countered']]):
    subject: Spell | DirectRef


class CounterAbility(CounterResult, _Event[Literal['ability-countered']]):
    subject: AbilityParticipant | DirectRef


class CounterEither(CounterResult, _Event[Literal['spell-or-ability-countered']]):
    subject: Spell | AbilityParticipant | DirectRef


class EntryResult(Outcome, _Event[Entry]):
    subject: Object | ObjectRef
    tapped: bool | None


class ReturnToPlay(Outcome, _Event[Literal['recursion-from-graveyard']]):
    subject: Object | ObjectRef
    destination: Literal['battlefield']
    tapped: bool | None


class ControlledReturnToPlay(ReturnToPlay):
    """The receiving player at entry, independent of later control changes."""

    entry_controller: Literal['you']


class ReturnToZone(Outcome, _Event[Literal['recursion-from-graveyard']]):
    subject: Object | ObjectRef
    destination: Literal['hand', 'library', 'exile']
    tapped: None


class SearchResult(Outcome, _Event[Literal['search-library']]):
    subject: Player | PlayerRef
    found: Object | None
    library_owner: Player | PlayerRef | None
    maximum: Line | None


class VoteResult(Outcome, _Event[Literal['vote']]):
    subject: Player | PlayerRef
    choice: Object | Player | Ref | Text | None


class RevealResult(Outcome, _Event[Literal['card-revealed']]):
    subject: Object | ObjectRef
    from_top: TrueFlag | None


class _PlayEvent(_Event[Literal['card-played']]):
    actor: Side | None


class PlayResult(Outcome, _PlayEvent):
    subject: Object | ObjectRef
    attribute: Literal['play-additional-land'] | None
    additional_plays: Line | None
    until: Duration | None
    from_top: TrueFlag | None


class TokenResult(Outcome, _Event[Literal['token-created']]):
    subject: Object | LinkedToken | ObjectRef
    rule: RuleId | None
    definition: ResultName | None
    quantity: Line | CollectionSize | None
    tapped: bool | None


class TypeGrantResult(Outcome, _Event[Literal['type-granted']]):
    subject: Object | Spell | ObjectRef
    granted_type: Text | None


class GrantResult(Outcome, _Event[Literal['ability-granted']]):
    subject: Object | Player | Spell | Ref
    granted_keyword: RuleId | None
    grant_amount: Line | None
    granted_ability: ResultName | None
    inherit: InheritedGrant | None
    until: Duration | None


class ManaResult(Outcome, _Event[Literal['mana-produced']]):
    subject: Object | Spell | ObjectRef
    symbol: Symbol
    spell_filter: Fragment | None
    quantity: Line | None


class PlacementResult(Outcome, _Event[Placement]):
    subject: Object | Player | Ref
    counter_kind: Text | None
    quantity: Line | TriggerAmount | None
    placer: Player | PlayerRef | None


class AttachmentResult(Outcome, _Event[Literal['permanent-attached']]):
    recipient: Object | Player | Ref
    source: Object | ObjectRef


class DetachmentResult(Outcome, _Event[Literal['equipment-unattached']]):
    recipient: Object | ObjectRef
    source: Object | ObjectRef


class CombatDamageResult(Outcome, _Event[Literal['combat-damage-dealt']]):
    recipient: Object | Player | Ref
    amount: Line | PowerOf | None
    source: Object | ObjectRef


class DamageResult(Outcome, _Event[Literal['damage-dealt']]):
    recipient: Object | Player | Ref
    amount: Line | PowerOf | TriggerAmount | None
    source: Object | Spell | ObjectRef


class TargetObservation(Outcome, _Event[Literal['became-target']]):
    """Derived from a selection. The author cannot assert a second targeting result."""

    action: Spell | AbilityParticipant | Ref
    target: Participant | Ref


class CreatureCopy(Outcome, _Event[Literal['creature-copied']]):
    original: Object | ObjectRef
    copy_result: Object | ObjectRef = Field(alias='copy')


class SpellCopy(Outcome, _Event[Literal['spell-copied']]):
    original: Spell | DirectRef
    copy_result: Spell | DirectRef = Field(alias='copy')


class Fight(Outcome, _Event[Literal['creature-fought']]):
    first: Object | ObjectRef
    second: Object | ObjectRef


class Exploit(Outcome, _Event[Literal['creature-exploited']]):
    exploiter: Object | ObjectRef
    sacrificed: Object | ObjectRef


type EventResult = (
    ObjectResult
    | StatChangeResult
    | PlayerResult
    | CountedResult
    | DiscardResult
    | SpellResult
    | ActivationResult
    | CounterSpell
    | CounterAbility
    | CounterEither
    | EntryResult
    | ControlledReturnToPlay
    | ReturnToPlay
    | ReturnToZone
    | SearchResult
    | VoteResult
    | RevealResult
    | PlayResult
    | TokenResult
    | TypeGrantResult
    | GrantResult
    | ManaResult
    | PlacementResult
    | AttachmentResult
    | DetachmentResult
    | CombatDamageResult
    | DamageResult
    | CreatureCopy
    | SpellCopy
    | Fight
    | Exploit
)


class _NonEvent(_OutcomeFields):
    """Modifiers and permissions carry any election on the rule itself."""

    optional: None


class StaticProperty(_NonEvent):
    property: Literal['double-damage', 'triple-damage']


class _Response(Closed):
    kind: Literal['spell', 'ability', 'either']
    clause: Text

    def as_response(self) -> card_rules.StackResponse:
        return card_rules.StackResponse.model_validate(self.model_dump())


class ChangeTargets(_Response):
    operation: Literal['change']
    single_only: bool
    controlled: None
    protects_you: FalseFlag


class _Counter(_Response):
    operation: Literal['counter']
    single_only: FalseFlag


class ProtectPermanent(_Counter):
    controlled: Fragment
    protects_you: bool


class ProtectPlayer(_Counter):
    controlled: None
    protects_you: TrueFlag


class ResponseOnly(_NonEvent):
    response: ChangeTargets | ProtectPermanent | ProtectPlayer
    action: DirectRef
    replacement: DirectRef | None


class KeywordEffect(Outcome):
    rule: Literal['investigate', 'earthbend']
    participant: Participant | Ref
    quantity: Line | None


class MissingResult(_NonEvent):
    unavailable: Text


class LocalReplacement(Closed):
    """Name an authored result or its shared-rule consequence, not a generated ID."""

    kind: Literal['local']
    pending: Operation[Literal['action']]
    consequence: Literal['result', 'counter-graveyard']
    outcome: ResultName
    optional: bool
    clause: Text


class TokenMultiplier(Closed):
    """Scale the eligible player's part of one creation, preserving its cause."""

    kind: Literal['multiply-tokens']
    match: Endpoint
    factor: int = Field(ge=2)
    clause: Text


class ManaRetention(Closed):
    """Only loss of unspent units is replaced. Spending and production are distinct."""

    kind: Literal['retain-mana']
    actor: Side
    color: Literal['W', 'U', 'B', 'R', 'G', 'C']
    clause: Text


class EntryCopy(Closed):
    """An optional copy changes this entrant, with a separately selected original.

    A selector establishes eligibility, not unknown copied text. That text and
    any additional quoted ability need their own admitted holder evidence.
    """

    kind: Literal['copy-entry']
    match: Endpoint
    original: Object
    optional: bool
    added_ability: Text | None
    clause: Text


type Replacement = LocalReplacement | TokenMultiplier | ManaRetention | EntryCopy


class ReplacementResult(_NonEvent):
    """Use ordinary citations, native guards and dependencies for a replace edge."""

    replace: Replacement


class ProvisionResult(_NonEvent):
    """Change an eligible action or participant without declaring a new occurrence."""

    provision: provision_schema.Rule


type Effect = (
    EventResult | StaticProperty | ResponseOnly | KeywordEffect | MissingResult | ReplacementResult | ProvisionResult
)
