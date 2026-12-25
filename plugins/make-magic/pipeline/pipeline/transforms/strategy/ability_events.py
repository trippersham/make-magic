"""Closed Event shapes for ability inputs, earlier requirements and results.

The same name can be observed, required or produced. Each position has its
own evidence. In particular, a prior observation never declares a quantity.
"""

from typing import Annotated, Literal, Self

from pydantic import BeforeValidator, Field, model_validator

from pipeline.transforms.strategy import card_rules
from pipeline.transforms.strategy.ability_participants import (
    AbilityParticipant,
    Closed,
    DiscardDestination,
    DiscardOrigin,
    Fragment,
    Guard,
    Guards,
    Line,
    LinkedToken,
    Object,
    Participant,
    Player,
    Ref,
    Side,
    Snapshot,
    Spell,
    Text,
    Zone,
)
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
PlayerObservation = Literal[PlayerOnly, CountedEvent, 'vote']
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


class _Selector[Origin: Zone | None](Closed):
    actor: Side
    fragment: Fragment
    origin: Origin
    token: bool | None


class PriorEndpoint(_Selector[Zone | None]):
    """A prerequisite points to one earlier participant, without a count or output fields."""

    event: Literal[ObjectObservation, Return, 'recursion-from-graveyard', 'type-granted']
    subject: Literal['self', 'other', 'any']


class FlexiblePrior(_Selector[Zone | None]):
    event: Literal[FlexibleEvent, 'search-library', 'ability-granted', 'damage-dealt']
    subject: Literal['self', 'other', 'any', 'player']


class DiscardPrior(_Selector[DiscardOrigin]):
    event: Literal['discard']
    subject: Literal['self', 'other', 'any', 'player']


class PlayerPrior(Closed):
    """A player cannot be selected by a card fragment, zone or token constraint."""

    event: PlayerObservation
    actor: Side
    fragment: Literal['']
    token: None
    origin: None
    subject: Literal['player']


class HolderEndpoint(Closed):
    """A counter kind on the holder has a different window from an Event this turn."""

    event: Literal['counter-placed']
    subject: Literal['self']
    actor: Literal['either']
    fragment: Literal['']
    guards: list[Guard] = Field(min_length=1, max_length=1)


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


class _Match[Origin: Zone | None](_Selector[Origin]):
    """A trigger or replacement observes a filtered role supplied by the incoming Event."""

    snapshot: Snapshot
    guards: Guards
    ordinal: Line | None

    def as_endpoint(self) -> card_rules.Endpoint:
        return card_rules.Endpoint.model_validate(
            {**self.model_dump(exclude={'guards'}), 'guards': [g.as_guard() for g in self.guards]}
        )


class EventMatch[E: ObjectObservation](_Match[Zone | None]):
    event: E
    subject: Literal['self', 'other', 'any', 'deck']


class DiscardMatch(_Match[DiscardOrigin]):
    event: Literal['discard']
    subject: Literal['self', 'other', 'any', 'player', 'deck']


class _FlexibleMatch(_Match[Zone | None]):
    subject: Literal['self', 'other', 'any', 'player', 'deck']


class FlexibleMatch[E: FlexibleEvent](_FlexibleMatch):
    event: E


class PlayerMatch(PlayerPrior):
    snapshot: Snapshot
    guards: Guards
    ordinal: Line | None

    def as_endpoint(self) -> card_rules.Endpoint:
        return card_rules.Endpoint.model_validate(
            {**self.model_dump(exclude={'guards'}), 'guards': [g.as_guard() for g in self.guards]}
        )


class MoveMatch(_FlexibleMatch):
    event: MoveEvent
    destination: Literal['hand', 'battlefield', 'library', 'exile'] | None


class DamageMatch(_FlexibleMatch):
    event: Literal['damage-dealt']
    amount: Line | None


class AbilityGrantMatch(_FlexibleMatch):
    event: Literal['ability-granted']
    granted_keyword: RuleId | None
    grant_amount: Line | None


class TypeGrantMatch(_FlexibleMatch):
    event: Literal['type-granted']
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


class Evidence(Closed):
    conditions: list[Text] = Field(max_length=16)
    requires: list[RequiredEvent]


class Test(Closed):
    participant: Ref
    guard: Guard


class Outcome(Evidence):
    """A result may cite a mode or depend on an earlier payment, result or participant."""

    line: Line | None
    result_id: ResultName | None
    mode: RuleId | None
    payment: ResultName | None
    guards: Guards
    after: list[Ref]
    check: list[Test]


class PowerOf(Closed):
    power_of: Ref


class InheritedGrant(Closed):
    source: Ref
    eligible: Object
    kind: Literal['activated', 'triggered', 'static']


class ObjectResult(Outcome):
    event: Literal[ObjectEvent, Return]
    subject: Object | Ref


class PlayerResult(Outcome):
    event: PlayerEvent
    subject: Player | Ref


class CountedResult(Outcome):
    event: CountedEvent
    subject: Player | Ref
    quantity: Line | PowerOf | None


class DiscardObject(Object[DiscardOrigin, DiscardDestination]):
    """CR 701.9a. A discard selects a card in hand even when the destination is implicit."""


class DiscardResult(Outcome):
    event: Literal['discard']
    subject: DiscardObject | Ref
    quantity: Line | PowerOf | None


class SpellResult(Outcome):
    event: SpellEvent
    subject: Spell | Ref


class ActivationResult(Outcome):
    event: AbilityEvent
    subject: AbilityParticipant | Ref


def _boolean(value: object) -> object:
    # Python equates 1 and True, while the wire schema distinguishes them.
    if type(value) is not bool:
        raise ValueError('Expected a boolean')
    return value


TrueFlag = Annotated[Literal[True], BeforeValidator(_boolean)]
FalseFlag = Annotated[Literal[False], BeforeValidator(_boolean)]


class CounterResult(Outcome):
    """Plain counters require an explicit claim checked against the command at admission."""

    unrestricted: TrueFlag


class CounterSpell(CounterResult):
    event: Literal['spell-countered']
    subject: Spell | Ref


class CounterAbility(CounterResult):
    event: Literal['ability-countered']
    subject: AbilityParticipant | Ref


class CounterEither(CounterResult):
    event: Literal['spell-or-ability-countered']
    subject: Spell | AbilityParticipant | Ref


class EntryResult(Outcome):
    event: Entry
    subject: Object | Ref
    tapped: bool | None


class ReturnToPlay(Outcome):
    event: Literal['recursion-from-graveyard']
    subject: Object | Ref
    destination: Literal['battlefield']
    tapped: bool | None


class ReturnToZone(Outcome):
    event: Literal['recursion-from-graveyard']
    subject: Object | Ref
    destination: Literal['hand', 'library', 'exile']
    tapped: None


class SearchResult(Outcome):
    event: Literal['search-library']
    subject: Player | Ref
    found: Object | None
    library_owner: Player | Ref | None
    maximum: Line | None


class VoteResult(Outcome):
    event: Literal['vote']
    subject: Player | Ref
    choice: Object | Player | Ref | Text | None


class RevealResult(Outcome):
    event: Literal['card-revealed']
    subject: Object | Ref
    from_top: TrueFlag | None


class PlayResult(Outcome):
    event: Literal['card-played']
    subject: Object | Ref
    actor: Side | None
    attribute: Literal['play-additional-land'] | None
    additional_plays: Line | None
    until: Duration | None
    from_top: TrueFlag | None


class TokenResult(Outcome):
    event: Literal['token-created']
    subject: Object | LinkedToken | Ref
    rule: RuleId | None
    definition: ResultName | None
    quantity: Line | None
    tapped: bool | None


class TypeGrantResult(Outcome):
    event: Literal['type-granted']
    subject: Object | Spell | Ref
    granted_type: Text | None


class GrantResult(Outcome):
    event: Literal['ability-granted']
    subject: Object | Player | Spell | Ref
    granted_keyword: RuleId | None
    grant_amount: Line | None
    granted_ability: ResultName | None
    inherit: InheritedGrant | None
    until: Duration | None


class ManaResult(Outcome):
    event: Literal['mana-produced']
    subject: Object | Spell | Ref
    symbol: Symbol
    spell_filter: Fragment | None
    quantity: Line | None


class PlacementResult(Outcome):
    event: Placement
    subject: Object | Player | Ref
    counter_kind: Text | None
    quantity: Line | None
    placer: Player | Ref | None


class AttachmentResult(Outcome):
    event: Literal['permanent-attached']
    source: Object | Ref
    recipient: Object | Player | Ref


class DetachmentResult(Outcome):
    event: Literal['equipment-unattached']
    source: Object | Ref
    recipient: Object | Ref


class CombatDamageResult(Outcome):
    event: Literal['combat-damage-dealt']
    recipient: Object | Player | Ref
    amount: Line | PowerOf | None
    source: Object | Ref


class DamageResult(Outcome):
    event: Literal['damage-dealt']
    recipient: Object | Player | Ref
    amount: Line | PowerOf | None
    source: Object | Spell | Ref


class TargetObservation(Outcome):
    """Derived from a selection. The author cannot assert a second targeting result."""

    event: Literal['became-target']
    action: Spell | AbilityParticipant | Ref
    target: Participant | Ref


class CreatureCopy(Outcome):
    event: Literal['creature-copied']
    original: Object | Ref
    copy_result: Object | Ref = Field(alias='copy')


class SpellCopy(Outcome):
    event: Literal['spell-copied']
    original: Spell | Ref
    copy_result: Spell | Ref = Field(alias='copy')


class Fight(Outcome):
    event: Literal['creature-fought']
    first: Object | Ref
    second: Object | Ref


class Exploit(Outcome):
    event: Literal['creature-exploited']
    exploiter: Object | Ref
    sacrificed: Object | Ref


type EventResult = (
    ObjectResult
    | PlayerResult
    | CountedResult
    | DiscardResult
    | SpellResult
    | ActivationResult
    | CounterSpell
    | CounterAbility
    | CounterEither
    | EntryResult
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


class StaticProperty(Outcome):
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


class ResponseOnly(Outcome):
    response: ChangeTargets | ProtectPermanent | ProtectPlayer
    action: Ref
    replacement: Ref | None


class KeywordEffect(Outcome):
    rule: Literal['investigate', 'earthbend']
    participant: Participant | Ref
    quantity: Line | None


class MissingResult(Outcome):
    unavailable: Text


type Effect = EventResult | StaticProperty | ResponseOnly | KeywordEffect | MissingResult
