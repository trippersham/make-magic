"""Closed Event shapes for ability inputs, earlier requirements and results.

The same name can be observed, required or produced. Each position has its
own evidence. In particular, a prior observation never declares a quantity.
"""

from typing import TYPE_CHECKING, Literal, Self, TypeGuard

from pydantic import ConfigDict, Field, NegativeInt, PositiveInt, ValidationInfo, field_validator, model_validator

from pipeline.transforms.strategy import card_rules, copy_values, provision_schema
from pipeline.transforms.strategy.ability_participants import (
    AbilityParticipant,
    BoundedCount,
    Closed,
    CountCondition,
    DirectRef,
    DirectRole,
    DiscardDestination,
    DiscardOrigin,
    EffectiveX,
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
    ResultGuard,
    Role,
    Side,
    Snapshot,
    Spell,
    Text,
    TrueFlag,
    Zone,
    author_example,
)
from pipeline.transforms.strategy.cel_program import (
    HISTORICAL_INPUT,
    Condition,
    compile_condition,
    compile_scoped,
    evaluate_scoped,
)
from pipeline.transforms.strategy.counter_evidence import COUNTER_KEYS, HOLDER_ALIASES, CounterKind
from pipeline.transforms.strategy.fragments import object_fragment
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.mana_rules import IDENTITY, Symbol
from pipeline.transforms.strategy.provision_regulation import ActivationLimit, Commander
from pipeline.transforms.strategy.result_references import ResultName
from pipeline.transforms.strategy.token_rules import RuleId
from pipeline.transforms.strategy.typed_guards import ValueRef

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
    'card-put-into-hand',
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
PlayerObservation = Literal[
    PlayerOnly, CountedEvent, 'life-total-set', 'vote', 'player-is-attacked', 'player-takes-combat-damage'
]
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
    'creature-unblocked',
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

    event: E = Field(description='Identify the printed operation.')


class _Selector[Origin: Zone | None](Closed):
    actor: Side = Field(description='On became-target use the targeting actor. Filter target control separately.')
    fragment: Fragment = Field(description='Scryfall filter on this role, empty if unrestricted.')
    origin: Origin = Field(description='Required starting zone, if any.')
    token: bool | None = Field(description='True for tokens, false for nontokens, null for either.')


class PriorEndpoint(
    _Selector[Zone | None], _Event[Literal[ObjectObservation, Return, 'recursion-from-graveyard', 'type-granted']]
):
    """A prerequisite points to one earlier participant, without a count or output fields."""

    if CANONICAL:
        __doc__ = (
            'Require a prior occurrence on an object. Prior type grants and moves from exile cannot '
            'retain the required subtype or destination here. Report those dependencies as unsupported.'
        )

    subject: Literal['self', 'other', 'any'] = Field(
        description='Self identifies the holder, even if its types change. Other excludes it. Any allows either.'
    )


class FlexiblePrior(
    _Selector[Zone | None],
    _Event[Literal[FlexibleEvent, 'search-library', 'ability-granted', 'damage-dealt', 'damage-prevented']],
):
    """A prior condition can refer to an object or a player."""

    subject: Literal['self', 'other', 'any', 'player'] = Field(description='Choose the subject named in the condition.')


class DiscardPrior(_Selector[DiscardOrigin], _Event[Literal['discard']]):
    """Require an earlier discard by a player or of a specific card."""

    subject: Literal['self', 'other', 'any', 'player'] = Field(
        description='Select the discarded object or the discarding player.'
    )


class _PlayerSelector(Closed):
    event: PlayerObservation = Field(description='Player Event named in the condition.')
    actor: Side = Field(description='Side of the player experiencing this Event.')
    fragment: Literal[''] = Field(description='Players have no card filter.')
    origin: None = Field(description='Players have no starting zone.')
    token: None = Field(description='Players have no token status.')


class PlayerPrior(_PlayerSelector):
    """A player cannot be selected by a card fragment, zone or token constraint."""

    subject: Literal['player'] = Field(description='Require an earlier Event affecting this player.')


class HolderEndpoint(Closed):
    """A counter kind on the holder has a different window from an Event this turn."""

    event: Literal['counter-placed']
    actor: Literal['either']
    fragment: Literal['']
    guards: list[Guard] = Field(
        min_length=1, max_length=1, description='Identify the required kind of counter on this holder.'
    )
    subject: Literal['self']


class RequiredEvent(Closed):
    """A prerequisite can enable a result without triggering it or proving a payment."""

    endpoint: PriorEndpoint | DiscardPrior | FlexiblePrior | PlayerPrior | HolderEndpoint = Field(
        description='Specify which earlier Event qualifies.'
    )
    window: Literal['this-turn', 'on-holder'] = Field(
        description='Use on-holder for counter evidence on this holder and this-turn for a prior occurrence.'
    )
    clause: Text = Field(description='Quote the full condition from the cited line.')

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

    snapshot: Snapshot = Field(description='When to apply the incoming filter.')
    guards: Guards = Field(description='Tests on the same incoming occurrence.')
    ordinal: Line | None = Field(description='Printed occurrence number such as the second draw, otherwise null.')

    def _endpoint_fields(self) -> dict:
        return self.model_dump(exclude={'guards'})

    def as_endpoint(self) -> card_rules.Endpoint:
        fields = self._endpoint_fields()
        if 'fragment' in fields:
            fields['fragment'] = object_fragment(fields['fragment'])
        return card_rules.Endpoint.model_validate({**fields, 'guards': [g.as_guard() for g in self.guards]})


class _Match[Origin: Zone | None](_Observation, _Selector[Origin]):
    pass


class EventMatch[E: ObjectObservation](_Match[Zone | None], _Event[E]):
    """Observe an Event on a qualifying object, spell or ability."""

    subject: Literal['self', 'other', 'any', 'deck'] = Field(
        description='Self identifies the holder, even if its types change. Other excludes it. Any allows either.'
    )


class DiscardMatch(_Match[DiscardOrigin], _Event[Literal['discard']]):
    """Observe the card discarded or the discarding player."""

    subject: Literal['self', 'other', 'any', 'player', 'deck'] = Field(
        description='Use player for the discarding player.'
    )


class _FlexibleMatch(_Match[Zone | None]):
    subject: Literal['self', 'other', 'any', 'player', 'deck'] = Field(
        description='Identify the observed subject. Self refers to the holder.'
    )


class FlexibleMatch[E: FlexibleEvent](_FlexibleMatch, _Event[E]):
    """Select the printed subject of an Event with more than one possible participant kind."""


class PlayerMatch(_Observation, _PlayerSelector):
    """Observe what happens to a player."""

    subject: Literal['player'] = Field(description='Bind the player identified by actor.')


class MoveMatch(_FlexibleMatch, _Event[MoveEvent]):
    """Check the same object across the required move."""

    destination: Literal['hand', 'battlefield', 'library', 'exile'] | None = Field(
        description='Required ending zone, if specified.'
    )


class DamageMatch(_FlexibleMatch, _Event[Literal['damage-dealt', 'damage-prevented']]):
    """Observe the recipient of a hit or of successful prevention.

    A source guard selects the dealer. For prevention "this way", compare
    event.source_ability with action.source_ability in a typed guard.
    """

    guards: Guards = Field(
        description=(
            'For a restriction on who controls the source dealing damage, use source_controller '
            'on the source slot. The recipient has its own actor. Example for a source you control'
        ),
        examples=[
            [
                author_example(
                    Guard,
                    {
                        'fragment': '',
                        'condition': 'event.source_controller == "you"',
                        'slot': 'source',
                        'snapshot': 'objects',
                    },
                )
            ]
        ],
    )
    amount: Line | None = Field(
        description='Exact damage dealt or actually prevented. Use null for any positive amount.',
        examples=[None, 2],
    )


if TYPE_CHECKING or CANONICAL:
    from pipeline.transforms.strategy.keyword_names import NumberedGrantName, PlainGrantName

    class KeywordGrant(Closed):
        """Keep the exact slug even when the shared rules cannot expand the keyword."""

        keyword: PlainGrantName

    class NumberedGrant(Closed):
        """Supply the printed number, including a generic mana cost for ward."""

        keyword: Literal[NumberedGrantName, 'ward']
        amount: PositiveInt


class AbilityGrantMatch(_FlexibleMatch, _Event[Literal['ability-granted']]):
    """Observe the grant independently of any later activation."""

    if TYPE_CHECKING or not CANONICAL:
        granted_keyword: RuleId | None = Field(description='Shared keyword granted, if specified.')
        grant_amount: Line | None = Field(description='Printed keyword value, if specified.')
    else:
        grant: KeywordGrant | NumberedGrant | None = Field(
            description='Require this grant on the incoming Event. Null observes any grant.',
            examples=[None, {'keyword': 'flying'}, {'keyword': 'ward', 'amount': 2}],
        )

        def _endpoint_fields(self) -> dict:
            fields = super()._endpoint_fields()
            grant = fields.pop('grant')
            if grant:
                fields.update(granted_keyword=grant['keyword'], grant_amount=grant.get('amount'))
            return fields


class TypeGrantMatch(_FlexibleMatch, _Event[Literal['type-granted']]):
    """Observe an object gaining a type."""

    granted_type: Text = Field(description='Exact type the subject must gain.')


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


SORCERY_TIMING = 'event.priority && event.own_main_phase && event.empty_stack'


_ActionKind = Literal['players-lost', 'unspent-mana', 'charge-counters', 'sorcery-timing']
if TYPE_CHECKING or CANONICAL:
    _RestrictionKind = _ActionKind | Literal['own-turn', 'opponent-turn', 'actor-off-turn', 'trigger-limit']
else:
    _RestrictionKind = _ActionKind


class ActionRestriction(Closed):
    """Use kind to identify the evidence and timing. Test exactly the printed restriction in CEL."""

    model_config = ConfigDict(
        json_schema_extra={
            'examples': [
                {
                    'kind': 'sorcery-timing',
                    'clause': 'Activate only as a sorcery.',
                    'condition': SORCERY_TIMING,
                },
                {
                    'kind': 'players-lost',
                    'clause': 'if three or more players have lost the game',
                    'condition': 'event.players_lost >= 3',
                },
                {
                    'kind': 'unspent-mana',
                    'clause': 'as long as you have four or more unspent mana',
                    'condition': 'event.unspent_mana >= 4',
                },
                {
                    'kind': 'charge-counters',
                    'clause': '5+',
                    'condition': 'holder.counters["charge"] >= 5' if CANONICAL else 'event.charge_counters >= 5',
                },
                *(
                    [
                        {
                            'kind': 'own-turn',
                            'clause': 'Activate only during your turn.',
                            'condition': 'event.own_turn',
                        },
                        {
                            'kind': 'opponent-turn',
                            'clause': "during an opponent's turn",
                            'condition': 'event.opponent_turn',
                        },
                        {
                            'kind': 'actor-off-turn',
                            'clause': "if it's not their turn",
                            'condition': 'event.actor != event.turn_player',
                        },
                        {
                            'kind': 'trigger-limit',
                            'clause': 'This ability triggers only once each turn.',
                            'condition': 'event.prior_triggers == 0',
                        },
                    ]
                    if CANONICAL
                    else []
                ),
            ]
        }
    )
    kind: _RestrictionKind = Field(
        description='Select the intervening condition, current mana pool, Station band or activation window.'
    )
    clause: Text = Field(description='Quote the complete printed restriction, including the plus sign on a band.')
    condition: Condition = Field(
        description=(
            'Use own_turn or opponent_turn independently of phase. Test prior_triggers == 0 for once each turn.'
            ' For an intervening off-turn check, compare the tapper or caster to the active player.'
            ' Use all three sorcery tests only for sorcery timing, or >= for printed minimum counts.'
            if CANONICAL
            else 'Use the matching integer field with >= and the printed bound, or all three sorcery timing tests.'
        )
    )


class DurationRestriction(Closed):
    """Cite the duration of the affected result separately from the ability's activation window."""

    kind: Literal['duration'] = Field(description='Limit the lifetime of this result.')
    clause: Text = Field(description='Quote the printed duration.')
    until: Literal['end-of-turn', 'while-source-on-battlefield'] = Field(description='When the result expires.')


class PresenceFacts(Closed):
    """The location of the bound source at one check window."""

    source_zone: Literal['hand', 'library', 'graveyard', 'battlefield', 'stack', 'exile', 'command']


class SourcePresence(Closed):
    """An intervening source condition applies at trigger and resolution (CR 603.4)."""

    model_config = ConfigDict(
        json_schema_extra={
            'examples': [
                {
                    'kind': 'source-presence',
                    'clause': 'if this permanent is on the battlefield',
                    'condition': 'source_zone == "battlefield"',
                }
            ]
        }
    )
    kind: Literal['source-presence'] = Field(
        description='Use on the triggered ability, once for all dependent results.'
    )
    clause: Text = Field(description='Quote the complete intervening source-zone clause.')
    condition: Text = Field(
        description='CEL on source_zone only, e.g. source_zone in ["command", "battlefield"]. Recheck the same source.'
    )

    @model_validator(mode='after')
    def bound_source(self) -> Self:
        compile_scoped(self.condition, PresenceFacts)
        return self

    def matches(self, zone: str | None) -> bool | None:
        return evaluate_scoped(self.condition, PresenceFacts, {} if zone is None else {'source_zone': zone})


type Restriction = ActionRestriction | DurationRestriction | ActivationLimit | SourcePresence


class _Cited(Closed):
    """A citation carries only prior events and restrictions into ordinary condition lowering."""

    conditions: list[Text] = Field(
        max_length=16, description='Quote Oracle conditions verbatim. Prose cannot establish eligibility.'
    )
    if TYPE_CHECKING:
        requires: list[RequiredEvent | Restriction]

    @property
    def restrictions(self) -> tuple[Restriction, ...]:
        return tuple(r for r in self.requires if not isinstance(r, RequiredEvent))


class Evidence(_Cited):
    """Cite restrictions where they apply, on the ability or on an individual result."""

    requires: list[RequiredEvent | Restriction] = Field(
        description='Prior Events, CEL action restrictions or result durations at this scope.'
    )


class Test(Closed):
    """Restrict a result using evidence about one referenced participant."""

    if CANONICAL:
        __doc__ = """Test the participant that supplies the fact, even if the recipient differs.
        For a source state checked on resolution, reference self with an object guard
        at resolution. Keep shared choices distinct from success prerequisites."""

    participant: Ref = Field(description='Name the participant whose qualification controls this result.')
    guard: ResultGuard = Field(
        description=(
            'Bind each operand to its own source and snapshot. Missing evidence leaves the comparison unknown.'
            + (
                ' For counters on self, use slot object at resolution after preceding instructions. '
                'Example holder.counters["charge"] >= 4. Allowed reads include ' + ', '.join(COUNTER_KEYS)
                if CANONICAL
                else ''
            )
        ),
        examples=[
            author_example(
                Guard,
                {
                    'fragment': '',
                    'condition': 'candidate.resolution.mana_value <= trigger.resolution.mana_value',
                    'slot': 'object',
                    'snapshot': 'objects',
                },
            )
        ],
    )

    @model_validator(mode='after')
    def holder_window(self, info: ValidationInfo) -> Self:
        """Only a result check on the resolving holder has this balance window."""
        if CANONICAL and self.guard.condition:
            names = compile_condition(self.guard.condition, replay=info.context is HISTORICAL_INPUT).names
            if self.guard.reads_holder_counters and (
                not isinstance(self.participant.origin, str)
                or self.participant.origin in ('trigger', 'activation', 'you')
                or self.participant.via is not None
                or self.participant.role not in (None, 'subject')
                or self.guard.snapshot != 'resolution'
                or self.guard.slot != 'object'
            ):
                raise ValueError('Use holder counters only on self with slot object at resolution')
            if (
                info.context is not HISTORICAL_INPUT
                and self.participant.origin == 'self'
                and not self.participant.via
                and names & HOLDER_ALIASES
            ):
                raise ValueError('Use holder.counters with a declared literal kind for the balance on self')
        return self


def legacy_dependency_fields() -> dict:
    """Only v34 requires extra empty arrays on an unconditional synthesized result."""
    return {} if CANONICAL else {'after': [], 'check': []}


class Succeeded(Closed):
    """Require success of one earlier result in this action, mode and payment scope."""

    model_config = ConfigDict(json_schema_extra={'examples': [{'succeeded': 'searched'}]})

    succeeded: ResultName = Field(description='Name the exact result_id. Omit this test for ordinary sequence.')


type ResultRequirement = RequiredEvent | Restriction | Test | Succeeded
type _View = Literal['after', 'check', 'requires']


def _action(name: ResultName) -> Operation[Role]:
    return Operation[Role].model_validate({'from': name, 'role': 'action', 'via': None})


if TYPE_CHECKING or not CANONICAL:
    _ResultEvidence = Evidence
else:

    class _ResultEvidence(_Cited):
        """Keep the authored order and project each operand to its own consumer."""

        requirements: list[ResultRequirement] = Field(
            alias='requires',
            description='Prior Events, restrictions, participant tests and at most one exact result success.',
        )

        @model_validator(mode='before')
        @classmethod
        def wire_name_only(cls, data: object) -> object:
            # JSON mode can silently ignore the internal name beside its alias.
            if isinstance(data, dict) and 'requirements' in data:
                raise ValueError('Use only requires for result prerequisites')
            return data

        @field_validator('requirements')
        @classmethod
        def single_success(cls, items: list[ResultRequirement]) -> list[ResultRequirement]:
            # The limit applies to one variant within a heterogeneous array.
            first = None
            for index, item in enumerate(items):
                if isinstance(item, Succeeded):
                    if first is not None:
                        raise ValueError(
                            f'requires[{index}].succeeded conflicts with requires[{first}].succeeded. '
                            'Only one earlier success can be required.'
                        )
                    first = index
            return items

        @property
        def requires(self) -> list[RequiredEvent | Restriction]:
            return [item for item in self.requirements if not isinstance(item, (Test, Succeeded))]

        @property
        def check(self) -> list[Test]:
            return [item for item in self.requirements if isinstance(item, Test)]

        @property
        def after(self) -> list[Operation[Role]]:
            return [_action(item.succeeded) for item in self.requirements if isinstance(item, Succeeded)]


# A named choice shares an election, not a prerequisite on the first
# result succeeding. Null leaves older or uncertain evidence unclassified.
Optionality = bool | Operation[Literal['action']] | None


class _OutcomeFields(_ResultEvidence):
    """A result may cite a mode or depend on an earlier payment, result or participant."""

    line: Line | None = Field(description='Cite a separate result line or null to use the header.')
    result_id: ResultName | None = Field(description='Name this result only for later references.')
    mode: RuleId | None = Field(description='Owning mode or null if shared.')
    payment: ResultName | None = Field(description='Name the price or offered result that must be accepted.')
    guards: Guards = Field(description='Tests on participants of this result.')
    if TYPE_CHECKING:
        requirements: list[ResultRequirement]
    if TYPE_CHECKING or not CANONICAL:
        after: list[Operation[Role]] = Field(
            max_length=1,
            description='Require one named result of this action to succeed. Use [] for ordinary sequence.',
        )
        check: list[Test] = Field(description='Test a referenced participant for this result only.')

    def with_success(self, name: ResultName) -> Self:
        """Attach a proven operation dependency without replacing an authored success or election."""
        if self.after:
            raise ValueError('Only one earlier success can be required')
        if CANONICAL:
            return self.model_copy(update={'requirements': [*self.requirements, Succeeded(succeeded=name)]})
        return self.model_copy(update={'after': [_action(name)]})

    def without_checks(self, tests: list[Test]) -> Self:
        """Remove just the participant tests folded into local guards."""
        if CANONICAL:
            kept = [item for item in self.requirements if item not in tests]
            return self.model_copy(update={'requirements': kept})
        return self.model_copy(update={'check': [test for test in self.check if test not in tests]})

    def requirement_path(self, field: _View, index: int = 0) -> str:
        """Locate a filtered operand in the authored result, or its collection if absent."""
        if not CANONICAL:
            return f'/{field}/{index}' if 0 <= index < len(getattr(self, field)) else f'/{field}'
        for position, item in enumerate(self.requirements):
            view = 'after' if isinstance(item, Succeeded) else 'check' if isinstance(item, Test) else 'requires'
            if view == field:
                if index == 0:
                    suffix = '/succeeded' if field == 'after' else ''
                    return f'/requires/{position}{suffix}'
                index -= 1
        return '/requires'


class Outcome(_OutcomeFields):
    """An instruction can itself be elective or share an earlier election."""

    optional: Optionality = Field(
        description='True for an offer, false if mandatory, null if unknown. Refer to an earlier shared choice.'
    )


# The schema constrains the property at each use. The graph checks that
# the referenced hit, payment, collection or object exists on this route.
Incoming = ValueRef[Literal['trigger'], Literal['amount', 'mana-spent']]
Power = ValueRef[ObjectRef, Literal['power']]
type SelectionName = ResultName
Population = ValueRef[SelectionName, Literal['count']]
SelectedValue = ValueRef[SelectionName, Literal['mana_value']]


def is_selected_value(value: object) -> TypeGuard[SelectedValue]:
    return isinstance(value, ValueRef) and value.property == 'mana_value' and isinstance(value.origin, str)


def is_power(value: object) -> TypeGuard[Power]:
    return isinstance(value, ValueRef) and value.property == 'power' and isinstance(value.origin, Ref)


def is_effective_x(value: object) -> TypeGuard[EffectiveX]:
    return isinstance(value, ValueRef) and value.origin == 'action' and value.property == 'effective_x'


def is_population(value: object) -> TypeGuard[Population]:
    return isinstance(value, ValueRef) and value.property == 'count' and isinstance(value.origin, str)


class InheritedGrant(Closed):
    if CANONICAL:
        __doc__ = 'Gain abilities from linked objects. Only their activated abilities are executable here.'

    source: Ref
    eligible: Object
    kind: Literal['activated', 'triggered', 'static']


class ObjectResult(Outcome, _Event[Literal[ObjectEvent, Return]]):
    """Reuse the affected object. For a non-draw transfer from a library use
    card-put-into-hand on the same library slot as any reveal. Revealing
    does not move the card or make its movement contingent on a reveal.
    """

    if TYPE_CHECKING or CANONICAL:
        subject: Object | ObjectRef | Commander = Field(
            description='Use commander only for putting your commander into your hand from command.'
        )

        @model_validator(mode='after')
        def commander_move(self) -> Self:
            if isinstance(self.subject, Commander) and self.event != 'card-put-into-hand':
                raise ValueError('Commander selection requires a hand transfer')
            return self
    else:
        subject: Object | ObjectRef = Field(description='Affected object or reference to the same object.')


class StatDelta(Closed):
    """Signed changes, optionally per member. Neither axis sets base characteristics."""

    power: int
    toughness: int
    per: Population | None


class StatChangeResult(Outcome, _Event[Literal['power-toughness-changed']]):
    """Apply a signed change to the existing characteristics of an object."""

    subject: Object | ObjectRef = Field(description='Object receiving the change.')
    delta: StatDelta = Field(description='Printed adjustments, including any count reference.')


class PlayerResult[E: PlayerEvent](Outcome, _Event[E]):
    """Identify the affected player independently of the source controller."""

    subject: Player | PlayerRef = Field(description='Player experiencing this Event.')


class ShuffleInto(PlayerResult[Literal['library-shuffled']]):
    """Shuffle one or more complete sets together per library owner, including empty sets."""

    groups: list[ResultName] = Field(
        min_length=1,
        description='Name each non-target each object selection grouped by owner with destination library. '
        'Reference the affected players in subject. Keep graveyard returns as separate results.',
        examples=[['hands', 'yards']],
    )


class LifeTotalResult(Outcome, _Event[Literal['life-total-set']]):
    """Set a player's life to a fixed positive total. This alone establishes no damage or life loss."""

    subject: Player | PlayerRef = Field(
        description='For the player attacked by an unblocked creature, reference the trigger destination.',
        examples=[{'from': 'trigger', 'role': 'destination', 'via': None}],
    )
    quantity: Line = Field(description='The resulting life total, independent of the previous total.', examples=[1])


_Units = Line | Population
if not TYPE_CHECKING and not CANONICAL:
    # Preserve the archived quantity union on the reader wire.
    _Units = Line


class CountedResult(Outcome, _Event[CountedEvent]):
    """Preserve the operation when its magnitude is unknown."""

    if CANONICAL:
        __doc__ = """A collection count supplies a quantity. Do not repeat the scale as a prerequisite in conditions.
        For each member, bind a named non-targeted each selection. Leave conditions empty for that scale
        on both the ability and the result. Preserve separate prerequisites and required citations."""

    subject: Player | PlayerRef = Field(description='Player drawing, gaining, losing or handling cards.')
    quantity: _Units | Power | Incoming | BoundedCount | SelectedValue | None = Field(
        description=(
            'Read a trigger amount for “that much”. For the mana value of one selected card name its '
            'object slot directly, even when a reveal and a move also use that slot. Null means unknown.'
        ),
        examples=[
            2,
            {'from': 'trigger', 'property': 'amount'},
            {'from': 'trigger', 'property': 'mana-spent'},
            {'from': 'top_card', 'property': 'mana_value'},
            *([{'from': 'members', 'property': 'count'}] if CANONICAL else []),
        ],
    )


class DiscardObject(Object[DiscardOrigin, DiscardDestination]):
    """CR 701.9a. A discard selects a card in hand even when the destination is implicit."""


class DiscardResult(Outcome, _Event[Literal['discard']]):
    """Identify the discarded cards independently of who ordered the discard."""

    if CANONICAL:
        __doc__ = """A random discard still produces discard. Keep the hand, owner and count.
        Cite the random method in conditions and report its limitation in unsupported.
        Never assert that a player can choose that card."""

    subject: DiscardObject | DirectRef = Field(description='Card in hand or reference to that selection.')
    quantity: Line | Power | None = Field(description='Number to discard, or null for an unresolved count.')


class SpellResult(Outcome, _Event[SpellEvent]):
    """A spell cast or on the stack requires more than permission to cast."""

    subject: Spell | DirectRef = Field(description='Spell undergoing this operation.')


class ActivationResult(Outcome, _Event[AbilityEvent]):
    """Keep activation separate from the grant of an ability."""

    subject: AbilityParticipant | DirectRef = Field(description='Ability being activated.')


class CounterResult(Outcome):
    """A stack counter must retain the eligibility of the selected action."""


class PlainCounter(CounterResult):
    """Plain counters require an explicit claim checked against the command at admission."""

    unrestricted: TrueFlag = Field(description='Assert only when the counter has no protected-target condition.')


class CounterSpell(PlainCounter, _Event[Literal['spell-countered']]):
    """Counter a spell without also countering its abilities."""

    subject: Spell | DirectRef = Field(description='Spell to counter.')


class CounterUnlessPaid(CounterResult, _Event[Literal['spell-countered']]):
    """Counter a selected spell unless its controller pays a fixed mana price.

    Reference the optional payment by id. The controller of this exact
    target may pay. Only nonpayment enables this result. The counter
    itself is mandatory on that path. Keep independent results separate.
    """

    payment: None = Field(description='Null. The controller did not pay.')  # pyright: ignore[reportIncompatibleVariableOverride]
    optional: FalseFlag = Field(description='False. The controller chooses the payment, not the result.')  # pyright: ignore[reportIncompatibleVariableOverride]
    subject: DirectRef = Field(description='The single named target spell. Its controller is the payer.')
    unless_controller_pays: ResultName = Field(description='Id of the optional mana price in payments.')


class CounterAbility(PlainCounter, _Event[Literal['ability-countered']]):
    """Counter an ability independently of its source."""

    subject: AbilityParticipant | DirectRef = Field(description='Ability to counter.')


class CounterEither(PlainCounter, _Event[Literal['spell-or-ability-countered']]):
    """Keep alternatives for the same counter instruction together."""

    subject: Spell | AbilityParticipant | DirectRef = Field(description='Selected spell or ability.')


class TappedWhen(Population, CountCondition):
    """For mandatory static self entry, name one non-targeted each participant.
    Use your battlefield objects at resolution or current opponents. The entrant is not yet present.
    """

    condition: Text = Field(
        description='Boolean CEL on count. For "unless you control two or more basic lands" use count < 2 '
        'with fragment t:basic t:land, controller you and token null.'
    )


class EntryResult(Outcome, _Event[Entry]):
    """A returning object can enter by reference to an earlier move."""

    if CANONICAL:
        __doc__ = """Declare an entry, including the tapped state on that entry.
        For unconditional tapped entry use self and tapped true. For a pre-entry population test,
        use self, optional false and a count reference with CEL for when it enters tapped.
        Preserve any printed election.
        This changes its pending entry. Do not produce a tap or a second entry.
        A sibling placement must affect this entrant or require success of this named entry.
        """

    subject: Object | ObjectRef = Field(description='Object entering the battlefield.')
    if TYPE_CHECKING or CANONICAL:
        tapped: bool | TappedWhen | None = Field(
            description='Printed state, null if unspecified, or CEL on a pre-entry count for this permanent.'
        )
    else:
        tapped: bool | None = Field(description='Printed tapped state on entry, or null if unspecified.')


def own_tapped_entry(result: EntryResult) -> bool:
    """An unknown election still identifies the entrant. The result retains its own optionality."""
    return entrant_reference(result.subject, 'self') and (
        result.tapped is True or isinstance(result.tapped, TappedWhen)
    )


def accompanies_entry(result: object, entry: EntryResult) -> bool:
    """Keep the same entrant, or require success of the exact elected entry."""
    if not isinstance(result, PlacementResult) or result.event != 'counter-placed':
        return False
    return entrant_reference(result.subject, 'self') or (
        entry.result_id is not None and any(a.origin == entry.result_id for a in result.after)
    )


def entry_supplier(event: Entry) -> dict:
    """The same self entry is both the incoming occurrence and the qualified result."""
    return {
        'match': {
            'event': event,
            'subject': 'self',
            'actor': 'you',
            'fragment': '',
            'guards': [],
            'snapshot': 'objects',
            'origin': None,
            'ordinal': None,
            'token': None,
        },
        'role': None,
        'same_as': None,
    }


class AttackingEntryResult(EntryResult):
    """Enter attacking the player attacked on the trigger, if still present. This never declares an attacker."""

    attacking: DirectRef = Field(
        description='Reference that opponent as the destination of the incoming creature-attacks Event.',
        examples=[{'from': 'trigger', 'role': 'destination', 'via': None}],
    )


class ReturnToPlay(Outcome, _Event[Literal['recursion-from-graveyard']]):
    """Move a card from a graveyard to the battlefield."""

    subject: Object | ObjectRef = Field(description='Card returning from a graveyard.')
    destination: Literal['battlefield'] = Field(description='Where this card enters play.')
    tapped: bool | None = Field(description='Printed tapped state on entry, or null if unspecified.')


class ControlledReturnToPlay(ReturnToPlay):
    """For a card you return from your graveyard to the battlefield use
    entry_controller you unless the text specifies a different controller.
    Zone ownership and control on entry are independent facts.
    """

    entry_controller: Literal['you']


def entry_origin(result: EntryResult | ReturnToPlay) -> str | None:
    """Use only an origin required by every CEL alternative for this entry."""
    if isinstance(result, ReturnToPlay):
        return 'graveyard'
    zones = {g.as_guard().requirements.get('origin') for g in result.guards}
    zones.discard(None)
    return next(iter(zones)) if len(zones) == 1 else None


class ReturnToZone(Outcome, _Event[Literal['recursion-from-graveyard']]):
    """Move a card from a graveyard to a zone outside the battlefield."""

    subject: Object | ObjectRef = Field(description='Card leaving the graveyard.')
    destination: Literal['hand', 'library', 'exile'] = Field(description='Printed destination of the returned card.')
    tapped: None = Field(description='This move has no battlefield entry state.')


class SearchResult(Outcome, _Event[Literal['search-library']]):
    """Keep the searcher, library owner and any card found distinct."""

    subject: Player | PlayerRef = Field(description='Searching player.')
    found: Object | None = Field(description='Object eligible to be found. Later uses select the found role.')
    library_owner: Player | PlayerRef | None = Field(description='Whose library is searched, if separately specified.')
    maximum: Line | None = Field(description='Printed upper bound on cards found.')


class JointSearchResult(SearchResult):
    """Compare two actual finds. Zero or one find needs no pair comparison."""

    joint_condition: str = Field(
        description='Pair the same subtype in left.resolution.land_types and right.resolution.land_types '
        'with &&. Use || across cave, desert, forest, island, mountain, plains and swamp.'
    )

    @model_validator(mode='after')
    def paired_finds(self) -> Self:
        from pipeline.transforms.strategy.joint_selection import operands

        if not (
            self.maximum == 2
            and self.result_id
            and self.found
            and self.found.zone == 'library'
            and self.found.destination == 'battlefield'
            and self.found.snapshot == 'resolution'
            and operands(self.joint_condition) == ('resolution', 'land_types')
        ):
            raise ValueError('Compare land types on two named library finds at resolution')
        return self


class VoteResult(Outcome, _Event[Literal['vote']]):
    """Keep the voter distinct from the option they can choose."""

    if CANONICAL:
        __doc__ = 'Use null for an unspecified vote. Report restrictions on eligible options as unsupported.'

    subject: Player | PlayerRef = Field(description='Player voting.')
    choice: Object | Player | Ref | Text | None = Field(description='Eligible choice without predicting a vote.')


class RevealResult(Outcome, _Event[Literal['card-revealed']]):
    """Identify the card shown without assuming a zone change."""

    subject: Object | ObjectRef = Field(description='Revealed card.')
    from_top: TrueFlag | None = Field(description='True only for the top of a library.')


class _PlayEvent(_Event[Literal['card-played']]):
    actor: Side | None


class PlayResult(Outcome, _PlayEvent):
    """Keep a land play distinct from putting a land onto the battlefield."""

    subject: Object | ObjectRef = Field(description='Card to play.')
    if TYPE_CHECKING or not CANONICAL:
        attribute: Literal['play-additional-land'] | None
        additional_plays: Line | None
        until: Duration | None
        from_top: TrueFlag | None
    else:
        __doc__ = 'Play a card during resolution. Declare land allowances and zone permissions with regulate.'


class TokenResult(Outcome, _Event[Literal['token-created']]):
    """Identify the new token independently of its creator."""

    if CANONICAL:
        __doc__ = """For a token copy of a targeted creature, select the original in participants.
        Use rule copy and reference that selection as subject. Name the token-created
        result. Link creature-copied to that creation with succeeded, using the selection
        as original and the new token as copy. A delayed departure refers to the token."""

    subject: Object | LinkedToken | ObjectRef = Field(description='New token or the referenced template for a copy.')
    rule: RuleId | None
    definition: ResultName | None = Field(description='Name of a custom token definition, if used.')
    if TYPE_CHECKING or CANONICAL:
        quantity: Line | Population | Incoming | EffectiveX | None = Field(
            description=(
                'Fixed quantity, triggering amount, size of a named exhaustive selection or X '
                'from this resolving spell or activation. For X use the action, never the number of targets.'
            ),
            examples=[{'from': 'group', 'property': 'count'}, {'from': 'action', 'property': 'effective_x'}],
        )
    else:
        quantity: Line | Population | Incoming | None = Field(
            description='Fixed quantity, triggering amount or size of a named exhaustive selection.',
            examples=[{'from': 'group', 'property': 'count'}],
        )
    tapped: bool | None


class TypeGrantResult(Outcome, _Event[Literal['type-granted']]):
    """Associate the printed type change with its recipient."""

    subject: Object | Spell | ObjectRef = Field(description='Object or spell gaining a type.')
    granted_type: Text | None


if TYPE_CHECKING or CANONICAL:

    class DefinedGrant(Closed):
        """Reference the declared ability whose price and effects belong to the recipient."""

        ability: ResultName

    class LinkedGrant(Closed):
        """Inherit only the specified abilities of eligible objects linked to this source."""

        inherit: InheritedGrant


class GrantResult(Outcome, _Event[Literal['ability-granted']]):
    """Name the recipient and the ability it gains. Using that ability is a separate operation."""

    subject: Object | Player | Spell | Ref = Field(description='Participant gaining the ability.')
    if TYPE_CHECKING or not CANONICAL:
        granted_keyword: RuleId | None
        grant_amount: Line | None
        granted_ability: ResultName | None = Field(
            description='Name of the declared ability being granted, if applicable.'
        )
        inherit: InheritedGrant | None
    else:
        grant: KeywordGrant | NumberedGrant | DefinedGrant | LinkedGrant = Field(
            description='Use a keyword with its parameters, a declared ability ID, or an inheritance rule.',
            examples=[{'keyword': 'haste'}, {'keyword': 'fabricate', 'amount': 1}, {'ability': 'produce'}],
        )

        @property
        def granted_keyword(self) -> RuleId | None:
            return self.grant.keyword if isinstance(self.grant, (KeywordGrant, NumberedGrant)) else None

        @property
        def grant_amount(self) -> Line | None:
            return self.grant.amount if isinstance(self.grant, NumberedGrant) else None

        @property
        def granted_ability(self) -> ResultName | None:
            return self.grant.ability if isinstance(self.grant, DefinedGrant) else None

        @property
        def inherit(self) -> InheritedGrant | None:
            return self.grant.inherit if isinstance(self.grant, LinkedGrant) else None

    until: Duration | None


class ManaResult(Outcome, _Event[Literal['mana-produced']]):
    """Preserve the producer and each possible symbol even when the amount varies."""

    subject: Object | Spell | ObjectRef = Field(description='Use self for mana this card produces.')
    symbol: Symbol = Field(
        description=(
            "Use commander-color for a color in the commander's color identity, any-color for unrestricted colors."
        )
        if CANONICAL
        else 'Mana symbol produced.'
    )
    spell_filter: Fragment | None = Field(description='Scryfall filter on permitted spells, if spending is restricted.')
    quantity: _Units | None = Field(description='Units produced, or null if unresolved.')

    @property
    def produced_symbol(self) -> Symbol:
        """Preserve an archived condition on any-color as a restriction on the unit."""
        if CANONICAL and self.symbol == 'any-color' and IDENTITY in self.conditions:
            return 'commander-color'
        return self.symbol


class CounterBalance(ValueRef[Literal['holder'], Literal['counters']]):
    """Read all counters of one kind on the resolving holder at this instruction."""

    kind: CounterKind = Field(description='Use the same printed kind as the removal and its holder check.')


class PlacementResult(Outcome, _Event[Placement]):
    """Keep the recipient and the player placing counters distinct."""

    subject: Object | Player | Ref = Field(description='Object or player whose counters change.')
    counter_kind: Text | None = Field(description='Printed kind of counter.')
    if TYPE_CHECKING or CANONICAL:
        quantity: Line | Incoming | CounterBalance | Power | None = Field(
            description='Use a number for a fixed amount, trigger for a supplied placement, or the holder balance '
            'to remove all of one kind from self. Read the balance after preceding instructions at resolution. '
            'For placement equal to the power of the ability holder, read power from self at resolution.',
            examples=[
                {'from': 'holder', 'property': 'counters', 'kind': 'charge'},
                {'from': {'from': 'self', 'role': None, 'via': None}, 'property': 'power'},
            ],
        )
    else:
        quantity: Line | Incoming | None = Field(description='Number of counters or the supplying trigger amount.')
    placer: Player | PlayerRef | None = Field(description='Player placing counters, or null for the default actor.')

    @model_validator(mode='after')
    def same_balance(self) -> Self:
        if isinstance(self.quantity, CounterBalance) and (
            self.event != 'counter-removed'
            or self.counter_kind != self.quantity.kind
            or not entrant_reference(self.subject, 'self')
        ):
            raise ValueError('A holder balance requires counter-removed on self with the same counter_kind')
        return self


class IncomingEntry(Closed):
    """Select the pending entry once. A later placement is a separate operation."""

    match: EventMatch[Entry] = Field(description='Filter the entering permanent and its controller here.')


class EntryState(EntryResult):
    """Change which permanents enter tapped or untapped. Use trigger for the matched entrant.

    For this permanent entering tapped, use the ordinary self entry instead.
    """

    subject: DirectRef = Field(description='Reference the matched entrant.')  # pyright: ignore[reportIncompatibleVariableOverride]
    tapped: bool = Field(description='True for tapped, false for untapped.')  # pyright: ignore[reportIncompatibleVariableOverride]
    replace: IncomingEntry

    @model_validator(mode='after')
    def same_entry(self) -> Self:
        if (
            self.event != self.replace.match.event
            or self.replace.match.subject == 'self'
            or not entrant_reference(self.subject, 'trigger')
        ):
            raise ValueError('Change the tapped state of the same matched entrant')
        return self


def entrant_reference(subject: object, supplier: str) -> bool:
    return (
        isinstance(subject, Ref)
        and subject.origin == supplier
        and subject.via is None
        and subject.role in (None, 'subject')
    )


class EntryCounters(PlacementResult):
    """Place counters as part of a static entry. Name the entering holder with self,
    or the matching entrant with trigger. An ordinary placement after entry has no replace.
    """

    event: Literal['counter-placed']  # pyright: ignore[reportIncompatibleVariableOverride]
    if CANONICAL:
        quantity: Line | Incoming | None = Field(description='Number placed on entry or the supplying trigger amount.')  # pyright: ignore[reportIncompatibleVariableOverride]
    subject: DirectRef = Field(description='Reference the matched entrant.')  # pyright: ignore[reportIncompatibleVariableOverride]
    replace: IncomingEntry

    @model_validator(mode='after')
    def same_entry(self) -> Self:
        supplier = 'self' if self.replace.match.subject == 'self' else 'trigger'
        if not entrant_reference(self.subject, supplier):
            raise ValueError('Place counters on the same matched entrant')
        return self


class AttachmentResult(Outcome, _Event[Literal['permanent-attached']]):
    """Preserve both ends of the attachment."""

    recipient: Object | Player | Ref = Field(description='Object or player receiving the attachment.')
    source: Object | ObjectRef = Field(description='Object being attached.')


class DetachmentResult(Outcome, _Event[Literal['equipment-unattached']]):
    """Identify the specific attachment that ends."""

    if CANONICAL:
        __doc__ = 'Joint detachment effects are unsupported. Keep unattach costs on the price.'

    recipient: Object | ObjectRef = Field(description='Object losing the Equipment.')
    source: Object | ObjectRef = Field(description='Equipment being detached.')


class CombatDamageResult(Outcome, _Event[Literal['combat-damage-dealt']]):
    """Use only when the damage is combat damage."""

    if CANONICAL:
        __doc__ = 'Combat supplies this occurrence. Use damage-dealt for damage an effect deals during resolution.'

    recipient: Object | Player | Ref = Field(description='Object or player dealt damage.')
    amount: Line | Power | None = Field(description='Damage from this hit, or null if unresolved.')
    source: Object | ObjectRef = Field(description='Participant dealing this damage.')


class Scaled[Value](Closed):
    """Apply a printed integer multiplier to one bound value."""

    factor: int = Field(ge=2)
    per: Value


class DamageResult(Outcome, _Event[Literal['damage-dealt']]):
    """Identify the dealer separately from the ability causing the damage."""

    recipient: Object | Player | Ref = Field(description='Object or player dealt damage.')
    if TYPE_CHECKING or CANONICAL:
        amount: Line | Power | Incoming | EffectiveX | Scaled[EffectiveX] | None = Field(
            description='Damage per recipient. Read power, a trigger amount or mana spent, or action.effective_x. '
            'For X from the cast of this entering permanent, refer to action.effective_x in its entry trigger. '
            'For a printed multiple of X use factor and per. Multiple symbols in the price do not scale damage.',
            examples=[
                {'from': {'from': 'self', 'role': None, 'via': None}, 'property': 'power'},
                {'from': 'action', 'property': 'effective_x'},
                {'factor': 2, 'per': {'from': 'action', 'property': 'effective_x'}},
            ],
        )
    else:
        amount: Line | Power | Incoming | None = Field(
            description='Name the object supplying power or read the amount or mana spent from the trigger.',
            examples=[{'from': {'from': 'self', 'role': None, 'via': None}, 'property': 'power'}],
        )
    source: Object | Spell | ObjectRef = Field(description='Participant dealing this damage.')

    @property
    def x_factor(self) -> int | None:
        """Only the action reference reads X, independently of the number of recipients."""
        if isinstance(self.amount, Scaled):
            return self.amount.factor
        if is_effective_x(self.amount):
            return 1
        return None


class TargetObservation(Outcome, _Event[Literal['became-target']]):
    """Derived from a selection. The author cannot assert a second targeting result."""

    action: Spell | AbilityParticipant | Ref
    target: Participant | Ref


class CreatureCopy(Outcome, _Event[Literal['creature-copied']]):
    """Keep the original creature distinct from its copy."""

    original: Object | ObjectRef = Field(description='The creature being copied.')
    copy_result: Object | ObjectRef = Field(alias='copy', description='New copy with its own identity.')


class SpellCopy(Outcome, _Event[Literal['spell-copied']]):
    """Keep the original spell distinct from its copy."""

    original: Spell | DirectRef = Field(description='The spell being copied.')
    copy_result: Spell | DirectRef = Field(alias='copy', description='New copy with its own identity.')


class Fight(Outcome, _Event[Literal['creature-fought']]):
    """Bind both creatures participating in one fight."""

    if CANONICAL:
        __doc__ = 'Preserve both fighters. Report unsupported joint fight effects rather than inventing separate hits.'

    first: Object | ObjectRef = Field(description='First fighter.')
    second: Object | ObjectRef = Field(description='Other fighter in that same fight.')


class Exploit(Outcome, _Event[Literal['creature-exploited']]):
    """Bind the creature using exploit and the sacrifice it requires."""

    if CANONICAL:
        __doc__ = 'Use the shared exploit keyword. The resulting occurrence cannot be produced as a standalone effect.'

    exploiter: Object | ObjectRef = Field(description='Creature with exploit.')
    sacrificed: Object | ObjectRef = Field(description='Creature sacrificed for that exploit.')


if TYPE_CHECKING or not CANONICAL:
    _Search = SearchResult
    _CounterSpell = CounterSpell
else:
    # Preserve the ordinary search shape for archived declarations.
    _Search = SearchResult | JointSearchResult
    _CounterSpell = CounterSpell | CounterUnlessPaid


type EventResult = (
    ObjectResult
    | StatChangeResult
    | PlayerResult
    | ShuffleInto
    | CountedResult
    | LifeTotalResult
    | DiscardResult
    | SpellResult
    | ActivationResult
    | _CounterSpell
    | CounterAbility
    | CounterEither
    | EntryResult
    | AttackingEntryResult
    | ControlledReturnToPlay
    | ReturnToPlay
    | ReturnToZone
    | _Search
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
    if CANONICAL:
        __doc__ = 'Apply the printed multiplier to damage dealt while this property applies.'

    property: Literal['double-damage', 'triple-damage']


class _Response(Closed):
    kind: Literal['spell', 'ability', 'either']
    clause: Text
    if CANONICAL:
        action: DirectRef = Field(description='Reference the selected spell or ability on the stack.')

    def as_response(self) -> card_rules.StackResponse:
        return card_rules.StackResponse.model_validate(self.model_dump(exclude={'action'}))


class ChangeTargets(_Response):
    if CANONICAL:
        __doc__ = 'Choose new legal targets for the selected action. No particular new target is required.'

    operation: Literal['change']
    single_only: bool
    if TYPE_CHECKING or not CANONICAL:
        controlled: None
        protects_you: FalseFlag


class RedirectTargets(_Response):
    """A specified new target must also be legal for the original action."""

    operation: Literal['redirect']
    single_only: bool
    destination: DirectRef = Field(
        description='For redirect, reference the required new target. Only self with role and via null is supported.',
        examples=[{'from': 'self', 'role': None, 'via': None}],
    )

    def as_response(self) -> card_rules.StackResponse:
        # Lowering checks the destination separately before authorizing a redirect.
        return card_rules.StackResponse(
            operation='change', kind=self.kind, clause=self.clause, single_only=self.single_only
        )


class _Counter(_Response):
    operation: Literal['counter']
    if TYPE_CHECKING or not CANONICAL:
        single_only: FalseFlag


class ProtectPermanent(_Counter):
    if CANONICAL:
        __doc__ = 'The action must target a permanent you control matching controlled, or you if protects_you is true.'

    controlled: Fragment
    protects_you: bool


class ProtectPlayer(_Counter):
    if CANONICAL:
        __doc__ = 'The selected action must target you. This form cannot also protect a permanent.'

    if TYPE_CHECKING or not CANONICAL:
        controlled: None
    protects_you: TrueFlag


class ResponseOnly(_NonEvent):
    if CANONICAL:
        __doc__ = 'Bind the original stack action before applying a target change or a restricted counter.'

    if TYPE_CHECKING or not CANONICAL:
        response: ChangeTargets | ProtectPermanent | ProtectPlayer
        action: DirectRef
        replacement: DirectRef | None
    else:
        response: ChangeTargets | RedirectTargets | ProtectPermanent | ProtectPlayer = Field(
            description='Cite the complete command. Use unrestricted only on a plain counter Event.',
            examples=[
                {
                    'kind': 'either',
                    'clause': 'You may choose new targets for target spell or ability.',
                    'action': {'from': 'selected', 'role': None, 'via': None},
                    'operation': 'change',
                    'single_only': False,
                },
                {
                    'kind': 'either',
                    'clause': 'Change a target of target spell or ability to this creature.',
                    'action': {'from': 'selected', 'role': None, 'via': None},
                    'operation': 'redirect',
                    'single_only': False,
                    'destination': {'from': 'self', 'role': None, 'via': None},
                },
                {
                    'kind': 'spell',
                    'clause': 'Counter target spell that targets a permanent you control.',
                    'action': {'from': 'selected', 'role': None, 'via': None},
                    'operation': 'counter',
                    'controlled': '',
                    'protects_you': False,
                },
                {
                    'kind': 'ability',
                    'clause': 'Counter target ability that targets you.',
                    'action': {'from': 'selected', 'role': None, 'via': None},
                    'operation': 'counter',
                    'protects_you': True,
                },
            ],
        )

        @property
        def action(self) -> DirectRef:
            return self.response.action

        @property
        def replacement(self) -> DirectRef | None:
            return self.response.destination if isinstance(self.response, RedirectTargets) else None


class KeywordEffect(Outcome):
    if CANONICAL:
        __doc__ = 'Use a keyword as a result of this action. Keep its Participant and any printed count.'

    rule: Literal['investigate', 'earthbend']
    participant: Participant | Ref
    quantity: Line | None


class MissingResult(_NonEvent):
    """Preserve the other results when a single instruction cannot be represented."""

    unavailable: Text = Field(description='Identify the unsupported part of this effect.')


class LocalReplacement(Closed):
    """Name an authored result or its shared-rule consequence, not a generated ID."""

    kind: Literal['local']
    pending: Operation[Literal['action']]
    if TYPE_CHECKING or not CANONICAL:
        consequence: Literal['result', 'counter-graveyard']
    if TYPE_CHECKING or CANONICAL:
        displaced: Literal['result', 'counter-graveyard'] = Field(
            description='Displace the entire result or only the move to the graveyard after a successful counter.'
        )
        outcome: ResultName = Field(description='Name the distinct result performed instead on the same action.')
    else:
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
    if TYPE_CHECKING or CANONICAL:
        changes: copy_values.EntryChanges | None = Field(
            description='For changes, use null for exact copies. Quoted grants need the linked copy-values route. '
            'Example for adding Enchantment while preserving existing types',
            examples=[
                {
                    'types': {'operation': 'add', 'card_types': ['Enchantment'], 'subtypes': []},
                    'add_supertypes': [],
                    'nonlegendary': False,
                    'base': None,
                    'colors': None,
                    'name': None,
                }
            ],
        )
        creature_changes: copy_values.EntryChanges | None = Field(
            description='Extra changes only if the resulting copy is a creature. Otherwise null.'
        )
        entry: list[copy_values.Entry] = Field(
            description='For entry, list counters placed on this entry alone. Use [] when absent. '
            'Example for one counter if the resulting copy is a creature',
            examples=[[{'event': 'counter-placed', 'counter': '+1/+1', 'fragment': 't:creature', 'amount': 1}]],
        )
    if TYPE_CHECKING or not CANONICAL:
        added_ability: Text | None
    else:

        @property
        def added_ability(self) -> None:
            return None

    clause: Text

    @model_validator(mode='after')
    def on_entrant(self) -> Self:
        if CANONICAL and (self.match.subject != 'self' or self.original.zone != 'battlefield'):
            raise ValueError('Bind the entering holder and a battlefield original')
        return self


class AdjustQuantity(Closed):
    """Apply one printed change to the whole pending batch, with a floor of zero."""

    kind: Literal['adjust'] = Field(description='Add to or subtract from the same quantity.')
    delta: NegativeInt | PositiveInt = Field(
        description='Signed nonzero change per batch. Minus one is -1.', examples=[-1]
    )


class MultiplyQuantity(Closed):
    """Multiply the pending quantity without changing its cause or participant."""

    kind: Literal['multiply'] = Field(description='Scale the batch once.')
    factor: int = Field(ge=2, description='Printed whole-number multiplier.', examples=[2])


if TYPE_CHECKING or CANONICAL:
    from pipeline.transforms.strategy import collection_evidence

    class ConditionalMultiply(MultiplyQuantity):
        """Scale pending damage only when the supplied collection satisfies the printed bound."""

        condition: Text = Field(description=collection_evidence.GUIDANCE, examples=[collection_evidence.EXAMPLE])

        @field_validator('condition')
        @classmethod
        def checked(cls, source: str) -> str:
            return collection_evidence.check_condition(source)

    _Multiplier = MultiplyQuantity | ConditionalMultiply
else:
    _Multiplier = MultiplyQuantity


class Prohibit(Closed):
    """The matching operation cannot begin, even as payment."""

    kind: Literal['prohibit'] = Field(description='Forbid this Event. For unpreventable damage match damage-prevented.')


class AsWither(Closed):
    """Keep the damage occurrence, changing how its consequences are determined."""

    kind: Literal['as-wither'] = Field(description='Apply the printed as-though-wither rule to surviving damage.')


class MatchedRecipient(Closed):
    """Re-use the damaged recipient. No new choice or targeting occurs."""

    origin: Literal['trigger'] = Field(alias='from')
    role: Literal['recipient']
    via: None


class ReplacementPlacement(Outcome, _Event[Literal['counter-placed']]):
    """The original recipient gets one counter per point replaced or actually prevented.

    Inherit all conditions from the pending rule. Leave conditions, requires,
    after, check and guards empty. The placement itself is mandatory.
    """

    if CANONICAL:
        __doc__ = (
            'The original recipient gets one counter per point replaced or actually prevented. '
            'Inherit all conditions from the pending rule. Leave conditions, requires and guards empty. '
            'The placement itself is mandatory.'
        )

    conditions: list[Text] = Field(max_length=0, description='The pending rule already supplies the scope.')
    subject: MatchedRecipient = Field(description='The original damage recipient, even across a change of Event.')
    counter_kind: Text = Field(description='Printed kind of counter.')
    quantity: ValueRef[Literal['trigger'], Literal['amount']] = Field(description='Amount on this damage occurrence.')
    placer: Player = Field(description='The player instructed to put the counters. Use you with no guards.')


class ReplacementRemoval(Outcome, _Event[Literal['counter-removed']]):
    """Remove one counter from the damage recipient when this prevention rule applies.

    Require its kind and event.counter_count > 0 together on the object guard.
    Cite the removal with the prevention. Leave optional false and inherit the rule's scope.
    """

    subject: MatchedRecipient = Field(description='The permanent that would be dealt damage.')
    counter_kind: Text = Field(description='Kind of counter both required and removed.')
    quantity: Line = Field(le=1, description='One per application, even when zero damage is prevented.')


class Prevent(Closed):
    """Only the damage actually prevented can supply a linked result."""

    kind: Literal['prevent'] = Field(description='Prevent pending damage on the identified recipient.')
    amount: Line | None = Field(description='Maximum prevented on this hit, or null for all.')
    if TYPE_CHECKING or CANONICAL:
        __doc__ = 'Distinguish a mandatory removal per application from a placement per point actually prevented.'
        result: ReplacementPlacement | ReplacementRemoval | None = Field(
            description='Additional instruction on the same recipient, or null for prevention alone.'
        )
    else:
        result: ReplacementPlacement | None = Field(
            description='Optional placement on the same recipient per damage prevented this way.'
        )


class PreventNext(Closed):
    """Prevent the next matching hit from a chosen source this turn.

    A resolving spell chooses one source without targeting it. Declare one
    unrestricted object slot, exact count 1, targeting false. Keep conditions
    empty. A linked trigger can observe the prevention amount and dealer.
    """

    kind: Literal['prevent-next'] = Field(description='Use this shield only for the next matching hit.')
    chosen: DirectRole[None] = Field(
        description='Reference the single non-targeted source chosen as this spell resolves.',
        examples=[{'from': 'chosen', 'role': None, 'via': None}],
    )
    duration: Literal['this-turn'] = Field(description='Only a matching hit in the turn of the choice can qualify.')

    @property
    def amount(self) -> None:
        return None

    @property
    def result(self) -> None:
        return None


class Substitute(Closed):
    """Displace the matched operation even if the replacement cannot succeed."""

    kind: Literal['substitute'] = Field(description='Perform the cited result instead of the matched Event.')
    result: ReplacementPlacement | ObjectResult = Field(
        description='Use the matched recipient for damage or the same subject for a displaced entry or graveyard move.'
    )


class PendingReplacement(Closed):
    """Match the pending Event, before checking its listeners.

    Use a static effect with modifies null for a continuous rule. A temporary
    prevention shield can instead be the effect of the spell or entry trigger
    that establishes it. Cite its duration. Use actor for the affected side,
    including the recipient's controller. Put restrictions on the damage
    dealer in a source guard. For noncombat include `!event.combat` on the
    occurrence. Use subject other to exclude the holder.
    For prevent-next, name one unrestricted, non-targeted source slot
    with exact count one. When exile replaces a move, use substitute.
    Keep the original subject and leave the exile result unconditional.
    """

    if CANONICAL:
        __doc__ = """Match a pending Event in effects[].replace before its listeners.

        For a continuous rule use a static Ability. A temporary shield belongs
        to the spell or trigger establishing it. For prevent this turn, cite
        "this turn" once in conditions. For prevent-next, use duration this-turn
        and leave ability and result conditions empty. The actor
        identifies the affected side, including the recipient's controller.
        Use a source guard for the dealer and `!event.combat` for noncombat.
        Choose subject other to exclude the holder. For prevent-next name one
        unrestricted, non-targeted source with exact count one.
        For an exile substitution match a pending battlefield entry or
        card-enters-graveyard. A permanent-dies observation cannot supply the
        move. Use unconditional card-exiled on the same trigger subject.
        If a modifier cannot share its action with ordinary results, mark
        that modifier unavailable and retain the independent results.
        """

    kind: Literal['pending'] = Field(description='Modify one eligible occurrence supplied by another operation.')
    match: Endpoint = Field(description='Pending Event and affected participant, including any counter kind guard.')
    clause: Text = Field(description='Exact printed text covering the restriction and disposition.')
    disposition: AdjustQuantity | _Multiplier | Prohibit | Prevent | PreventNext | Substitute | AsWither = Field(
        description='Apply the printed change once. A legal quantity change to zero still allows payment.',
        examples=[
            {'kind': 'adjust', 'delta': -1},
            {'kind': 'multiply', 'factor': 2},
            {'kind': 'prohibit'},
            {'kind': 'prevent', 'amount': None, 'result': None},
            {'kind': 'prevent-next', 'chosen': {'from': 'chosen', 'role': None, 'via': None}, 'duration': 'this-turn'},
            {
                'kind': 'substitute',
                'result': {
                    'event': 'card-exiled',
                    'conditions': [],
                    'requires': [],
                    'line': None,
                    'result_id': None,
                    'mode': None,
                    'payment': None,
                    'guards': [],
                    **legacy_dependency_fields(),
                    'optional': False,
                    'subject': {'from': 'trigger', 'role': 'subject', 'via': None},
                },
            },
            {'kind': 'as-wither'},
        ],
    )

    @model_validator(mode='after')
    def legal_change(self) -> Self:
        event, change = self.match.event, self.disposition
        damage = event in ('damage-dealt', 'combat-damage-dealt')
        counted = ('counter-placed', 'token-created', 'lifegain', 'life-loss-drain', 'draw-a-card', 'mill')
        if CANONICAL and isinstance(change, ConditionalMultiply) and (not damage or self.match.snapshot != 'objects'):
            raise ValueError('A graveyard condition requires pending damage with the objects snapshot')
        if isinstance(change, (AdjustQuantity, MultiplyQuantity)) and not damage and event not in counted:
            raise ValueError('A quantity change requires a counted Event')
        if isinstance(change, AsWither) and not damage:
            raise ValueError('Wither needs a damage occurrence')
        if isinstance(change, (Prevent, PreventNext)) and not damage:
            raise ValueError('Only damage can be prevented')
        if isinstance(change, (Prevent, Substitute)) and (result := change.result):
            if (
                result.line
                or result.result_id
                or result.mode
                or result.guards
                or result.after
                or result.check
                or result.payment
                or result.conditions
                or result.requires
                or result.optional is not False
            ):
                raise ValueError('The replacement supplies the entire scope of its linked result')
            ref = result.subject
            if not isinstance(ref, (Ref, MatchedRecipient)) or ref.origin != 'trigger' or ref.via:
                raise ValueError('A substitution must use the original participant')
            if isinstance(result, ReplacementRemoval):
                if self.match.subject == 'player':
                    raise ValueError('A prevention removal needs a permanent recipient')
            elif isinstance(result, ReplacementPlacement):
                if not (
                    damage
                    and self.match.subject != 'player'
                    and result.quantity.property == 'amount'
                    and result.placer.player == 'you'
                    and not result.placer.guards
                ):
                    raise ValueError('Place counters on the recipient for the matched or prevented damage amount')
            elif (
                (event not in card_rules.BATTLEFIELD_ENTRY_EVENTS and event != 'card-enters-graveyard')
                or result.event != 'card-exiled'
                or ref.role not in ('subject', None)
            ):
                raise ValueError('Exile must displace entry or a graveyard move of the same object')
        return self


if TYPE_CHECKING or not CANONICAL:
    type Replacement = LocalReplacement | PendingReplacement | TokenMultiplier | ManaRetention | EntryCopy
else:
    type Replacement = LocalReplacement | PendingReplacement | ManaRetention | EntryCopy


class ReplacementResult(_NonEvent):
    """Use ordinary citations, native guards and dependencies for a replace edge."""

    replace: Replacement


class RuleResult(_NonEvent):
    """A rule belongs to the granting Ability. Evaluating it never creates an Event."""

    @property
    def rule(self) -> provision_schema.Rule:
        raise NotImplementedError


class RegulateResult[Terms: provision_schema.Regulation](RuleResult):
    """Specify the terms of a proposed action, independently of taking that action."""

    regulate: Terms = Field(
        description='Select one operation and disposition. Bind the grant to its own printed clause.'
    )

    @property
    def rule(self) -> provision_schema.Rule:
        if isinstance(self.regulate, provision_schema.Terms):
            return self.regulate.disposition
        return self.regulate


class ParticipantChangeResult(RuleResult):
    """Set characteristics of a chosen object or a named result for one duration."""

    change: provision_schema.provision_characteristics.ParticipantChange = Field(
        description='Specify the subject once. For a returned object, require success of its return. '
        'A base power and toughness setter is distinct from an additive change.'
    )

    @property
    def rule(self) -> provision_schema.Rule:
        return self.change


class OperationResult(RuleResult):
    """Apply one shared rule to its own inputs, preserving the granting Ability."""

    operation: provision_schema.Operation = Field(
        description='Exchange a pair or move one counter as a unit. Do not repeat either part as an Event. '
        'For meld, keep the required exiles as separate Events. Also use for an emblem with its own quoted '
        'ability or to skip the next turn of the activator.'
    )

    @property
    def rule(self) -> provision_schema.Rule:
        return self.operation


class DisplayResult(RuleResult):
    """Continuously show a library position without generating a reveal Event."""

    display: provision_schema.provision_land.DisplayRule

    @property
    def rule(self) -> provision_schema.Rule:
        return self.display


class LinkedEnchantResult(RuleResult):
    """Restrict the enchant grant to the creature this source successfully returned."""

    link_enchant: provision_schema.provision_auras.AuraLinkedEnchant

    @property
    def rule(self) -> provision_schema.Rule:
        return self.link_enchant


class EnchantLossResult(RuleResult):
    """Remove the specified enchant restriction independently of a successful return."""

    lose_enchant: provision_schema.provision_auras.AuraEnchantLoss

    @property
    def rule(self) -> provision_schema.Rule:
        return self.lose_enchant


class AuraSubtypeResult(RuleResult):
    """Set the source's enchantment subtypes to Aura, preserving its other subtypes."""

    set_enchantment_subtypes: provision_schema.provision_auras.AuraSubtypeSetting

    @property
    def rule(self) -> provision_schema.Rule:
        return self.set_enchantment_subtypes


class OffTimingCleanupResult(RuleResult):
    """Link the next cleanup sacrifice to the actual cast and the permanent that spell became."""

    off_timing_cleanup: provision_schema.provision_auras.AuraOffTimingCleanup

    @property
    def rule(self) -> provision_schema.Rule:
        return self.off_timing_cleanup


class SharedNameResult(RuleResult):
    """Restrict the named object result on the copied holder's active grant to other current namesakes."""

    shared_name: provision_schema.provision_copies.SharedName

    @property
    def rule(self) -> provision_schema.Rule:
        return self.shared_name


class CopyTargetsResult(RuleResult):
    """Choose targets for a successful spell copy using the original declaration's slots and division."""

    copy_targets: provision_schema.provision_copies.CopyTargets

    @property
    def rule(self) -> provision_schema.Rule:
        return self.copy_targets


class ReturnOriginalResult(RuleResult):
    """Move the selected original from the stack to its owner's hand independently of any target change."""

    return_original: provision_schema.provision_copies.ReturnOriginal

    @property
    def rule(self) -> provision_schema.Rule:
        return self.return_original


class SignedMagnitude(Closed):
    """Scale both signed changes by effective X on this action until end of turn."""

    power: Literal[-1, 1]
    toughness: Literal[-1, 1]
    per: EffectiveX
    until: Literal['end-of-turn']
    clause: Text = Field(description='Cite the printed change and its duration.')

    @field_validator('power', 'toughness', mode='before')
    @classmethod
    def unit_sign(cls, value: object) -> object:
        if type(value) is not int:
            raise ValueError('A sign must be an integer')
        return value


class SignedStatResult(ObjectResult):
    """Apply one signed magnitude to the named participant of this result."""

    event: Literal['power-toughness-changed']  # pyright: ignore[reportIncompatibleVariableOverride]
    subject: ObjectRef  # pyright: ignore[reportIncompatibleVariableOverride]
    delta: SignedMagnitude


class InvestigateResult(KeywordEffect):
    """Use the resolving action's X for Investigate and the Clues it creates."""

    rule: Literal['investigate']  # pyright: ignore[reportIncompatibleVariableOverride]
    quantity: EffectiveX  # pyright: ignore[reportIncompatibleVariableOverride]
    clause: Text = Field(description='Cite the printed Investigate count.')


class ModifyXResult(RuleResult):
    """Multiply effective X on the triggering spell after locking its price."""

    target: ValueRef[Literal['trigger'], Literal['effective_x']]
    modify: provision_schema.provision_x.Rule

    @property
    def rule(self) -> provision_schema.Rule:
        return self.modify


class DerivedValue(RuleResult):
    """Internal graph evidence derived from a cost or result. Only the owner is authored."""

    value: provision_schema.provision_values.Rule

    @property
    def rule(self) -> provision_schema.provision_values.Rule:
        return self.value


class LinkedCopyEntry(provision_schema.provision_copies.EntryCopyValues):
    """Apply the existing copy and its quoted exception to the same pending entry."""

    match: EventMatch[Entry] = Field(description='Holder entering as the copy. Keep the original on creature-copied.')

    @model_validator(mode='after')
    def same_entrant(self) -> Self:
        if self.match.subject != 'self':
            raise ValueError('A copy on entry must change the entering holder')
        return self


class EntryCopyResult(RuleResult):
    """Only the accepted entry uses the original and the granted exception."""

    replace: LinkedCopyEntry

    @property
    def rule(self) -> provision_schema.Rule:
        return self.replace


class SetupResult(RuleResult):
    """An optional setup operation with one identified mandatory result."""

    setup: provision_schema.provision_windows.PregameOption

    @property
    def rule(self) -> provision_schema.Rule:
        return self.setup


class EntryQualification(RuleResult):
    """Place counters as part of an entry. A later placement has no such relationship."""

    enters_with: provision_schema.provision_windows.EntryWithCounters

    @property
    def rule(self) -> provision_schema.Rule:
        return self.enters_with


class PaymentReplacementResult(RuleResult):
    """Replace only the paid spell's resolution move. A separate offer can refer to this exile group."""

    replace: provision_schema.provision_foundry.PaidSpellResolutionExile = Field(
        description='Bind this move to the actual mana result that paid for the spell on this route.'
    )

    @property
    def rule(self) -> provision_schema.Rule:
        return self.replace


class ProvisionResult(RuleResult):
    """Change an eligible action or participant without declaring a new occurrence."""

    provision: provision_schema.Rule

    @property
    def rule(self) -> provision_schema.Rule:
        return self.provision


if TYPE_CHECKING or CANONICAL:
    type EffectOf[Terms: provision_schema.Regulation] = (
        EventResult
        | ResponseOnly
        | KeywordEffect
        | MissingResult
        | ReplacementResult
        | RegulateResult[Terms]
        | DisplayResult
        | ParticipantChangeResult
        | OperationResult
        | LinkedEnchantResult
        | EnchantLossResult
        | AuraSubtypeResult
        | OffTimingCleanupResult
        | SharedNameResult
        | CopyTargetsResult
        | ReturnOriginalResult
        | SignedStatResult
        | InvestigateResult
        | ModifyXResult
        | EntryCopyResult
        | SetupResult
        | EntryQualification
        | PaymentReplacementResult
    )
    type Effect = EffectOf[provision_schema.Regulation]
else:
    type Effect = (
        EventResult
        | StaticProperty
        | ResponseOnly
        | KeywordEffect
        | MissingResult
        | ReplacementResult
        | ProvisionResult
    )


def _is_trigger_read(value: object) -> TypeGuard[Incoming]:
    return isinstance(value, ValueRef) and value.origin == 'trigger' and value.property in ('amount', 'mana-spent')


def incoming_value(result: Effect | None, *, event: str | None = None) -> Incoming | None:
    """Read the same symbolic dependency during admission and graph traversal."""
    if isinstance(result, DamageResult):
        value = result.amount
    elif isinstance(result, (PlacementResult, CountedResult, TokenResult)):
        value = result.quantity
    else:
        return None
    # Expanded consequences must not inherit a different Event's amount.
    if event is not None and event != result.event:
        return None
    return value if _is_trigger_read(value) else None
