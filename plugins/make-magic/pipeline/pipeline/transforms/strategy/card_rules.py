"""Validate one card's source-bound Event branches before admitting them to the store."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Set
from dataclasses import replace
from typing import TYPE_CHECKING, Literal, NamedTuple, Self

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationInfo, field_validator, model_validator

from pipeline.transforms.strategy.ability_participants import DiscardDestination, DiscardOrigin, Zone
from pipeline.transforms.strategy.bindings import Guard, conjunction
from pipeline.transforms.strategy.casting_costs import CastingCost, casting_scope
from pipeline.transforms.strategy.fragments import compile_fragment
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.guard_migration import StoredGuard
from pipeline.transforms.strategy.mana_rules import ManaProduction, SourceKind
from pipeline.transforms.strategy.result_table import mode_line
from pipeline.transforms.strategy.token_rules import Cost, Mana, RuleId, SelectedDiscardCost, TokenSpec, definitions

if TYPE_CHECKING:
    from pipeline.transforms.strategy.event_evidence import Ability, Observation

_DISCARD_ROUTE = TypeAdapter(tuple[DiscardOrigin, DiscardDestination])

TYPED_ENTRY_EVENTS = ('creature-enters-battlefield', 'artifact-enters', 'land-enters-battlefield')
BATTLEFIELD_ENTRY_EVENTS = ('permanent-enters-battlefield', *TYPED_ENTRY_EVENTS)
FACE_DOWN_ENTRIES = ('card-cloaked', 'card-manifested')

# Zone after the ordinary operation, for a subsequent use of the same card.
# A replacement is a separate route. Destruction alone proves no destination.
RESULT_ZONE: dict[str, Zone] = {
    **dict.fromkeys((*BATTLEFIELD_ENTRY_EVENTS, 'token-created', *FACE_DOWN_ENTRIES), 'battlefield'),
    **dict.fromkeys(
        ('discard', 'permanent-dies', 'card-enters-graveyard', 'permanent-sacrificed', 'card-milled'), 'graveyard'
    ),
    'permanent-returned': 'hand',
    'card-put-into-hand': 'hand',
    'card-exiled': 'exile',
}


def graveyard_exile(event: str | None, origin: str | None, destination: str | None) -> bool:
    """The same movement can be observed by departure and by arrival."""
    return event == 'recursion-from-graveyard' and origin == 'graveyard' and destination == 'exile'


# The actor of these Events is the observed permanent's controller. Targeting,
# placing counters and receiving damage can involve a separate actor.
_HOLDER_EVENTS = frozenset(
    {
        *BATTLEFIELD_ENTRY_EVENTS,
        'creature-attacks',
        'creature-becomes-blocked',
        'creature-unblocked',
        'became-tapped',
        'untap',
        'permanent-destroyed',
        'permanent-dies',
        'permanent-leaves-battlefield',
        'permanent-sacrificed',
        'permanent-returned',
    }
)


class _Record(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True, strict=True)


COMMANDER_OWNER = 'event.commander && event.object_owner == event.actor'


class Endpoint(_Record):
    """A query always concerns the participant. The source card owns the ability."""

    event: str = Field(min_length=1)
    subject: Literal['self', 'other', 'any', 'player', 'deck', 'created']
    fragment: str
    snapshot: Literal['objects', 'resolution'] = 'objects'
    guards: list[StoredGuard] = Field(default_factory=list, max_length=8)
    actor: Literal['you', 'opponent', 'either']
    if TYPE_CHECKING or CANONICAL:
        origin: Zone | Literal['command'] | None = None
    else:
        origin: Zone | None = None
    destination: Zone | None = None
    granted_keyword: RuleId | None = None
    amount: int | None = Field(default=None, gt=0)
    grant_amount: int | None = Field(default=None, ge=1)
    ordinal: int | None = Field(default=None, ge=1)
    token: bool | None = None
    granted_type: str | None = Field(default=None, pattern=r'^[A-Za-z][A-Za-z-]{0,60}$')
    token_type: str | None = Field(default=None, min_length=1)
    token_power: int | None = None
    token_toughness: int | None = None
    token_colors: list[Literal['W', 'U', 'B', 'R', 'G']] | None = None

    @property
    def tapped_for_mana(self) -> bool:
        """CR 106.12. Producing mana alone does not identify a tapped permanent."""
        return (
            self.event == 'mana-produced'
            and self.origin in (None, 'battlefield')
            and any(g.slot == 'object' and g.requirements.get('tapped_for_mana') is True for g in self.guards)
        )

    @property
    def is_battlefield_entry(self) -> bool:
        """Recognize an entry Event or a return to the battlefield."""
        return self.event in (*BATTLEFIELD_ENTRY_EVENTS, *FACE_DOWN_ENTRIES) or self.destination == 'battlefield'

    def accepts_grant(self, producer: Self) -> bool:
        """Keyword and number must describe the same grant on this occurrence."""
        return not self.granted_keyword or (
            self.granted_keyword == producer.granted_keyword
            and (self.grant_amount is None or self.grant_amount == producer.grant_amount)
        )

    def for_trigger_holder(self, *, dealer: bool = False) -> Self:
        """Bind an ordinary self trigger relative to the permanent that has it.

        CR 603.3a and 603.10a use the controller at the trigger, looking
        back for departures. A move from another zone lacks that evidence.
        """
        departure = self.origin == 'battlefield' and self.event in ('card-exiled', 'card-enters-graveyard')
        if self.subject != 'self' or not (dealer or self.event in _HOLDER_EVENTS or departure):
            return self
        if self.actor == 'opponent':
            raise ValueError('The observed permanent and its own trigger need the same controller')
        return self.model_copy(update={'actor': 'you'})

    @field_validator('fragment')
    @classmethod
    def supported(cls, text: str) -> str:
        compile_fragment(text)
        return text

    @model_validator(mode='after')
    def check_subject(self) -> Self:
        from pipeline.transforms.strategy.corpus_rules import event_kinds

        required = event_kinds().get(self.event)
        if (required == 'object' and self.subject == 'player') or (required == 'player' and self.subject != 'player'):
            raise ValueError('Event and participant kind disagree')
        players = {'draw-a-card', 'lifegain', 'life-loss-drain', 'proliferate', 'extra-turn', 'scry', 'extra-combat'}
        objects = {
            *BATTLEFIELD_ENTRY_EVENTS,
            'creature-attacks',
            'spell-cast',
            'spell-copied',
            'token-created',
            'became-tapped',
        }
        if (self.event in players and self.subject != 'player') or (self.event in objects and self.subject == 'player'):
            raise ValueError('Event and participant kind disagree')
        if self.subject == 'player' and (self.fragment or self.token is not None):
            raise ValueError('A player has no card characteristics')
        if (self.event == 'type-granted') != bool(self.granted_type):
            raise ValueError('Only a type grant declares an additional subtype')
        if self.granted_type and self.subject not in ('deck', 'self'):
            raise ValueError('A type grant needs a holder or eligible deck objects')
        if self.origin == 'command':
            if not (
                self.event == 'card-put-into-hand'
                and self.destination == 'hand'
                and self.subject == 'deck'
                and self.actor == 'you'
                and self.token is False
                and Guard(condition=COMMANDER_OWNER) in self.guards
            ):
                raise ValueError('Only a commander can move from command into your hand')
        elif self.event == 'discard':
            # Earlier-result references acquire zones after schema validation.
            _DISCARD_ROUTE.validate_python((self.origin, self.destination), strict=True)
        elif self.event == 'permanent-returned':
            if self.origin not in (None, 'battlefield') or self.destination not in (None, 'hand'):
                raise ValueError('Returning a permanent moves it from the battlefield to hand')
            if self.destination and self.origin != 'battlefield':
                raise ValueError('An explicit return to hand needs a battlefield origin')
        elif self.event == 'card-put-into-hand':
            if self.origin not in (None, 'library') or self.destination not in (None, 'hand') or self.token:
                raise ValueError('A non-draw library transfer puts the same card into hand')
        elif self.event == 'card-moved-from-exile':
            if self.origin != 'exile' or self.destination not in ('hand', 'library'):
                raise ValueError('An exiled card must move from exile to hand or library')
            if self.subject == 'created' or self.token:
                raise ValueError('A token cannot move out of exile')
        elif self.destination and self.event == 'search-library':
            if self.origin != 'library' or self.destination != 'hand' or self.subject != 'deck':
                raise ValueError('A library search must select a card to put into hand')
        elif self.destination and (
            self.event != 'recursion-from-graveyard'
            or self.destination not in ('hand', 'battlefield', 'library', 'exile')
            or self.origin != 'graveyard'
            or self.subject not in ('self', 'deck')
        ):
            raise ValueError('A return destination needs a selected object from the graveyard')
        if self.amount is not None and self.event not in ('damage-dealt', 'damage-prevented'):
            raise ValueError('Damage amount belongs to a damage Event')
        if self.granted_keyword and self.event != 'ability-granted':
            raise ValueError('A granted keyword needs an ability grant')
        if self.grant_amount is not None and not self.granted_keyword:
            raise ValueError('A printed keyword parameter requires the granted keyword')
        if self.granted_keyword == 'fabricate' and self.grant_amount is None:
            raise ValueError('A Fabricate grant needs its printed amount')
        if self.subject == 'created':
            if self.token_type is None and self.event in ('token-created', 'creature-copied'):
                from pipeline.transforms.strategy.entrant_copy import TemplateCopy

                if isinstance(self, TemplateCopy):
                    return self
            if not self.token_type or self.token is False or '//' in self.token_type:
                raise ValueError('A created token needs its own effective type line')
        elif any(v is not None for v in (self.token_type, self.token_power, self.token_toughness, self.token_colors)):
            raise ValueError('Only a created token supplies token characteristics')
        return self


class RequiredEvent(_Record):
    """A contributor to an earlier Event requirement. It never fires the ability."""

    endpoint: Endpoint
    window: Literal['this-turn', 'on-holder']
    clause: str = Field(min_length=1)

    @model_validator(mode='after')
    def check_input(self) -> Self:
        from pipeline.transforms.strategy.assets import load_assets
        from pipeline.transforms.strategy.card_extraction import EXTRA_EVENTS

        port = self.endpoint
        if self.window == 'on-holder':
            if (
                port.event != 'counter-placed'
                or port.subject != 'self'
                or port.actor != 'either'
                or len(port.guards) != 1
                or not port.guards[0].only_facts
                or not isinstance(port.guards[0].requirements.get('counter_kind'), str)
                or len(port.guards[0].requirements) != 1
            ):
                raise ValueError('An on-holder requirement needs a counter kind and the same recipient')
            return self
        if port.event not in EXTRA_EVENTS and port.event not in load_assets().events:
            raise ValueError(f'Unknown Event {port.event!r}')
        if port.subject in ('deck', 'created') or port.model_dump(
            exclude={'event', 'subject', 'actor', 'fragment', 'origin', 'token'}, exclude_defaults=True
        ):
            raise ValueError('A prior Event needs a single input participant without counts or additional roles')
        if port.event in ('permanent-dies', 'permanent-sacrificed', 'permanent-leaves-battlefield') and (
            port.subject == 'player' or port.origin not in (None, 'battlefield')
        ):
            raise ValueError('A departing permanent must come from the battlefield')
        if port.origin and (port.subject == 'player' or port.event == 'token-created'):
            raise ValueError('A player or newly created token has no origin zone')
        if port.event == 'token-created' and port.token is False:
            raise ValueError('A token creation cannot require a nontoken')
        return self

    def compatible(
        self, observation: Observation, *, holder: str | None = None, earlier_this_turn: bool | None = None
    ) -> bool | None:
        """Test the participant and window. This never establishes a threshold or a game state."""
        if self.window == 'on-holder':
            return observation.check(self.endpoint, holder=holder)
        if observation.facts.get('actor') not in ('you', 'opponent'):
            observation = replace(observation, facts={**observation.facts, 'actor': None})
        window = earlier_this_turn if isinstance(earlier_this_turn, bool) else None
        return conjunction((observation.check(self.endpoint, holder=holder), window))


type TargetPlayer = Literal['you', 'opponent', 'either']
_COUNTER_RESULTS = {'spell-countered', 'spell-or-ability-countered', 'ability-countered'}


class StackResponse(_Record):
    """A restriction on the selected stack object and its targets (CR 115.7, 115.9)."""

    operation: Literal['change', 'counter']
    kind: Literal['spell', 'ability', 'either']
    clause: str = Field(min_length=1)
    single_only: bool = False
    controlled: str | None = None
    protects_you: bool = False

    @model_validator(mode='after')
    def check_selector(self) -> Self:
        protects = self.controlled is not None or self.protects_you
        if self.operation == 'change':
            if protects:
                raise ValueError('A target change cannot have protection filters')
        elif self.single_only or not protects:
            raise ValueError('A restricted counter needs a protected player or permanent')
        if self.controlled is not None:
            compile_fragment(self.controlled)
        return self

    def check_output(self, output: Endpoint | None) -> None:
        """The stack object is the countered participant. Changing its targets creates no Event."""
        if self.operation == 'change':
            if output:
                raise ValueError('A target change has no independent output')
            return
        event = 'spell-or-ability-countered' if self.kind == 'either' else f'{self.kind}-countered'
        if not output or output.event != event or output.subject != 'deck' or output.origin != 'stack':
            raise ValueError('A restricted counter needs the matching stack output')


class RedirectToSource(StackResponse):
    """Compiled only from an explicit replacement participant and verified command."""

    replacement: Literal['self'] = 'self'

    def check_output(self, output: Endpoint | None) -> None:
        if self.operation != 'change' or output != self.target():
            raise ValueError('The original action must be able to target the responder')

    def target(self) -> Endpoint:
        condition = 'event.redirected'
        if self.kind != 'either':
            condition += f' && event.targeting_kind == {json.dumps(self.kind)}'
        return Endpoint(
            event='became-target',
            subject='self',
            actor='either',
            fragment='',
            origin='battlefield',
            guards=[Guard(condition=condition)],
        )


class Branch(_Record):
    """One pairing on a numbered Oracle line. Parallel branches can share that line."""

    line: int = Field(ge=1)
    payment: int | None = Field(default=None, ge=1)
    action: int | None = Field(default=None, ge=1)
    source_clause: str | None = None
    roll_range: tuple[int, int | None] | None = None
    incomplete_alternatives: bool = False
    activation: Endpoint | None = None
    branch: str = Field(pattern=r'^[a-z][a-z0-9-]{0,79}$')
    payment_component: int | None = Field(
        default=None,
        validate_default=True,
        ge=1,
        description='One-based price component. Absent on effects and consequences.',
    )
    trigger: Endpoint | None
    output: Endpoint | None
    relation: Literal['same', 'copy', 'independent', 'modify'] | None = None
    from_results: tuple[str, ...] = ()
    conditions: list[str] = Field(default_factory=list, max_length=16)
    requires: tuple[RequiredEvent, ...] = ()
    unqualified_target: bool = False
    targets: bool | None = None
    single_target: bool | None = None
    target_player: TargetPlayer | None = None
    response: StackResponse | None = None

    rule: RuleId | None = None
    token_card: TokenSpec | None = None
    added_ability: RuleId | None = None
    quantity: int | None = Field(default=None, ge=1)
    tapped: bool | None = None
    cost: Cost | None = None
    casting: CastingCost | None = None
    mana: Mana | None = None
    production: ManaProduction | None = None
    kind: SourceKind | None = None
    is_mana_ability: bool | None = None
    keyword_rule: str | None = None
    occurrence: int = Field(default=1, ge=1)
    property_name: RuleId | None = None
    investigate: bool = False
    ability_line: int | None = Field(default=None, ge=1)
    mode: RuleId | None = None

    @field_validator('payment_component')
    @classmethod
    def archived_component(cls, value: int | None, info: ValidationInfo) -> int | None:
        """Only an exact indexed payment ID can supply a historical branch's role."""
        payment = info.data.get('payment')
        branch = info.data.get('branch', '')
        if value is None and payment and (match := re.fullmatch(rf'instruction-{payment}-pay-([1-9][0-9]*)', branch)):
            return int(match[1])
        return value

    def missing_response(self, lines: list[str]) -> bool:
        return _missing_response(self, lines)

    @model_validator(mode='after')
    def check_instruction(self) -> Self:
        if self.payment_component and (
            not self.payment
            or not self.cost
            or not self.output
            or self.branch != f'instruction-{self.payment}-pay-{self.payment_component}'
        ):
            raise ValueError('A payment component belongs only to its indexed price branch')
        _check_instruction(self)
        return self

    @model_validator(mode='after')
    def check_direction(self) -> Self:
        _check_direction(self)
        return self


def validate_edge(edge: Ability, lines: list[str]) -> None:
    """Check a graph edge before coverage can remove a contradictory result."""
    _check_instruction(edge)
    _check_direction(edge)
    if _missing_response(edge, lines):
        raise ValueError('Counter omits its targeting restriction')


def _missing_response(edge: Branch | Ability, lines: list[str]) -> bool:
    """A literal target restriction can veto a plain counter but cannot supply a response."""
    from pipeline.transforms.strategy.corpus_rules import _printed

    if edge.response or edge.keyword_rule or not edge.output or edge.line > len(lines):
        return False
    if edge.output.event not in _COUNTER_RESULTS:
        return False
    command = _printed(edge.source_clause or lines[edge.line - 1]).partition('"')[0]
    return ' that targets ' in command.casefold()


def _check_instruction(edge: Branch | Ability) -> None:
    out = edge.output
    if edge.response:
        edge.response.check_output(out)
        if (
            edge.targets is not True
            or edge.single_target is not True
            or edge.target_player
            or edge.kind not in ('spell', 'activated')
            or edge.trigger
            or edge.activation
            or edge.rule
            or edge.property_name
        ):
            raise ValueError('A response must target a single spell or ability')
    if edge.property_name and (
        out
        or edge.trigger
        or edge.rule
        or (not edge.keyword_rule and edge.property_name not in {'double-damage', 'triple-damage'})
    ):
        raise ValueError('A static property needs its own verified keyword')
    if edge.investigate and edge.rule != 'clue':
        raise ValueError('Investigate requires the predefined Clue')
    if (edge.cost and edge.cost.additional and not edge.casting) or (edge.mana and edge.mana.cost.additional):
        raise ValueError('A symbolic additional payment requires a cast')
    if not CANONICAL and edge.trigger and edge.trigger.granted_keyword:
        raise ValueError('Keyword grants describe outputs')
    if edge.trigger and edge.trigger.destination and edge.trigger.event != 'card-moved-from-exile':
        raise ValueError('Only a move from exile can specify a trigger destination')
    if (
        out
        and out.granted_keyword == 'fabricate'
        and (
            edge.trigger
            or edge.cost
            or edge.mana
            or out.subject != 'deck'
            or out.token is not False
            or out.actor != 'you'
            or out.origin not in (None, 'battlefield')
        )
    ):
        raise ValueError('Only continuous Fabricate grants to nontoken creatures you control are supported')
    created = out is not None and out.event == 'token-created'
    if edge.token_card and (not created or edge.rule or edge.added_ability):
        raise ValueError('token_card requires a custom, non-copy token creation')
    definition = definitions().get(edge.rule) if edge.rule else None
    if edge.ability_line and (edge.ability_line > edge.line or not (edge.mode or edge.casting or edge.roll_range)):
        raise ValueError('A mode must identify its common ability header')
    if edge.production and (not out or out.event != 'mana-produced' or edge.mana):
        raise ValueError('Production must belong to a single mana result')
    if edge.mana and (
        edge.cost
        or not out
        or not (
            (out.event == 'ability-granted' and out.subject == 'deck')
            or (out.event == 'mana-produced' and out.subject == 'self')
        )
    ):
        raise ValueError('A mana activation must name the holder and carry its own cost')
    if definition and definition.selection:
        if out or edge.added_ability or edge.quantity or edge.tapped is not None:
            raise ValueError('A token selection derives the copy from its chosen participant')
        return
    # A printed amount is evidence about this one result. Only a maker
    # uses quantity for token multiplicity. Never unroll other Events.
    amount = out and out.event in {
        'mill',
        'surveil',
        'adapt',
        'became-monstrous',
        'connive',
        'discover',
        'amass-orcs',
        'counter-placed',
        'counter-modified',
        'permanent-returned',
        'draw-a-card',
        'lifegain',
        'life-loss-drain',
        'life-total-set',
        'mana-produced',
    }
    if edge.payment_component and out and edge.cost:
        if out.event == 'became-tapped' and out.subject == 'deck':
            amount = edge.quantity == edge.cost.tap_count
        if out.event == 'counter-removed':
            amount = edge.quantity == edge.cost.remove_count
        if out.event == 'permanent-sacrificed' and out.subject == 'deck':
            amount = edge.quantity == (edge.cost.sacrifice_count or 1)
        if out.event == 'card-exiled' and out.subject == 'deck':
            amount = edge.quantity == (edge.cost.exile_count or 1)
        if out.event == 'discard' and out.subject == 'deck':
            amount = edge.cost.discard is not True and edge.quantity == edge.cost.discard
    entry = out and out.is_battlefield_entry
    if (
        (edge.rule or (edge.quantity and not amount) or (edge.tapped is not None and not entry))
        and not created
        and not (edge.rule and not definition and not out)
    ):
        raise ValueError('Token parameters require a token instruction')
    if definition:
        if not out or out.subject != 'created':
            raise ValueError('Expected a created token')
        if definition.trigger and (not edge.trigger or edge.trigger.event != definition.trigger):
            raise ValueError('Wrong trigger for the referenced instruction')
        if definition.type_line:
            if definition.trigger and edge.trigger and edge.trigger.subject != 'self':
                raise ValueError('The intrinsic entry ability belongs to this permanent')
            if (
                out.token_type != definition.type_line
                or (out.token_colors is not None and set(out.token_colors) != set(definition.colors))
                or out.token_power not in (None, definition.power)
                or out.token_toughness not in (None, definition.toughness)
            ):
                raise ValueError('Conflicting predefined token characteristics')
        elif not edge.trigger or edge.trigger.subject not in ('other', 'any', 'self'):
            raise ValueError('Object copy needs a trigger participant')
    if edge.trigger and edge.trigger.event == 'permanent-dies':
        for guard in edge.trigger.guards:
            if guard.slot == 'dealer' and not guard.links('damaged', 'object'):
                raise ValueError('Damage evidence must bind the victim of this death')
    if edge.added_ability:
        if not edge.rule or (definition and definition.type_line) or not out:
            raise ValueError('Only a modified copy can acquire an explicit activation')
        added = definitions().get(edge.added_ability)
        if added and (not added.life or added.type_line != out.token_type):
            raise ValueError('Unsupported activation on a modified copy')


def _check_direction(edge: Branch | Ability) -> None:
    if (
        edge.relation == 'same'
        and edge.trigger
        and (
            edge.trigger.subject == 'player'
            or (edge.trigger.event == 'became-target' and edge.output and edge.output.subject == 'player')
        )
    ):
        # On a targeting Event the actor denotes the spell or ability's
        # controller. A result on that player follows the actor, not the permanent.
        if not edge.output or edge.output.subject != 'player' or edge.trigger.actor != edge.output.actor:
            raise ValueError('The same player must have the same role at both endpoints')
    elif edge.relation in ('same', 'copy', 'modify'):
        if (
            not edge.trigger
            or not edge.output
            or edge.trigger.subject == 'player'
            or edge.output.subject not in ('deck', 'self')
        ):
            raise ValueError('A dependent output needs an input object and an output object')
        if edge.relation == 'copy' and (
            edge.trigger.event not in ('spell-on-stack', 'spell-cast', 'spell-copied')
            or edge.output.event != 'spell-copied'
            or edge.output.subject != 'deck'
        ):
            raise ValueError('A spell copy must derive from a selected spell')
        if edge.relation == 'modify' and (edge.trigger.event, edge.output.event) != (
            'counter-placed',
            'counter-modified',
        ):
            raise ValueError('A modifier only changes an existing placement')
    if edge.output and edge.output.event == 'counter-modified' and edge.relation != 'modify':
        raise ValueError('An independent output cannot modify an existing placement')
    if edge.activation and (
        edge.trigger
        or edge.output
        or not (edge.payment if isinstance(edge, Branch) else edge.payment_id)
        or edge.kind not in ('activated', 'loyalty')
        or edge.activation.event != 'ability-activated'
        or edge.activation.subject != 'self'
    ):
        raise ValueError('An activation requires its own paid action')
    if not any((edge.trigger, edge.output, edge.rule, edge.activation, edge.property_name, edge.response)):
        if isinstance(edge, Branch):
            from pipeline.transforms.strategy.ability_permissions import PermissionBranch

            permission = isinstance(edge, PermissionBranch)
        else:
            from pipeline.transforms.strategy.ability_events import RuleResult

            permission = edge.permission is not None or isinstance(edge.printed_result, RuleResult)
        if not permission:
            raise ValueError('A branch needs an input or an output')
    if edge.trigger and edge.trigger.subject in ('deck', 'created'):
        raise ValueError('A trigger filters an existing participant')
    if edge.output and edge.output.event == 'token-created' and edge.output.subject != 'created':
        raise ValueError('A new token requires its effective characteristics')
    if (
        edge.output
        and edge.output.subject in ('deck', 'self')
        and edge.output.token
        and not (edge.output.subject == 'deck' and edge.output.event in ('permanent-sacrificed', 'ability-granted'))
        and not (
            edge.kind == 'delayed'
            and edge.output.event == 'card-exiled'
            and edge.from_results
            and getattr(edge, 'created_by', None)
        )
    ):
        raise ValueError('A printed card cannot supply a token')
    if edge.output and edge.output.subject in ('any', 'other'):
        raise ValueError('Identify the actual output participant')


class PaymentBindings(NamedTuple):
    """Local participants of one verified activation, shared by both projections."""

    counter_on_self: bool = False
    sacrifice_other: bool = False
    returned: Literal['self', 'deck', 'other'] = 'deck'
    return_count: int | None = None
    discard_fragment: str = ''
    discard_hand: bool = False
    variable_sacrifice: bool = False
    tap_count: int | Literal['any'] | None = None

    @property
    def needs_port_filter(self) -> bool:
        """The plain Cost fields cannot express these participant restrictions."""
        return bool(
            self.discard_fragment or self.discard_hand or self.tap_count in (2, 'any') or self.variable_sacrifice
        )


def _counter_cost(clause: str, count: int | None = None, *, placing: bool = False) -> tuple[str, str] | None:
    """Corroborate the declared number, kind and holder of a counter price (CR 122.1)."""
    from pipeline.transforms.strategy.payment_selectors import _quantity

    verb, preposition = ('Put', 'on') if placing else ('Remove', 'from')
    phrase, sep, holder = clause.partition(f' {preposition} this ')
    if not sep or not phrase.startswith(verb + ' ') or not re.fullmatch(r'[\w-]+', holder):
        return None
    if placing and holder not in (
        'permanent',
        'artifact',
        'battle',
        'creature',
        'enchantment',
        'land',
        'planeswalker',
        'token',
    ):
        return None
    noun = _quantity(phrase.removeprefix(verb + ' '), count)
    match = re.fullmatch(r'([\w+/\u2212-]+) counter', noun or '')
    return (match[1], holder) if match else None


def _return_selection(clause: str, holder: str | None) -> tuple[str, Literal['self', 'deck', 'other']] | None:
    """Corroborate a typed return. Only a local antecedent can identify 'it'."""
    match = re.fullmatch(r"Return (.+) to its owner['\u2019]s hand", clause)
    if not match:
        return None
    obj = match[1]
    if obj == 'it':
        if not holder:
            return None
        obj = f'this {holder}'
    who, _, noun = obj.partition(' ')
    if who in ('a', 'an', 'another') and noun.endswith(' you control'):
        noun = noun.removesuffix(' you control')
    elif who != 'this':
        return None
    expected = '' if noun == 'permanent' else f't:{noun.casefold()}'
    if not re.fullmatch(r'[\w-]+', noun):
        return None
    return expected, ('self' if who == 'this' else 'other' if who == 'another' else 'deck')


def returns_holder(command: str, card: dict) -> bool:
    """Reuse the printed return selector for an effect referring to its own permanent."""
    from pipeline.transforms.strategy.fragments import PERMANENT

    choice = _return_selection(command.capitalize(), None)
    if not choice or choice[1] != 'self':
        return False
    try:
        return compile_fragment(PERMANENT)(card) is True and compile_fragment(choice[0])(card) is True
    except ValueError:
        return False


def return_filters(lines: list[str]) -> dict[int, str]:
    """Ground the wire selector with the same price parser that verifies the chosen holder.

    This never supplies a payment. The author still has to identify the
    activation and the verifier checks every component against the source.
    """
    from pipeline.transforms.strategy.fragments import _TYPES
    from pipeline.transforms.strategy.mechanic_grounding import activation_price
    from pipeline.transforms.strategy.payment_selectors import price_clauses

    filters = {}
    for number, line in enumerate(lines, 1):
        price, colon, _ = line.rpartition(' | ')[2].partition('"')[0].partition(':')
        if not colon or price.casefold().count('return ') != 1:
            continue
        for part in price_clauses(activation_price(price)):
            first, joined, back = part.partition(' and return ')
            prior = _counter_cost(first) if joined else None
            if joined and not prior:
                continue
            choice = _return_selection('Return ' + back if joined else first, prior[1] if prior else None)
            if choice and (not choice[0] or choice[0][2:] in _TYPES):
                filters[number] = choice[0]
    return filters


def _price_corroborated(price: str, cost: Cost | None) -> bool:
    return payment_bindings(price, cost) is not None


class VerifiedPrice(NamedTuple):
    """One corroborated cost and the participant restrictions it supplies."""

    cost: Cost
    bindings: PaymentBindings

    @property
    def restrictions(self) -> PaymentBindings | None:
        """A plain payment does not add a participant restriction to its result."""
        return self.bindings if self.bindings != PaymentBindings() else None


def payment_bindings(
    price: str,
    cost: Cost | None,
    *,
    source_name: str | None = None,
    conditions: tuple[str, ...] = (),
    sacrifice_guards: tuple[Guard, ...] = (),
) -> PaymentBindings | None:
    """Binding-only view for historical instruction consumers."""
    proof = verify_payment(
        price, cost, source_name=source_name, conditions=conditions, sacrifice_guards=sacrifice_guards
    )
    return proof.bindings if proof else None


def requires_chosen_type(guards: Iterable[Guard]) -> bool:
    """Only a mandatory object predicate establishes the chosen-type restriction."""
    return any(
        g.slot == 'object'
        and (g.requirements.get('chosen_type') is True or g.requirements.get('has_chosen_type') is True)
        for g in guards
    )


def verify_payment(
    price: str,
    cost: Cost | None,
    *,
    source_name: str | None = None,
    conditions: tuple[str, ...] = (),
    sacrifice_guards: tuple[Guard, ...] = (),
) -> VerifiedPrice | None:
    """Check the supplied activation cost against its citation. Never derive a cost here.

    Check each printed requirement once (CR 602.1a). An extra payment
    could belong to the enclosing ability rather than a quoted one. The
    author still supplies object fragments and restrictions.
    """
    from pipeline.transforms.strategy.branch_coverage import self_discard_price
    from pipeline.transforms.strategy.mechanic_grounding import activation_price
    from pipeline.transforms.strategy.payment_selectors import (
        card_count,
        cards_match,
        discard_selector,
        price_clauses,
        sacrifice_matches,
        tap_matches,
        unattach_matches,
    )

    if not cost:
        return None
    price = activation_price(price)
    conditions = tuple(c.removesuffix('.') for c in conditions)
    if price.startswith('Channel — ') or 'Discard this card' in price:
        return VerifiedPrice(cost, PaymentBindings()) if self_discard_price(price, cost) else None
    if source_name and 'Sacrifice ' in price:
        # Names can include commas. Resolve the complete self reference
        # before splitting the price into independently consumed clauses.
        short = source_name.partition(',')[0]
        price = re.sub(
            rf'(^|, )Sacrifice (?:{re.escape(source_name)}|{re.escape(short)})(?=, | and |$)',
            r'\g<1>Sacrifice this permanent',
            price,
        )
    if source_name and (cost.remove_counter or cost.put_counter):
        # CR 201.5 and 201.5c. Match the complete name before splitting on
        # commas. A shorter citation must equal the full pre-comma name.
        short = source_name.partition(',')[0]
        price = re.sub(
            rf'( counters? (?:from|on) )(?:{re.escape(source_name)}|{re.escape(short)})(?=, |$)',
            r'\g<1>this permanent',
            price,
        )
    remaining = set(cost.model_dump(exclude_defaults=True)) - {'sacrifice_token'}
    bindings = PaymentBindings()
    for clause in price_clauses(price):
        # An antecedent cannot cross a comma or an intervening payment.
        part, joined, tail = clause.partition(' and return ')
        holder = None
        if part.startswith('Remove '):
            counter = _counter_cost(part, cost.remove_count)
            if not counter or counter[0] != cost.remove_counter or 'remove_counter' not in remaining:
                return None
            holder = counter[1]
            remaining.remove('remove_counter')
            remaining.discard('remove_count')
            bindings = bindings._replace(counter_on_self=True)
            if not joined:
                continue
            part = f'Return {tail}'
        elif joined:
            return None
        if part.startswith('Put '):
            counter = _counter_cost(part, cost.put_count, placing=True)
            if not counter or counter[0] != cost.put_counter or 'put_count' not in remaining:
                return None
            bindings = bindings._replace(counter_on_self=True)
            remaining.remove('put_count')
            field = 'put_counter'
        elif part == cost.mana:
            field = 'mana'
        elif part == '{T}':
            field = 'tap'
        elif part.startswith('Sacrifice '):
            noun = part.removeprefix('Sacrifice ')
            if noun.startswith('this '):
                own, joined, noun = noun.partition(' and ')
                if not re.fullmatch(r'this [\w-]+', own) or 'sacrifice_self' not in remaining:
                    return None
                remaining.remove('sacrifice_self')
                if not joined:
                    continue
            if noun.startswith('another '):
                bindings = bindings._replace(sacrifice_other=True)
                noun = 'a ' + noun.removeprefix('another ')
            elif cost.sacrifice_count == 2 and (pair := re.fullmatch(r'(two|2) other (.+)', noun)):
                bindings = bindings._replace(sacrifice_other=True)
                noun = f'{pair[1]} {pair[2]}'
            if noun.endswith(' of the chosen type'):
                # The scalar chosen-type fact describes only the first selected permanent.
                if CANONICAL and cost.sacrifice_count not in (None, 1):
                    return None
                if not requires_chosen_type(sacrifice_guards):
                    return None
                noun = noun.removesuffix(' of the chosen type')
            if noun.startswith('X '):
                if part not in conditions or cost.sacrifice_count is not None or not noun.endswith('s'):
                    return None
                # Any one eligible object can take part for X >= 1. This
                # does not choose X or establish that X objects exist.
                bindings = bindings._replace(variable_sacrifice=True)
                noun = 'a ' + noun[2:-1]
            if not sacrifice_matches(noun, cost):
                return None
            remaining.discard('sacrifice_count')
            field = 'sacrifice'
        elif part.startswith('Discard '):
            noun = part.removeprefix('Discard ')
            count = card_count(noun) if CANONICAL and cost.discard is True else cost.discard
            if not count or not cards_match(noun, count, ''):
                # An empty selector needs the exact payment citation. A typed
                # selector must match even when the citation also appears.
                cited = part in conditions
                if CANONICAL:
                    claims = {c.casefold() for c in conditions if c.casefold().startswith('discard ')}
                    if claims and claims != {part.casefold()}:
                        return None
                    cited = bool(claims)
                if part == 'Discard your hand' and cost.discard is True and cited:
                    bindings = bindings._replace(discard_hand=True)
                elif count == 1 and (fragment := discard_selector(part)):
                    if CANONICAL and isinstance(cost, SelectedDiscardCost):
                        if cost.discard_fragment.casefold() != fragment:
                            return None
                        remaining.discard('discard_fragment')
                    elif not cited:
                        return None
                    bindings = bindings._replace(discard_fragment=fragment)
                else:
                    return None
            if CANONICAL and cost.discard is True and not bindings.discard_hand:
                cost = cost.model_copy(update={'discard': count})
            field = 'discard'
        elif (
            CANONICAL
            and cost.life == 'commander-colors'
            and part.startswith('Pay life ')
            and 'commander' in part
            and 'color identity' in part
        ) or (isinstance(cost.life, int) and part == f'Pay {cost.life} life'):
            field = 'life'
        elif CANONICAL and part.startswith('Pay ') and cost.remove_from == 'you':
            from pipeline.transforms.strategy.payment_selectors import _number

            # Oracle uses repeated symbols for small amounts and a count before a single symbol.
            symbols = part.removeprefix('Pay ')
            if re.fullmatch(r'(?:\{E\})+', symbols):
                count = symbols.count('{E}')
            else:
                word, _, unit = symbols.partition(' ')
                if unit != '{E}':
                    return None
                count = _number(word)
            if count != cost.remove_count:
                return None
            remaining.discard('remove_from')
            remaining.discard('remove_count')
            field = 'remove_counter'
        elif part in ('Exile this card from your hand', 'Exile this card from your graveyard'):
            field = 'exile_self_from_hand' if part.endswith('hand') else 'exile_self_from_graveyard'
        elif part.startswith('Exile ') and part.endswith(' from your graveyard'):
            noun = part.removeprefix('Exile ').removesuffix(' from your graveyard')
            if not cards_match(noun, cost.exile_count, cost.exile_from_graveyard):
                return None
            remaining.discard('exile_count')
            field = 'exile_from_graveyard'
        elif part.startswith('Unattach ') and unattach_matches(part.removeprefix('Unattach '), cost.unattach):
            field = 'unattach'
        elif part.startswith('Tap '):
            noun = part.removeprefix('Tap ')
            if cost.tap_count is not None:
                if not tap_matches(noun, cost.tap_permanent, cost.tap_count):
                    return None
                remaining.discard('tap_count')
                bindings = bindings._replace(tap_count=cost.tap_count)
            elif not tap_matches(noun, cost.tap_permanent):
                if part not in conditions or not cost.tap_permanent or not tap_matches(noun, cost.tap_permanent, 2):
                    return None
                bindings = bindings._replace(tap_count=2)
            field = 'tap_permanent'
        elif part.startswith('Return '):
            from pipeline.transforms.strategy.payment_selectors import _quantity

            group = re.fullmatch(
                r"Return (.+) you control to their (?:owner['\u2019]s hand|owners['\u2019] hands)", part
            )
            if group:
                count = cost.return_count or 2
                noun = _quantity(group[1], count)
                if not noun or count < 2:
                    return None
                part = f"Return a {noun} you control to its owner's hand"
                bindings = bindings._replace(return_count=count)
            elif cost.return_count not in (None, 1):
                return None
            remaining.discard('return_count')
            selection = _return_selection(part, holder)
            if not selection or cost.return_permanent is None or cost.return_permanent.casefold() != selection[0]:
                return None
            bindings = bindings._replace(returned=selection[1])
            field = 'return_permanent'
        else:
            return None
        if field not in remaining:
            return None
        remaining.remove(field)
    return None if remaining else VerifiedPrice(cost, bindings)


def _independent_result(
    b: Branch | Ability,
    source: str,
    modern: bool,
    *,
    paid: bool,
    verified_mana: bool = False,
    verified_producer: bool = False,
) -> bool:
    """Decide whether a branch can survive a gap on its own line."""
    from pipeline.transforms.strategy.branch_coverage import conditional_investigate

    if b.response or (b.unqualified_target and b.output and b.output.event in _COUNTER_RESULTS):
        # An omitted restriction can change which original actions qualify.
        return False
    if b.keyword_rule:
        # Only the compiler can produce this receipt, after verifying the
        # entire standalone keyword, including any printed payment.
        return modern and (b.keyword_rule == 'cycling' or bool(b.source_clause))
    # A corroborated direct result still needs the activation price check below.
    if (
        b.production
        and b.kind not in ('triggered', 'delayed', 'spell')
        and not (b.kind == 'activated' and verified_mana)
    ):
        return False
    if b.mana:
        return False
    grant = b.output and b.output.granted_keyword
    if not modern:
        return not (b.rule or grant)

    body = b.source_clause or source.rpartition(' | ')[2]
    if b.kind == 'activated' and body.startswith('Unearth '):
        # CR 702.84a. Corroborate the printed price and holder independently
        # of reminder text. This does not supply any missing results.
        printed, _, reminder = body.partition(' (')
        return bool(
            b.cost
            and b.cost.mana
            and b.cost == Cost(mana=b.cost.mana)
            and printed == f'Unearth {b.cost.mana}'
            and (not reminder or (reminder.endswith(')') and ')' not in reminder[:-1]))
            and b.output
            and b.output.subject == 'self'
            and b.output.actor == 'you'
            and (
                (b.output.event == 'recursion-from-graveyard' and b.output.destination == 'battlefield')
                or grant == 'haste'
            )
        )
    # Never borrow the price of an embedded ability, or its grantor's.
    price, colon, _ = body.partition('"')[0].partition(':')
    if (
        colon
        and (price.startswith('Channel — ') or 'Discard this card' in price)
        and not b.trigger
        and b.kind not in ('activated', 'delayed')
    ):
        return False
    # Mode effects inherit their already-checked header. A bullet is not
    # another activation and does not repeat the price.
    activation = not b.ability_line and (b.kind == 'activated' or (colon and price.startswith('{') and not b.trigger))
    if activation and not paid and (not colon or not _price_corroborated(price, b.cost)):
        return False
    if grant:
        return grant != 'fabricate' and not b.rule
    if not b.output or b.output.event != 'token-created':
        return not b.rule
    if verified_producer and b.kind == 'spell':
        return True
    if 'investigate' in body.casefold():
        return conditional_investigate(b, body)
    return not b.rule and (b.trigger is not None or not body.startswith(('When ', 'Whenever ')))


def supported_edges(
    edges: list[Ability],
    lines: list[str],
    unsupported: set[int],
    *,
    partial: set[str],
    producers: Set[str] = frozenset(),
) -> list[Ability]:
    """Only the source declaration can attest to a modal header on a direct edge."""
    kept = _supported(
        edges,
        lines,
        unsupported,
        independent_effects=True,
        producers=producers,
        verified=frozenset(
            e.payment_id[1] for e in edges if e.payment_evidence is not None and e.payment_id is not None
        ),
        partial=lambda edge: edge.branch in partial,
        has_header=lambda edge: edge.declaration is not None and edge.ability_line == edge.declaration.line,
    )
    if not unsupported:
        return kept
    from pipeline.transforms.strategy.ability_events import RuleResult
    from pipeline.transforms.strategy.provision_values import QuantityValue

    # A scalar on a disputed line cannot survive without the operation it annotates.
    return [
        edge
        for edge in kept
        if not (
            edge.line in unsupported
            and isinstance(effect := edge.printed_result, RuleResult)
            and isinstance(effect.rule, QuantityValue)
            and not any(
                other.declaration is edge.declaration
                and other.action_id == edge.action_id
                and other.result_index == effect.rule.result_index
                for other in kept
            )
        )
    ]


def _supported[T: (Branch, Ability)](
    edges: list[T],
    lines: list[str],
    gaps: set[int],
    *,
    independent_effects: bool,
    verified: frozenset[int],
    partial: Callable[[T], bool],
    has_header: Callable[[T], bool],
    producers: Set[str] = frozenset(),
) -> list[T]:
    """A shared gap blocks every mode unless the compiler verified an independent alternative."""
    if not gaps:
        return edges
    casts = casting_scope(lines)
    blocked_modes: dict[int, int] = {}
    missing_header = None
    for number, line in enumerate(lines, 1):
        # The face label and bullet are source delimiters. Their structure
        # can veto a branch but can never supply a cost, trigger or output.
        if mode_line(line):
            if missing_header:
                blocked_modes[number] = missing_header
        else:
            missing_header = number if number in gaps else None

    def supported(b: T) -> bool:
        # The compiler verifies the scope for this particular trigger.
        # Its evidence cannot cover a sibling, unlinked bullet or row gap.
        scoped = (
            independent_effects
            and partial(b)
            and (b.trigger is not None or (b.kind == 'spell' and b.mode is not None and has_header(b) and not b.cost))
        )
        if b.line in blocked_modes and not (scoped and b.ability_line == blocked_modes[b.line]):
            return False
        if b.ability_line in gaps and not scoped:
            return False
        if casts.get(b.line) in gaps and not b.trigger and b.kind in (None, 'spell') and not b.keyword_rule:
            return False
        if b.line not in gaps or (scoped and not b.ability_line):
            return True
        # Typed activations have already been proven against the source
        # before projection. Only an archive can lack the compiler receipt.
        price = b.payment if isinstance(b, Branch) else b.payment_id[1] if b.payment_id else None
        return _independent_result(
            b,
            lines[b.line - 1],
            independent_effects,
            paid=price is not None and price in verified,
            verified_mana=not isinstance(b, Branch) and partial(b),
            verified_producer=b.branch in producers,
        )

    return [b for b in edges if supported(b)]


class Extraction(_Record):
    """A complete response includes explicit gaps. A failed request is never a negative cache entry."""

    branches: list[Branch] = Field(max_length=128)
    # Only the instruction itself attests to the header. A bullet referencing
    # a line cannot establish that the author read the cost on that line.
    headers: list[int] = Field(default_factory=list, max_length=128)
    unsupported: list[int]
    ignored: list[int] = Field(default_factory=list)

    @model_validator(mode='after')
    def unique_branches(self) -> Self:
        if len({(b.line, b.branch) for b in self.branches}) != len(self.branches):
            raise ValueError('Duplicate branch on the same ability')
        return self

    def unaccounted_lines(self, lines: list[str]) -> set[int]:
        """Missing numbers are distinguishable from explicit judgments about the source."""
        covered = {*self.unsupported, *self.ignored, *(b.line for b in self.branches)}
        covered.update(self.headers)
        return set(range(1, len(lines) + 1)) - covered

    def with_modal_gaps(self, lines: list[str]) -> Self:
        """An ignored header cannot establish the price or trigger of a claimed bullet."""
        if not self.ignored:
            return self
        claimed = {b.line for b in self.branches}
        missing = set()
        header = None
        for number, text in enumerate(lines, 1):
            if not mode_line(text):
                header = number
            elif number in claimed and header is not None and header in self.ignored:
                missing.add(header)
        if not missing:
            return self
        return self.model_copy(
            update={
                'ignored': [n for n in self.ignored if n not in missing],
                'unsupported': [*self.unsupported, *sorted(missing)],
            }
        )

    def supported_branches(
        self, lines: list[str], *, independent_effects: bool = False, verified: frozenset[int] | None = None
    ) -> list[Branch]:
        """A shared gap blocks every mode unless only another trigger is missing."""
        branches = self.branches
        gaps = set(self.with_modal_gaps(lines).unsupported)
        if verified is None and independent_effects and gaps:
            from pipeline.transforms.strategy.ability_proof import archived_prices

            branches, verified = archived_prices(branches, lines, gaps)
        return _supported(
            branches,
            lines,
            gaps,
            independent_effects=independent_effects,
            verified=verified or frozenset(),
            partial=lambda branch: branch.incomplete_alternatives,
            has_header=lambda branch: branch.ability_line in self.headers,
        )

    def validate_source(self, lines: list[str], events: set[str]) -> None:
        claimed = {*self.headers, *self.unsupported, *(b.line for b in self.branches)}
        if claimed.intersection(self.ignored):
            raise ValueError('An ignored line cannot also be claimed')
        missing = self.unaccounted_lines(lines)
        if missing:
            raise ValueError(f'Oracle lines unaccounted for: {sorted(missing)}')
        for line in claimed.union(self.ignored):
            if not 1 <= line <= len(lines):
                raise ValueError(f'Missing source line {line}')
        validate_sources(self.branches, lines, events, set(self.headers), set(self.ignored), set(self.unsupported))


def result_price_matches(price: Cost, result: Cost) -> bool:
    """Only the selected sacrifice may be narrowed on a dependent result."""
    return price == result or (
        price.sacrifice is not None
        and result.sacrifice is not None
        and price.model_copy(update={'sacrifice': result.sacrifice}) == result
        and (not price.sacrifice or result.sacrifice.startswith(f'({price.sacrifice}) ('))
    )


def _modal_price[T: (Branch, Ability)](branch: T, edges: list[T]) -> Cost | None:
    """Compare modes on the owning action's price, keeping result filters on their branches."""
    if not branch.cost or branch.cost.sacrifice is None or branch.payment_component:
        return branch.cost
    action = branch.action if isinstance(branch, Branch) else branch.action_id
    payment = branch.payment if isinstance(branch, Branch) else branch.payment_id
    if not action or action != payment:
        return branch.cost
    for edge in edges:
        if (
            edge.line != branch.ability_line
            or not edge.payment_component
            or not edge.cost
            or not edge.output
            or edge.output.event != 'permanent-sacrificed'
            or edge.output.subject != 'deck'
        ):
            continue
        owner = edge.action if isinstance(edge, Branch) else edge.action_id
        receipt = edge.payment if isinstance(edge, Branch) else edge.payment_id
        if owner == receipt == action and result_price_matches(edge.cost, branch.cost):
            return edge.cost
    return branch.cost


def validate_sources[T: (Branch, Ability)](
    edges: list[T], lines: list[str], events: set[str], headers: set[int], ignored: set[int], unsupported: set[int]
) -> None:
    """Check activation, roll, face and mode ownership across the same printed source."""
    modes: dict[int, Cost | None] = {}
    labels: dict[tuple[int, str | None], int] = {}
    sacrifices = {b.line for b in edges if b.output and b.output.event == 'permanent-sacrificed'}
    for branch in edges:
        if branch.token_card:
            branch.token_card.validate_source(lines[branch.line - 1], unsupported=branch.line in unsupported)
        row = definitions().get(branch.rule) if branch.rule else None
        if row and row.selection:
            # Inline alternatives share their line. Standalone modes must
            # identify the header carrying their common payment.
            if (
                branch.mode
                and not branch.ability_line
                and not any(b.line == branch.line and b.mode and b.mode != branch.mode for b in edges)
            ):
                raise ValueError('Mode missing its header')
            if branch.line in sacrifices and (
                not branch.cost or (branch.cost.sacrifice is None and not branch.cost.sacrifice_self)
            ):
                raise ValueError('Selection lacks an explicit link to the sacrifice')
        if branch.ability_line and not branch.casting:
            header = branch.ability_line
            if header in headers or branch.roll_range:
                body = branch.source_clause or lines[header - 1].rpartition(' | ')[2]
                prefix, colon, _ = body.partition('"')[0].partition(':')
                if colon and '{T}' in prefix and not (branch.cost and branch.cost.tap):
                    raise ValueError('Ability header has an unaccounted tap payment')
                if branch.roll_range and colon and not _price_corroborated(prefix, branch.cost):
                    raise ValueError('The results table requires the full printed activation price')
        if branch.ability_line and not branch.casting and not branch.roll_range:
            header = branch.ability_line
            if labels.setdefault((header, branch.mode), branch.line) != branch.line:
                raise ValueError('Two different choices cannot share a mode identifier')
            if '//' in lines[header - 1 : branch.line]:
                raise ValueError('Mode header cannot cross face boundaries')
            price = _modal_price(branch, edges)
            if header in ignored or any(b.cost and b.cost != price for b in edges if b.line == header):
                raise ValueError('Missing or inconsistent modal payment')
            if modes.setdefault(header, price) != price:
                raise ValueError('Inconsistent payment across modes')
            if lines[header - 1].partition(' | ')[0] != lines[branch.line - 1].partition(' | ')[0] and any(
                ' | ' in lines[i - 1] for i in (header, branch.line)
            ):
                raise ValueError('Mode header cannot belong to another face')
        for endpoint in (branch.trigger, branch.output, *(r.endpoint for r in branch.requires)):
            if endpoint and endpoint.event not in events:
                raise ValueError(f'Unknown Event {endpoint.event!r}')
