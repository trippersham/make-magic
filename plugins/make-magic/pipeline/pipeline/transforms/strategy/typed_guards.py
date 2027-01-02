"""Declare the closed CEL inputs and project them from one graph observation.

An Event fact belongs to the scoped guard. The checked ability's holder and
the incoming Event have separate bindings, even if their object IDs coincide.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from functools import cache
from typing import TYPE_CHECKING, Annotated, Any, Literal, get_args

from cel_expr_python import cel
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, FiniteFloat, TypeAdapter, ValidationError

from pipeline.transforms.strategy.counter_evidence import COUNTER_KEYS, balance
from pipeline.transforms.strategy.graph_builder import CANONICAL

if TYPE_CHECKING:
    from pipeline.transforms.strategy.action_values import ActionValues
    from pipeline.transforms.strategy.event_evidence import AbilityKey, SourceAbilityId


class Closed(BaseModel):
    """Every wire field is required and extra fields are invalid."""

    model_config = ConfigDict(extra='forbid', strict=True, frozen=True, serialize_by_alias=True, allow_inf_nan=False)

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
        """Specialized generic models otherwise lose their declaration's author guidance."""
        super().__pydantic_init_subclass__(**kwargs)
        origin = cls.__pydantic_generic_metadata__['origin']
        if CANONICAL and origin is not None and not cls.__doc__:
            cls.__doc__ = origin.__doc__


class ValueRef[Supplier, Property](Closed):
    """One value on a bound supplier. The enclosing field limits the available properties."""

    origin: Supplier = Field(
        alias='from', description='Which action, Event, Participant or payment supplies the value.'
    )
    property: Property = Field(description='Read this property on that exact binding. Never write an expression.')


@dataclass(frozen=True)
class AnnouncedValue:
    """Each cast of the same ability can have its own X, including zero."""

    source: SourceAbilityId
    cast_id: str
    x: int | None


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
    announcement: AnnouncedValue | ActionValues | None = None
    # Observation can scope controller/commander to a damage dealer and rebind
    # source to a listener for typed reads. Keep the original Event roles here.
    event_facts: Mapping[str, Any] | None = None
    # Host evidence only. A pending sibling shares its citation but cannot prove a return.
    completed_key: AbilityKey | None = None


type Slot = Literal[
    'object',
    'source',
    'listener',
    'recipient',
    'dealer',
    'attachment',
    'attacker',
    'attack_target',
    'target',
    'destination',
    'player',
    'second',
    'counter_source',
    'action',
    'enchanted',
]


@dataclass(frozen=True)
class _Identity:
    """CEL strings alone cannot distinguish a player from an object."""

    domain: Literal['object', 'player', 'ability', 'participant']


_Object = Annotated[str, _Identity('object')]
_Player = Annotated[str, _Identity('player')]
_Ability = Annotated[str, _Identity('ability')]
_ParticipantId = Annotated[str, _Identity('participant')]
# Constrain only the float branch. Testing an arbitrary integer with
# math.isfinite would first narrow it to a double.
_Characteristic = int | FiniteFloat
_Count = Annotated[int, Field(ge=0)]


type Zone = Literal['battlefield', 'hand', 'library', 'graveyard', 'exile', 'stack']
type TargetingKind = Literal['spell', 'ability']


@cache
def activation_keywords() -> tuple[str, ...]:
    """Load activation IDs lazily because the reviewed rules themselves use guards."""
    from pipeline.transforms.strategy.corpus_rules import keywords, routes, slug
    from pipeline.transforms.strategy.keyword_rules import _numbered_rules

    activations = {slug(term) for term in keywords() if 'ability-activated' in routes()[term]}
    activations.update(
        name for name, rule in _numbered_rules().items() if rule.get('instruction', {}).get('kind') == 'activated'
    )
    return tuple(sorted(activations))


def _activation_keyword(value: str) -> str:
    if value not in activation_keywords():
        raise ValueError('Unknown activation keyword')
    return value


type ActivationKeyword = Annotated[str, AfterValidator(_activation_keyword)]


# These fields describe the subject, even when the Event carries a group.
# A payment member can supply its own state, never the action or another role.
_PER_OBJECT = object()


class _Event(Closed):
    """Flat facts on one occurrence. Only requested fields need evidence."""

    object: Annotated[_Object, _PER_OBJECT]
    source: _Object = Field(description='Original Event source, independent of the checked holder.')
    listener: _Object
    dealer: _Object
    trigger_dealer: _Object = Field(description='Damage dealer on the bound incoming Event.')
    trigger_dealer_controller: _Player = Field(
        description='Specific player controlling the dealer on the incoming damage or prevention, never a side.'
    )
    attachment: _Object
    attacker: _Object
    counter_source: _Object
    damaged: _Object
    recipient: _Object
    second: _Object
    target: _Object
    targeting_source: _Object
    selected_object: _Object
    other: _Object
    # Either a player or a permanent can occupy these roles.
    attached_to: Annotated[_ParticipantId, _PER_OBJECT]
    attack_target: Annotated[_ParticipantId, _PER_OBJECT]
    actor: _Player
    subject_player: _Player = Field(description='Primary participant of a player Event.')
    player: _Player
    caster: _Player
    beneficiary: _Player
    owner: Annotated[_Player, _PER_OBJECT]
    controller: Annotated[_Player, _PER_OBJECT] = Field(description='Controller of the subject scoped by the guard.')
    object_owner: Annotated[_Player, _PER_OBJECT]
    object_controller: Annotated[_Player, _PER_OBJECT]
    object_controller_before_move: Annotated[_Player, _PER_OBJECT]
    source_controller: _Player
    attachment_controller: _Player
    counter_source_controller: _Player
    dealer_controller: _Player
    second_controller: _Player
    targeting_controller: _Player
    selected_controller: _Player
    attack_target_actor: Annotated[_Player, _PER_OBJECT]
    attacked_player: _Player
    attacking_player: _Player
    trigger_destination: _Player = Field(description='Player attacked in the incoming combat.')
    source_ability: _Ability = Field(description='Immediate cause of this Event, including grant and occurrence.')

    ability_kind: str
    attack_target_kind: Annotated[str, _PER_OBJECT]
    cast_origin: str
    choice: str
    combat_role: Annotated[str, _PER_OBJECT]
    counter_kind: Annotated[str, _PER_OBJECT]
    destination: Zone
    kind: Annotated[str, _PER_OBJECT]
    keyword: ActivationKeyword
    mana_symbol: str
    object_name: Annotated[str, _PER_OBJECT]
    origin: Annotated[Zone, _PER_OBJECT]
    shares_creature_type_with: Annotated[str, _PER_OBJECT]
    source_cast_origin: str
    targeting_kind: TargetingKind
    trigger_event: str
    victim_type: str
    zone: Annotated[str, _PER_OBJECT]

    amount: _Count
    attackers_attacking_you: _Count
    cost: _Count
    count: _Count
    counter_count: Annotated[_Count, _PER_OBJECT]
    # The graph's counter threshold accepts only counts with at most twelve digits.
    counters: Annotated[_Count, _PER_OBJECT] = Field(lt=10**12)
    excess_damage: _Count
    lands_controlled: _Count
    luck_counter: Annotated[_Count, _PER_OBJECT]
    mana_spent: _Count
    players_lost: _Count = Field(description='Players who have lost at the supplied check window.')
    unspent_mana: _Count = Field(description='Units in the verified mana pool of the controller.')
    charge_counters: _Count = Field(description='Charge counters on the bound holder.')
    poison_counters: _Count
    rad_counters: _Count
    target_count: _Count
    x: _Count = Field(description='Variable sacrifice payment count. Use action.chosen_x for a choice.')

    another_aura: Annotated[bool, _PER_OBJECT]
    attacking: Annotated[bool, _PER_OBJECT]
    attacking_opponent: Annotated[bool, _PER_OBJECT]
    attacks_alone: Annotated[bool, _PER_OBJECT]
    attacks_you: Annotated[bool, _PER_OBJECT]
    blocked: Annotated[bool, _PER_OBJECT]
    blocking: Annotated[bool, _PER_OBJECT]
    cast: bool
    chosen_type: Annotated[bool, _PER_OBJECT]
    combat: bool
    commander: Annotated[bool, _PER_OBJECT]
    controlled_by_defending_player: Annotated[bool, _PER_OBJECT]
    counterable: Annotated[bool, _PER_OBJECT]
    damaged_this_turn: Annotated[bool, _PER_OBJECT]
    dealer_commander: bool
    declared: bool
    discard_hand: bool
    enchanted: Annotated[bool, _PER_OBJECT]
    entered_this_turn: Annotated[bool, _PER_OBJECT]
    escaped: Annotated[bool, _PER_OBJECT]
    face_up: Annotated[bool, _PER_OBJECT]
    first_in_own_draw_step: bool
    first_draw_in_own_draw_step: bool
    goaded: Annotated[bool, _PER_OBJECT]
    greater_power_or_toughness: Annotated[bool, _PER_OBJECT]
    has_chosen_type: Annotated[bool, _PER_OBJECT]
    has_counter: Annotated[bool, _PER_OBJECT]
    has_counters: Annotated[bool, _PER_OBJECT]
    is_self: Annotated[bool, _PER_OBJECT]
    lower_mana_value: Annotated[bool, _PER_OBJECT]
    lower_power: Annotated[bool, _PER_OBJECT]
    mana_ability: bool
    milled_this_turn: Annotated[bool, _PER_OBJECT]
    modified: Annotated[bool, _PER_OBJECT]
    of_chosen_type: Annotated[bool, _PER_OBJECT]
    priority: bool = Field(description='The controller has priority.')
    if CANONICAL:
        own_turn: bool = Field(description="The active player is the ability's controller.")
        opponent_turn: bool = Field(description="The active player is an opponent of the ability's controller.")
        turn_player: _Player = Field(description='Active player at the supplied check window.')
        prior_triggers: _Count = Field(description='Prior triggers of this ability on this holder this turn.')
    own_main_phase: bool = Field(description="A main phase of the controller's own turn.")
    empty_stack: bool = Field(description='The stack is empty at the check.')
    paid: bool
    played: bool
    redirected: bool
    self: Annotated[bool, _PER_OBJECT]
    shares_creature_type_with_source: Annotated[bool, _PER_OBJECT]
    source_cast: bool
    suspected: Annotated[bool, _PER_OBJECT]
    tapped: Annotated[bool, _PER_OBJECT]
    tapped_for_mana: Annotated[bool, _PER_OBJECT]
    targeting_cast: bool
    targets_self: bool
    this_turn: bool
    token: Annotated[bool, _PER_OBJECT]


OBJECT_FIELDS = frozenset(name for name, field in _Event.model_fields.items() if _PER_OBJECT in field.metadata)


class _History(Closed):
    """Flat observations from the pre-v25 reader, never offered to a current author.

    Earlier answers sometimes reused the same fact name in different
    domains. Preserve its original spelling and require its original type.
    No historical claim can substitute for a verified modern supplier.
    """

    previous_counter_count: _Count
    counters_before: _Count
    counters_after: _Count
    chapter: _Count
    attacking_or_blocking: bool
    attacking_you: bool
    attackers_against_you: _Count
    attackers_at_you: _Count
    creatures_attacking_you: _Count
    attackers_against_defender: _Count
    defender: str
    defending_player: str
    is_defending: bool = Field(validation_alias='defending_player')
    defending_player_has_initiative: bool
    zone_owner: str
    triggered_ability: bool
    monarch: bool
    power_differs_from_base: bool
    cause_kind: str
    cause_controller: str
    excess: _Count
    has_excess: bool = Field(validation_alias='excess')
    has_plus_one_counter: bool
    has_counter: str
    matches_chosen_creature_type: bool
    face_down: bool
    symbol: str
    toughness: _Characteristic
    source_power: _Characteristic
    self_power: _Characteristic
    self_power_minus_one: _Characteristic
    controller_graveyard_size: _Count
    mana_value: str
    sacrifice: _Count
    sacrificed: _Count
    target_1: _Count


class _Participant(Closed):
    """Relationships require a bound occurrence, regardless of snapshot availability."""

    identity: _Object
    controller: _Player
    owner: _Player
    controller_before_move: _Player


class _Snapshot(Closed):
    """Use only the selected card in the requested snapshot."""

    mana_value: _Characteristic = Field(ge=0, validation_alias='cmc')
    power: _Characteristic


class _Actor(Closed):
    identity: _Player


class _Action(Closed):
    chosen_x: _Count = Field(description='Original X chosen for this cast or activation.')
    effective_x: _Count = Field(description='X after the applicable rules on this occurrence.')
    source_ability: _Ability = Field(description='Full identity of the ability being checked.')


class _Announcement(Closed):
    X: _Count = Field(description='Announced X on this action and this cast.')


@dataclass(frozen=True)
class _Leaf:
    kind: cel.Type
    domain: str
    adapter: TypeAdapter


_ROLES = {'candidate': 'object', 'source': 'source', 'listener': 'listener', 'trigger': 'object'}


def _declarations() -> dict[str, _Leaf]:
    """Derive CEL declarations, identity metadata and strict validators from the same fields."""
    groups = {'history': _History, 'event': _Event, 'actor': _Actor, 'action': _Action, 'announcement': _Announcement}
    for role in _ROLES:
        groups[role] = _Participant
        groups[f'{role}.objects'] = groups[f'{role}.resolution'] = _Snapshot
    kinds = {str: (cel.Type.STRING, 'text'), bool: (cel.Type.BOOL, 'bool'), int: (cel.Type.INT, 'int')}
    # Admission checks integer expressions. The program adapts fractional
    # snapshot values for exact ordering before crossing the CEL boundary.
    kinds[_Characteristic] = (cel.Type.INT, 'number')
    kinds[Zone] = (cel.Type.STRING, 'zone')
    kinds[ActivationKeyword] = (cel.Type.STRING, 'activation keyword')
    kinds[TargetingKind] = (cel.Type.STRING, 'targeting kind')
    leaves = {}
    for group, model in groups.items():
        for key, field in model.model_fields.items():
            kind, label = kinds[field.annotation]
            identity = next((m for m in field.metadata if isinstance(m, _Identity)), None)
            leaves[f'{group}.{key}'] = _Leaf(
                kind, identity.domain if identity else label, TypeAdapter(field.rebuild_annotation())
            )
    return leaves


_FIELDS = _declarations()
type ChoiceValues = tuple[str, ...] | Callable[[], tuple[str, ...]]
CHOICES: dict[str, ChoiceValues] = {
    'zone': get_args(Zone.__value__),
    'targeting kind': get_args(TargetingKind.__value__),
    'activation keyword': activation_keywords,
}


def _live(name: str) -> bool:
    return not name.startswith(('history.', 'announcement.')) and not (CANONICAL and name == 'event.charge_counters')


def types(*, replay: bool = False) -> dict[str, cel.Type]:
    """Every CEL variable is a complete dotted leaf. No map accepts undeclared keys."""
    return {name: leaf.kind for name, leaf in _FIELDS.items() if replay or _live(name)}


def domains(*, replay: bool = False) -> dict[str, str]:
    """Return the semantic domain of each declared input for condition admission."""
    return {name: leaf.domain for name, leaf in _FIELDS.items() if replay or _live(name)}


def domain(name: str) -> str | None:
    """Return a nominal identity domain only for fields with a single identity type."""
    leaf = _FIELDS.get(name)
    return leaf.domain if leaf and leaf.domain in ('object', 'player', 'ability') else None


# These two leaves are populated only by a named joint assignment in the graph.
SELECTION_FIELDS = frozenset({'event.selected_object', 'event.selected_controller'})


def guidance() -> str:
    """Group live Guard operands by their CEL domain in declaration order."""
    lines = [
        'Guard.condition reads only supplied evidence. Missing evidence stays unknown.',
        'candidate = Event object, source = checked holder, listener = listener, trigger = incoming object.',
        'Read each snapshot independently. A participant can be a player or an object.',
        'actor.identity is the acting player. Compare identities only within their own domain.',
        'event.source_ability is the immediate cause. action.source_ability identifies the checked ability.',
        'action.chosen_x is the original choice on this cast or activation. event.x counts sacrifices paid.',
        'action.effective_x includes the applicable rules. Use it for X at resolution.',
    ]
    if CANONICAL:
        lines.append('event.keyword identifies the activated rule on ability-activated. Its results do not inherit it.')
        lines.append(
            'Event counter fields concern the recipient. Use event.amount for a placement or debit. '
            'Check the resolving holder in a result requirement.'
        )
    grouped: dict[str, list[str]] = {}
    for name, label in domains().items():
        if name not in SELECTION_FIELDS:
            grouped.setdefault(label, []).append(name)
    for label, names in grouped.items():
        lines.append(f'- Guard ({label}) — ' + ', '.join(names))
        if label in CHOICES:
            values = CHOICES[label]
            allowed = values() if callable(values) else values
            lines.append(f'  Allowed {label} values — ' + ', '.join(allowed))
    return '\n'.join(lines)


def _identity(value: object) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def _transport(text: str) -> str:
    """The native bridge truncates at NUL. Reserve a prefix so literal data cannot collide."""
    if '\0' in text or text.startswith('\ue000') or re.search(r'[\ud800-\udfff]', text):
        return '\ue000' + text.encode('utf-8', 'surrogatepass').hex()
    return text


@cache
def _citation_adapter() -> TypeAdapter[SourceAbilityId]:
    # Event evidence also imports the guard model.
    from pipeline.transforms.strategy.event_evidence import SourceAbilityId

    return TypeAdapter(SourceAbilityId)


def _citation(value: object) -> SourceAbilityId | None:
    """A tuple can compare equal to a citation even with a Boolean occurrence number."""
    from pipeline.transforms.strategy.event_evidence import SourceAbilityId

    if not isinstance(value, SourceAbilityId):
        return None
    try:
        return _citation_adapter().validate_python(value, strict=True)
    except ValidationError:
        return None


def _action_value(context: PredicateContext, path: str) -> int | None:
    from pipeline.transforms.strategy.action_values import ActionValues

    evidence = context.announcement
    if isinstance(evidence, ActionValues):
        if (
            _citation(context.action) != evidence.source
            or context.facts.get(evidence.identity_field) != evidence.identity
            or not evidence.matches_actor(context)
        ):
            return None
        return evidence.effective_x if path == 'effective_x' else evidence.chosen_x
    if path != 'X':
        return None
    if not isinstance(evidence, AnnouncedValue):
        return None
    action = _citation(context.action)
    if action is None or _citation(evidence.source) != action:
        return None
    cast = _identity(evidence.cast_id)
    if cast is None or cast != context.facts.get('cast_id'):
        return None
    if evidence.x is not None and (type(evidence.x) is not int or evidence.x < 0):
        raise ValueError('An announced X must be a nonnegative integer')
    return evidence.x


def _incoming(context: PredicateContext) -> PredicateContext | None:
    trigger = context.trigger
    if trigger and context.action is not None and trigger.action is not None:
        action = _citation(context.action)
        if action is None or _citation(trigger.action) != action:
            return None
    return trigger


@cache
def _player_events() -> frozenset[str]:
    """Use the declared player observations and results without importing the schema at startup."""
    from pipeline.transforms.strategy.ability_events import PlayerEvent, PlayerObservation

    return frozenset((*get_args(PlayerEvent), *get_args(PlayerObservation)))


def _event_value(key: str, context: PredicateContext) -> object:
    """A follow-up cannot supply its own triggering dealer or defender."""
    if key.startswith('trigger_'):
        trigger = _incoming(context)
        if trigger is None:
            return None
        if key == 'trigger_event':
            return trigger.event
        if key == 'trigger_dealer':
            return trigger.facts.get('dealer')
        if key == 'trigger_dealer_controller':
            if trigger.event not in ('damage-dealt', 'combat-damage-dealt', 'damage-prevented'):
                return None
            if not _identity(trigger.facts.get('dealer')):
                return None
            player = _identity(trigger.facts.get('dealer_controller_id'))
            return None if player in ('player', 'opponent') else player
        if trigger.facts.get('attack_target_kind') == 'player':
            target = trigger.facts.get('attack_target')
            if target not in ('player', 'opponent'):
                return target
        return None
    facts = context.event_facts if context.event_facts is not None else context.facts
    if key == 'subject_player':
        hit = context.event in ('combat-damage-dealt', 'damage-dealt', 'damage-prevented')
        player = context.event in _player_events() or (hit and facts.get('victim_type') == 'player')
        return facts.get('object') if player else None
    return facts.get(key)


def _characteristic(key: str, value: object) -> object:
    """Read signed printed power without rounding decimal text through a float."""
    if key == 'power' and isinstance(value, str):
        if not re.fullmatch(r'-?[0-9]+(?:\.[0-9]+)?', value):
            return None
        printed = Decimal(value)
        if printed == printed.to_integral_value():
            return int(printed)
        # A decimal just above a large integer can round down to it as a double.
        fraction = float(printed)
        return fraction if Decimal.from_float(fraction) == printed else None
    if type(value) is float and value.is_integer():
        return int(value)
    return value if type(value) in (int, float) else None


def _read(name: str, context: PredicateContext) -> object:
    role, _, path = name.partition('.')
    if path == 'source_ability':
        source = _citation(context.cause if role == 'event' else context.action)
        return json.dumps(source, ensure_ascii=False) if source else None
    if role == 'history':
        key = _History.model_fields[path].validation_alias or path
        if not isinstance(key, str):
            raise ValueError('Archived facts require a single flat observation field')
        evidence = context.event_facts if context.event_facts is not None else context.facts
        return evidence.get(key)
    if role in ('announcement', 'action'):
        return _action_value(context, path)
    if role == 'event':
        return _event_value(path, context)
    if role == 'actor':
        return context.facts.get('actor')
    bound = _incoming(context) if role == 'trigger' else context
    if bound is None:
        return None
    slot = _ROLES[role]
    identity = _identity(bound.facts.get(slot))
    if identity is None or path == 'identity':
        return identity
    snapshot, dot, key = path.partition('.')
    if not dot:
        # Observation rebinds source to the checked listener. A relationship
        # supplied on the producer cannot move to a different holder with it.
        if (
            slot == 'source'
            and bound.event_facts is not None
            and bound.event_facts.get('source') != identity
            and bound.facts.get('listener') == identity
        ):
            slot = 'listener'
        return bound.facts.get(f'{slot}_{path}')
    objects = bound.objects if snapshot == 'objects' else bound.resolution
    card = objects.get(identity) if objects is not None else None
    if not isinstance(card, Mapping):
        return None
    column = _Snapshot.model_fields[key].validation_alias or key
    return _characteristic(key, card.get(column))


def supply(names: frozenset[str], context: PredicateContext) -> dict[str, str | bool | int | float | bytes]:
    """Validate requested leaves independently. A malformed fact cannot erase its verified siblings."""
    result: dict[str, str | bool | int | float | bytes] = {}
    for name in names:
        if name in COUNTER_KEYS:
            n = balance(context.resolution, context.facts.get('source'), COUNTER_KEYS[name], facts=context.facts)
            if n is not None:
                result[name] = n
            continue
        leaf = _FIELDS.get(name)
        if leaf is None:
            continue
        raw = _read(name, context)
        if raw is None:
            continue
        try:
            value = leaf.adapter.validate_python(raw, strict=True)
        except ValidationError:
            continue
        if isinstance(value, str):
            if not value.strip() or (leaf.domain == 'player' and value == 'either'):
                continue
            value = _transport(value)
        result[name] = value
    return result
