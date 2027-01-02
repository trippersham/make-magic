"""Resolve a reference against earlier, admitted declarations on this route.

A supplier is a particular role, not an Event name. A selection contributes
its own receipt. A move changes the zone of the next use, not the filters
the previous receipt must satisfy.
"""

from dataclasses import dataclass, field
from typing import Any, Literal

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy import ability_participants as p
from pipeline.transforms.strategy.bindings import Guard
from pipeline.transforms.strategy.card_rules import BATTLEFIELD_ENTRY_EVENTS, RESULT_ZONE, Endpoint
from pipeline.transforms.strategy.compiler_diagnostics import RuleViolation
from pipeline.transforms.strategy.fragments import compile_fragment, object_fragment
from pipeline.transforms.strategy.graph_builder import CANONICAL


def _require_token(fields: dict[str, Any]) -> None:
    """Check the actual participant where the endpoint denotes a printed candidate."""
    if fields.get('token') is True:
        fields.pop('token')
        fields['guards'] = [*fields.get('guards', []), Guard(condition='event.token')]


@dataclass(frozen=True)
class Supply:
    kind: str
    fields: dict[str, Any]
    role: str = 'subject'
    mode: str | None = None
    row: int | None = None
    receipt: str | None = None
    event: str | None = None
    selection: bool = False
    # A result alias changes the zone, never the identity of the original selection.
    selected_by: tuple[str, ...] = ()
    single_target: bool = False
    single_selection: bool = False
    at_most_one: bool = False
    ordered_library: bool = False
    # Bounds alone cannot distinguish a required choice if possible from an optional one.
    object_slot: p.NamedParticipant | None = None

    def transferred(self, event: str) -> dict[str, Any]:
        """Check the previous object through its receipt before assigning a new controller."""
        if not self.receipt or self.selection:
            fields = self.fields.copy()
            if self.selection and event not in ('ability-granted', 'permanent-sacrificed'):
                _require_token(fields)
            # Destination is a constraint on the operation, never on selecting the card.
            implied = RESULT_ZONE.get(event)
            if implied and fields.get('destination') not in (None, implied):
                raise ValueError('The selected destination contradicts the operation')
            # Keep explicit destinations on ports which can express them.
            if event == 'card-put-into-hand':
                if fields.get('origin') != 'library' or not self.selection:
                    raise ValueError('A hand transfer must identify the selected library card')
                fields['destination'] = implied
            elif CANONICAL and event == 'discard' and fields.get('origin') == 'hand':
                # The operation supplies the ordinary destination. Replacements
                # still apply to the pending discard before anything observes it.
                fields['destination'] = implied
            elif event == 'card-revealed' or (implied and event not in ('discard', 'permanent-returned')):
                fields.pop('destination', None)
            return fields
        if self.kind == 'player':
            # A later operation can select the same player. Their earlier
            # restrictions are checked on that result's own receipt.
            return {'subject': 'player', 'actor': self.fields['actor'], 'fragment': ''}
        origin = RESULT_ZONE.get(self.event or '') or self.fields.get('destination') or self.fields.get('origin')
        if self.event == 'search-library':
            if self.fields.get('destination') == 'battlefield' and event not in (
                *BATTLEFIELD_ENTRY_EVENTS,
                'card-revealed',
            ):
                raise ValueError('Use the found card on its declared battlefield route')
            if self.fields.get('destination') == 'exile' and event != 'card-exiled':
                raise ValueError('Only the exile can move this found card')
            if self.fields.get('destination') == 'hand' and event in BATTLEFIELD_ENTRY_EVENTS:
                raise ValueError('A transfer to hand does not place the found card')
            origin = 'library'
        if event == 'card-put-into-hand':
            if origin != 'library' or self.fields.get('destination') not in (None, 'hand'):
                raise ValueError('A hand transfer needs the same card still in its library')
            return {
                'subject': 'deck',
                'actor': self.fields['actor'],
                'fragment': '',
                'origin': origin,
                'destination': 'hand',
                'token': False,
            }
        if event == 'recursion-from-graveyard' and origin != 'graveyard':
            raise ValueError('Return requires a graveyard supplier')
        # CR 110.2. For a direct placement the searcher puts the found
        # card onto the battlefield. The receipt still selects it in the library.
        placement = self.role == 'found' and event in BATTLEFIELD_ENTRY_EVENTS
        # A named entry of the holder still denotes the holder on the
        # battlefield. Retain its receipt as well as that identity.
        self_entry = (
            self.event in (*BATTLEFIELD_ENTRY_EVENTS, 'creature-copied') and self.fields.get('subject') == 'self'
        )
        fields = {
            'subject': 'self' if self_entry else 'deck',
            'actor': self.fields['actor'] if origin == 'battlefield' or placement else 'either',
            'fragment': '',
            'origin': origin,
            'token': True if self.event == 'token-created' else None,
        }
        if CANONICAL and event == 'permanent-attached':
            # The receipt selects the bearer. Check token status on that occurrence.
            _require_token(fields)
        return fields


_DAMAGE = {'combat-damage-dealt', 'damage-dealt', 'damage-prevented'}


def _controlled_by_attack_destination(slot: p.Declaration | p.Participant) -> bool:
    """Only a required battlefield target can constrain the whole attack route."""
    if isinstance(slot, p.NamedParticipant):
        from pipeline.transforms.strategy.ability_selection import slot_bounds

        minimum, _ = slot_bounds(slot)
        if len(slot.options) != 1 or not isinstance(slot.options[0], p.Object) or not minimum or slot.mode:
            return False
        obj = slot.options[0]
        return (
            obj.zone == 'battlefield'
            and isinstance(obj.controller, p.Ref)
            and obj.controller.origin == 'trigger'
            and obj.controller.role == 'destination'
            and not obj.controller.via
        )
    return (
        isinstance(slot, p.ObjectSelection)
        and slot.zone == 'battlefield'
        and slot.minimum > 0
        and not slot.mode
        and isinstance(slot.controller, p.Ref)
        and slot.controller.origin == 'trigger'
        and slot.controller.role == 'destination'
        and not slot.controller.via
    )


def _participant_guard(guard: Guard, slot: str, authored: str, resolved: str) -> Guard:
    """Rename the role and its local fact together, leaving other participants alone."""
    facts = guard.requirements.copy()
    if authored in facts:
        value = facts.pop(authored)
        if resolved in facts and facts[resolved] != value:
            raise ValueError(f'A participant cannot have conflicting restrictions on {resolved}')
        facts[resolved] = value
    return guard.renamed({authored: resolved}).model_copy(update={'slot': slot})


def _attack_destination(guard: Guard) -> Guard:
    """A defender's kind, side and identity are three independent facts."""
    if guard.slot != 'destination':
        return guard
    bound = _participant_guard(guard, 'attack_target', 'kind', 'attack_target_kind')
    if bound.requirements.get('player') in ('you', 'opponent'):
        return _participant_guard(bound, 'attack_target', 'player', 'attack_target_actor')
    return bound


def _player_recipient(guard: Guard) -> bool:
    """Only the recipient's own player kind can stand in for the victim type."""
    return guard.same_constraints(Guard.equals('kind', 'player', slot='recipient'))


def _damage_guard(guard: Guard) -> Guard:
    """Keep the action's source distinct from the object dealing damage."""
    if guard.slot == 'source':
        return _participant_guard(guard, 'dealer', 'source_controller', 'dealer_controller')
    if _player_recipient(guard):
        return _participant_guard(guard, 'object', 'kind', 'victim_type')
    return guard


def _damage_source(port: Endpoint, *, attached: bool) -> Endpoint:
    """Route a damage predicate through its recipient while binding the actual dealer.

    The action may instruct a different permanent to deal the damage. Its
    source ID and controller cannot substitute for those of the dealer.
    """
    others = [g for g in port.guards if g.slot != 'source']
    player = len(others) == 1 and _player_recipient(others[0])
    if (
        port.subject not in ('self', 'any')
        or port.token is not None
        or port.origin
        or port.ordinal
        or port.amount is not None
        or (not player and (others or not attached))
    ):
        raise ValueError('Damage source needs a separate player recipient and an assignable dealer')
    tests = [] if port.actor == 'either' else [f'event.dealer_controller == "{port.actor}"']
    if attached:
        tests.append('event.attached_to == event.dealer')
    if port.subject == 'self':
        tests.append('event.dealer == event.listener')
    guards = [
        Guard(slot='dealer', fragment=port.fragment, snapshot=port.snapshot, condition=' && '.join(tests) or None)
    ]
    # Keep the recipient before source restrictions in published evidence,
    # regardless of the order in which the author supplied the two roles.
    if player:
        guards.append(_damage_guard(others[0]))
    guards.extend(_damage_guard(g) for g in port.guards if g.slot == 'source')
    return Endpoint(event=port.event, actor='either', subject='player' if player else 'any', fragment='', guards=guards)


def _copy_predicate(port: Endpoint, ability: ac.Ability) -> None:
    """CR 707.10. Copied types agree. Identity, targeting and control can differ."""
    if (
        not isinstance(ability, ac.TriggeredAbility)
        or port.subject != 'any'
        or port.actor != 'you'
        or port.origin
        or port.token is not None
        or port.ordinal
        or port.guards
        or port.snapshot != 'objects'
        or not any(
            isinstance(other, ac.Trigger)
            and not other.same_as
            and other.match.event == 'spell-cast'
            and other.match.as_endpoint() == port.model_copy(update={'event': 'spell-cast'})
            for other in ability.triggers
        )
    ):
        raise ValueError('Copy and original require distinct assignments beyond a shared cast predicate')


def qualified_trigger(
    entry: ac.Trigger | ac.Step | None, ability: ac.Ability, *, token_definition: bool = False
) -> Endpoint | None:
    """Apply only restrictions carried by this input or its dependent selections."""
    if not isinstance(entry, ac.Trigger):
        return None
    damage = entry.match.event in _DAMAGE
    port = entry.match.as_endpoint()
    ref = entry.same_as
    attached = ref is not None and ref.via in ('equipped', 'enchanted')
    if ref and attached:
        # The attached object is a participant of this input, not a result
        # exported by an earlier action. Preserve the original Event filters.
        if (
            ref.origin != 'self'
            or ref.role not in (None, 'subject')
            or not isinstance(ability, ac.TriggeredAbility)
            or ability.created_by
            or port.subject not in ('any', 'other', 'deck')
            or entry.role not in (('source', 'recipient') if damage else (None, 'subject'))
        ):
            roles = 'source or recipient' if damage else 'null or subject'
            creator = ability.created_by if isinstance(ability, ac.TriggeredAbility) else None
            raise RuleViolation(
                'Attachment needs an identifiable object on this trigger',
                code='attachment-participant',
                expected=(
                    'An equipped or enchanted trigger needs kind=triggered, created_by=null, '
                    'same_as.from=self, same_as.role=null or subject, match.subject=any, other or deck '
                    f'and role={roles}. A player-only event cannot identify the attached object.'
                ),
                observed=(
                    f'kind={ability.kind}, created_by.from={creator.origin if creator else None!r}, '
                    f'match.event={port.event!r}, match.subject={port.subject!r}, role={entry.role!r}, '
                    f'same_as={ref.model_dump_json(by_alias=True)}'
                ),
            )
        if entry.role != 'source':
            port = Endpoint.model_validate(
                {**port.model_dump(), 'guards': [*port.guards, Guard(condition='event.attached_to == event.object')]}
            )
    if entry.role in ('source', 'copy', 'original'):
        if (entry.same_as and not attached) or not isinstance(ability, ac.TriggeredAbility) or ability.created_by:
            creator = ability.created_by if isinstance(ability, ac.TriggeredAbility) else None
            raise RuleViolation(
                'A secondary participant needs an independent creator assignment',
                code='secondary-participant',
                expected=(
                    'A source, copy or original role requires kind=triggered and created_by=null. '
                    'It needs same_as=null except for a verified equipped or enchanted damage source.'
                ),
                observed=(
                    f'kind={ability.kind}, match.event={port.event!r}, role={entry.role!r}, '
                    f'created_by.from={creator.origin if creator else None!r}, '
                    f'same_as={ref.model_dump(by_alias=True) if ref else None!r}'
                ),
            )
        if entry.role == 'source':
            return _damage_source(port.for_trigger_holder(dealer=True), attached=attached)
        _copy_predicate(port, ability)
    elif entry.role == 'collection':
        if not isinstance(ability, ac.TriggeredAbility) or ability.created_by:
            raise ValueError('A collection requires an independent triggered ability')
    elif entry.role in ('blocker', 'placer'):
        # Neither the blocked attacker nor the counter holder identifies this participant.
        raise ValueError(f'No independent {entry.role} witness for {port.event}')
    elif entry.role not in (None, 'subject', 'target', 'exploiter', 'recipient'):
        raise ValueError(f'No executable participant for {entry.role} on {port.event}')
    # The observed objects for targeting and exploit are the target and the exploiter.

    # A token definition has no maker yet. Delayed and linked triggers
    # inherit their participants from the creating action or earlier result.
    if (
        isinstance(ability, ac.TriggeredAbility)
        and not token_definition
        and not ability.created_by
        and not entry.same_as
    ):
        port = port.for_trigger_holder()
    if port.event in ('creature-attacks', 'creature-unblocked', 'player-is-attacked') and any(
        g.slot == 'destination' for g in port.guards
    ):
        # Bind the attacked participant before adding any restrictions from dependent selections.
        guards = [_attack_destination(g) for g in port.guards]
        port = Endpoint.model_validate({**port.model_dump(), 'guards': guards})
    if damage or port.event == 'player-takes-combat-damage':
        # A third party can cause another object to deal damage. The graph
        # reserves source for that third party and dealer for the object.
        guards = [_damage_guard(g) for g in port.guards]
    elif port.event == 'became-target' and any(g.slot == 'target' for g in port.guards):
        # The selecting action and the targeted object have independent controllers.
        guards = [
            _participant_guard(g, 'object', 'controller', 'object_controller') if g.slot == 'target' else g
            for g in port.guards
        ]
    elif (
        port.event == 'creature-attacks'
        and port.actor == 'you'
        and isinstance(ability, ac.TriggeredAbility)
        and any(_controlled_by_attack_destination(slot) for slot in ability.targets)
    ):
        # CR 508.1b. A destination that controls a permanent must itself be
        # a player. Defending a planeswalker or battle does not qualify.
        # A side-only observation can establish eligibility, never a seat.
        guards = [
            *port.guards,
            Guard(
                condition='event.attack_target_kind == "player"',
                any_of=[
                    [Guard(condition='event.attack_target_actor == "opponent"')],
                    [Guard(condition='event.attack_target == "opponent"')],
                ],
            ),
        ]
    else:
        return port
    return Endpoint.model_validate({**port.model_dump(), 'guards': guards})


def participant(
    value: p.Participant | p.ObjectSelection | p.PlayerSelection | p.SpellSelection | p.AbilitySelection,
    *,
    trigger: Endpoint | None = None,
    declaration: p.Declaration | None = None,
    scope: 'Scope | None' = None,
) -> Supply:
    """Map a selector without confusing the actor with the targeting action's controller."""
    guards = [g.as_guard() for g in value.guards]
    single = isinstance(value, (p.ObjectSelection, p.PlayerSelection)) and value.minimum == value.maximum == 1
    if isinstance(value, (p.Player, p.PlayerSelection)):
        return Supply(
            'player',
            {'subject': 'player', 'actor': value.player, 'fragment': '', 'guards': guards},
            single_target=single,
        )
    fragment = object_fragment(value.fragment) if isinstance(value, (p.Object, p.ObjectSelection)) else value.fragment
    compile_fragment(fragment)
    controller = value.controller
    if isinstance(controller, p.Ref):
        if (
            _controlled_by_attack_destination(declaration if declaration is not None else value)
            and trigger
            and trigger.event == 'creature-attacks'
            and trigger.actor == 'you'
        ):
            controller = 'opponent'
            guards.append(Guard(condition='event.object_controller == event.attack_target'))
        elif (
            isinstance(declaration, p.NamedParticipant)
            and scope
            and isinstance(controller.origin, str)
            and controller.role in (None, 'subject')
            and not controller.via
        ):
            name = controller.origin
            suppliers = scope.names.get(name, [])
            if len(suppliers) != 1:
                raise ValueError('A referenced controller requires an earlier player declaration')
            player = suppliers[0]
            if not player.selection or player.kind != 'player' or player.mode not in (None, declaration.mode):
                raise ValueError('A referenced controller needs a player selection in scope')
            # Preserve a dependent controller even when the side is known.
            # An isolated traversal cannot choose which opponent was selected.
            guards.append(Guard(selection=name, condition='event.object_controller == event.selected_controller'))
            controller = player.fields['actor']
        else:
            raise ValueError('A controller reference needs a separate player assignment')
    fields: dict[str, Any] = {
        'subject': 'deck',
        'actor': controller or 'either',
        'fragment': fragment,
        'guards': guards,
    }
    if isinstance(value, (p.Object, p.ObjectSelection)):
        fields.update(origin=value.zone, destination=value.destination, token=value.token, snapshot=value.snapshot)
    elif isinstance(value, (p.Spell, p.SpellSelection)):
        fields.update(origin=value.zone)
    slot = declaration if isinstance(declaration, p.NamedParticipant) and isinstance(value, p.Object) else None
    return Supply(value.kind, fields, single_target=single, object_slot=slot)


def selector(supply: Supply) -> Endpoint:
    """The object controller constrains the chosen object. The actor makes the selection."""
    fields = supply.fields.copy()
    fields.pop('destination', None)
    _require_token(fields)
    guards = list(fields.get('guards', []))
    if fields['actor'] != 'either':
        guards.append(Guard.equals('object_controller', fields['actor']))
    fields.update(actor='you', guards=guards)
    return Endpoint(event='became-target', **fields)


def player_group(ability: ac.Ability, effect: ev.Effect) -> p.Player | None:
    """Identify the player domain of this result, independently of other results on the action."""
    if not isinstance(ability, ac.Selecting):
        return None
    if isinstance(effect, ev.TokenResult) and isinstance(effect.subject, p.LinkedToken):
        ref = effect.subject.controller
    elif isinstance(effect, ev.CountedResult) and isinstance(effect.subject, p.Ref):
        ref = effect.subject
    else:
        return None
    if ref.via or ref.role not in (None, 'subject') or not isinstance(ref.origin, str):
        return None
    for slot in ability.targets:
        if (
            isinstance(slot, p.NamedParticipant)
            and slot.id == ref.origin
            and isinstance(slot.eligible, p.Player)
            and slot.count.kind == 'each'
            and not (slot.targeting or slot.distinct_from or slot.group_by)
        ):
            return slot.eligible
    return None


class PlayerLink(p.Closed):
    """A player derived from a witnessed object, distinct from the object of this result."""

    role: Literal['controller', 'owner', 'controller-before-move']
    selectors: tuple[str, ...]
    moved: bool
    # A named result can impose additional eligibility on the selected object.
    results: tuple[str, ...] = ()


def _entry_owner(trigger: Endpoint) -> Supply | None:
    """Use a literal owner of the entering object. Its controller can be different."""
    # A card entering its graveyard from anywhere belongs to that
    # graveyard's owner (CR 400.3), even after an opponent controlled it.
    if (
        trigger.event == 'card-enters-graveyard'
        and trigger.subject == 'self'
        and trigger.origin is None
        and trigger.actor != 'either'
    ):
        return Supply('player', {'subject': 'player', 'actor': trigger.actor, 'fragment': ''})
    if trigger.event not in BATTLEFIELD_ENTRY_EVENTS or trigger.subject not in ('any', 'other', 'deck'):
        return None
    owners = [
        (g, side) for g in trigger.guards for key, side in g.requirements.items() if key in ('owner', 'object_owner')
    ]
    if len(owners) != 1:
        return None
    guard, side = owners[0]
    if guard.slot != 'object' or guard.snapshot != 'objects' or side not in ('you', 'opponent'):
        return None
    return Supply('player', {'subject': 'player', 'actor': side, 'fragment': ''})


@dataclass
class Scope:
    """Mode and roll ownership are checked on every use, including auxiliary roles."""

    names: dict[str, list[Supply]] = field(default_factory=dict)
    mode: str | None = None
    row: int | None = None
    entry_owner: Supply | None = None
    # A receipt retains the move's zones but the original selector owns
    # the filters. Keep that input local to the route which declared it.
    spell_inputs: dict[str, Supply] = field(default_factory=dict)
    # A verified enchant transition retains its original selection until the move.
    initial_enchant: Supply | None = None
    # Narrow suggestions only. A visible but ineligible name still needs its own scope error.
    after_receipts: frozenset[str] | None = None

    def put(self, name: str, values: list[Supply]) -> None:
        if name in self.names:
            raise ValueError(f'Duplicate declaration {name}')
        self.names[name] = values

    def mixed_damage(self, name: str, *, selection: bool = False) -> list[Supply]:
        """Only split a player/permanent choice or the two receipts of its named hit."""
        options = self.names.get(name, [])
        if len(options) != 2 or {s.kind for s in options} != {'object', 'player'}:
            return []
        if selection:
            return options if all(s.selection for s in options) else []
        if not all(s.event == 'damage-dealt' and s.role == 'recipient' and s.receipt for s in options):
            return []
        return options

    def publish_result(self, name: str, supply: Supply, exports: dict[str, list[Supply]]) -> None:
        """Collect the admitted arms of one name checked before splitting the assignment."""
        supplies = self.names.setdefault(name, [])
        supplies.append(supply)
        if not supply.mode and not supply.row:
            exports[name] = supplies

    def resolve(self, value: p.Ref | p.Participant, kinds: set[str]) -> list[Supply]:
        if not isinstance(value, p.Ref):
            values = [participant(value)]
        else:
            values = []
            for name in [value.origin] if isinstance(value.origin, str) else value.origin:
                options = self.names.get(name)
                requested = value.role or 'subject'
                if not options:
                    candidates = sorted(
                        key
                        for key, supplies in self.names.items()
                        if any(
                            s.kind in kinds
                            and (s.role == requested or (requested == 'action' and s.receipt and not s.selection))
                            and (
                                self.after_receipts is None
                                or (s.receipt in self.after_receipts and s.event and not s.selection)
                            )
                            and s.mode in (None, self.mode)
                            and s.row in (None, self.row)
                            for s in supplies
                        )
                    )
                    raise RuleViolation(
                        f'Unavailable earlier reference {name}',
                        code='reference-unavailable',
                        expected=(
                            'Each from must name an earlier admitted participant or result_id on this route. '
                            'A rejected result cannot supply a reference.'
                        ),
                        observed=(
                            f'from={name!r} has no supply. Lookup role={requested!r}, kinds={sorted(kinds)}, '
                            f'candidate names={candidates!r}'
                        ),
                    )
                options = [option for option in options if option.role == requested]
                if not options:
                    roles = sorted({s.role for s in self.names[name]})
                    raise RuleViolation(
                        f'Reference needs an admitted {requested} role on {name}',
                        code='reference-role',
                        expected=f'For from={name!r}, role must be in {roles}. A null role means subject.',
                        observed=f'from={name!r}, effective role={requested!r}, admitted roles={roles}',
                    )
                for option in options:
                    if (option.mode and option.mode != self.mode) or (option.row and option.row != self.row):
                        raise RuleViolation(
                            'Reference crosses modes or roll outcomes',
                            code='reference-scope',
                            expected='A scoped from must stay in its declaring mode and roll outcome line.',
                            observed=(
                                f'from={name!r} declared mode={option.mode!r}, roll line={option.row!r}. '
                                f'Use has mode={self.mode!r}, roll line={self.row!r}'
                            ),
                        )
                    if (value.role or 'subject') != option.role:
                        raise RuleViolation(
                            f'Reference needs role {option.role} on {name}',
                            code='reference-role',
                            expected=f'For from={name!r}, role must be {option.role!r}.',
                            observed=f'from={name!r}, effective role={requested!r}',
                        )
                    if value.origin == 'trigger' and value.via == 'owner' and self.entry_owner and kinds == {'player'}:
                        values.append(self.entry_owner)
                        continue
                    if value.via:
                        if name != 'self' or value.via not in ('enchanted', 'equipped'):
                            raise RuleViolation(
                                f'Unsupported relationship {value.via} on {name}',
                                code='reference-relationship',
                                expected=(
                                    'Use via=null for a direct reference. Attachments require from=self and '
                                    'via=enchanted or equipped. via=owner needs a trigger owner and a player slot.'
                                ),
                                observed=(
                                    f'from={name!r}, via={value.via!r}, kinds={sorted(kinds)}, '
                                    f'trigger owner available={self.entry_owner is not None}'
                                ),
                            )
                        if value.via == 'enchanted' and self.initial_enchant is not None:
                            fields = self.initial_enchant.fields.copy()
                            fields['guards'] = [
                                *fields.get('guards', []),
                                Guard(condition='event.attached_to == event.object'),
                            ]
                            values.append(Supply('object', fields))
                            continue
                        option = Supply(
                            'object',
                            {
                                'subject': 'deck',
                                'actor': 'either',
                                'fragment': '',
                                'origin': 'battlefield',
                                'guards': [Guard(condition='event.attached_to == event.object')],
                            },
                        )
                    values.append(option)
        if any(v.kind not in kinds for v in values):
            raise RuleViolation(
                'Reference cannot supply the required participant kind',
                code='reference-kind',
                expected=f'Every participant supplied to this field must have kind in {sorted(kinds)}.',
                observed=f'from={getattr(value, "origin", None)!r}, supplied kinds={sorted({v.kind for v in values})}',
            )
        return values

    def attack_destination(self, ref: p.Ref, event: str) -> None:
        """Only the attacked player's role on this route can supply that same opponent."""
        incoming = self.names.get('trigger', [])
        if (
            ref.origin != 'trigger'
            or ref.role != 'destination'
            or ref.via
            or len(incoming) != 1
            or incoming[0].event != event
            or incoming[0].fields['actor'] != 'you'
            or incoming[0].fields['subject'] != 'self'
        ):
            raise ValueError(f'Expected the destination of your {event} trigger')

    def damage_source(self, ref: p.Ref) -> bool:
        """Only a damage trigger can supply this secondary object."""
        if ref.origin != 'trigger' or ref.role != 'source' or ref.via:
            return False
        options = self.names.get('trigger', [])
        return len(options) == 1 and options[0].event in _DAMAGE and options[0].role == 'recipient'

    def damage_controller(self, ref: p.Ref) -> bool:
        """A hit supplies its own dealer. A selected object is a different witness."""
        return ref.via == 'controller' and self.damage_source(ref.model_copy(update={'via': None}))

    def _selected(self, ref: p.Ref, *, player_link: bool) -> tuple[list[Supply], tuple[str, ...]]:
        """Keep the named result alongside the original selecting ports for each alternative."""
        origins = self.resolve(ref.model_copy(update={'via': None}) if player_link else ref, {'object'})
        if not origins or any(not obj.selected_by for obj in origins):
            raise RuleViolation(
                'No selection witness for referenced object',
                code='selection-witness',
                expected='Each from must identify a selected object or an earlier result that retains its selection.',
                observed=(
                    f'from={ref.origin!r}, role={ref.role!r}, via={ref.via!r}, '
                    f'selection counts per object={[len(obj.selected_by) for obj in origins]!r}'
                ),
            )
        return origins, tuple(dict.fromkeys(key for obj in origins for key in obj.selected_by))

    def selectors(self, ref: p.Ref, *, player_link: bool = False) -> tuple[str, ...]:
        """Return the original selecting ports for each alternative, with mode and row checks."""
        return self._selected(ref, player_link=player_link)[1]

    def project_group(self, ability: ac.Ability, effect: ev.Effect) -> ev.Effect:
        """Bind a side for each selected player. The declaration retains the membership test.

        A creation selects a new object. Only its controller comes from the
        group. Applying a player guard to that object would test the token.
        """
        group = player_group(ability, effect)
        if group is None:
            return effect
        if isinstance(effect, ev.TokenResult) and isinstance(effect.subject, p.LinkedToken):
            player = self.single(effect.subject.controller, {'player'})
            if not player.selection:
                raise ValueError('A token creator needs an admitted player selection')
            obj = p.Object.model_validate({**effect.subject.model_dump(), 'controller': player.fields['actor']})
            return effect.model_copy(update={'subject': obj})
        if isinstance(effect, ev.CountedResult) and group.guards:
            player = self.single(effect.subject, {'player'})
            if not player.selection:
                raise ValueError('A group reward needs an admitted player selection')
            # The attack relation is evaluated on the group witness. An
            # unresolved test has no witness and must also gate the result.
            missing = [g for g in group.guards if isinstance(g, p.UnresolvedGuard)]
            return effect.model_copy(update={'subject': group.model_copy(update={'guards': missing})})
        return effect

    def player_link(self, effect: ev.Effect, moved: set[str]) -> PlayerLink | None:
        """Project the same selected participant for a player Event or a creation route."""
        if isinstance(effect, ev.TokenResult) and isinstance(effect.subject, p.LinkedToken):
            ref = effect.subject.controller
        elif isinstance(effect, (ev.DamageResult, ev.AttachmentResult)):
            ref = effect.recipient
        elif isinstance(
            effect,
            (ev.PlayerResult, ev.CountedResult, ev.VoteResult, ev.PlacementResult, ev.GrantResult, ev.SearchResult),
        ):
            ref = effect.subject
        else:
            return None
        if not isinstance(ref, p.Ref) or ref.via not in ('controller', 'owner', 'controller-before-move'):
            return None
        if (
            ref.origin == 'trigger'
            and ref.via == 'owner'
            and self.entry_owner
            and (
                (isinstance(effect, ev.CountedResult) and not ev.is_power(effect.quantity))
                or (isinstance(effect, ev.PlayerResult) and effect.event == 'library-shuffled')
            )
        ):
            # The trigger checks ownership on the incoming permanent. There
            # is no target receipt and the player is not that permanent.
            return None
        if isinstance(effect, ev.DamageResult) and self.damage_controller(ref):
            return None
        origins, selectors = self._selected(ref, player_link=True)
        removed = [key in moved for key in selectors]
        if any(removed) != all(removed) or (ref.via == 'controller-before-move' and not all(removed)):
            raise ValueError('Missing or ambiguous participant before a move')
        if (
            isinstance(effect, ev.CountedResult)
            and ev.is_power(effect.quantity)
            and self.selectors(effect.quantity.origin) != selectors
        ):
            raise ValueError('Power and player require the same selected object')
        results = (
            tuple(obj.receipt for obj in origins if obj.receipt) if any(not obj.selection for obj in origins) else ()
        )
        return PlayerLink(role=ref.via, selectors=selectors, moved=all(removed), results=results)

    def linked_player(self, link: PlayerLink) -> p.Player:
        """Expose a fixed side only if every original selection proves it.

        Traversal still verifies the exact object. Control never establishes ownership.
        """
        if link.role == 'controller-before-move':
            sides = {
                s.receipt: s.fields['actor']
                for choices in self.names.values()
                for s in choices
                if s.selection and s.receipt in link.selectors and s.fields.get('origin') == 'battlefield'
            }
            if len(sides) == len(link.selectors) and len(set(sides.values())) == 1:
                return p.Player(kind='player', player=next(iter(sides.values())), guards=[])
        return p.Player(kind='player', player='either', guards=[])

    def single(self, value: p.Ref | p.Participant, kinds: set[str]) -> Supply:
        values = self.resolve(value, kinds)
        if len(values) != 1:
            raise ValueError('Multiple participants cannot fill this single role')
        return values[0]


def route_scope(exported: dict[str, list[Supply]], kind: str, trigger: Endpoint | None) -> Scope:
    scope = Scope(dict(exported))
    scope.put('self', [Supply('object', {'subject': 'self', 'actor': 'you', 'fragment': ''})])
    scope.put('you', [Supply('player', {'subject': 'player', 'actor': 'you', 'fragment': ''})])
    if kind != 'static':
        scope.put(
            'action',
            [Supply('spell' if kind == 'spell' else 'ability', {'subject': 'self', 'actor': 'you', 'fragment': ''})],
        )
    if trigger:
        scope.entry_owner = _entry_owner(trigger)
        player = trigger.subject == 'player'
        subject = 'player' if player else 'self' if trigger.subject == 'self' else 'deck'
        participant_kind = (
            'player'
            if player
            else 'spell'
            if trigger.event in ('spell-cast', 'spell-copied', 'spell-on-stack')
            else 'object'
        )
        # As on a named damage result, a use must identify the recipient.
        # A generic reference could mean either the dealer or the victim.
        role = 'recipient' if trigger.event in _DAMAGE else 'subject'
        fields = {'subject': subject, 'actor': trigger.actor, 'fragment': ''}
        scope.put('trigger', [Supply(participant_kind, fields, role=role, event=trigger.event)])
    return scope
