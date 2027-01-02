"""Project typed target slots without lending one mode another mode's evidence."""

import re
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy import ability_participants as p
from pipeline.transforms.strategy.ability_resolution import _DAMAGE, Scope, Supply
from pipeline.transforms.strategy.bindings import Guard
from pipeline.transforms.strategy.card_rules import Branch
from pipeline.transforms.strategy.compiler_diagnostics import RuleViolation
from pipeline.transforms.strategy.fragments import compile_fragment, object_fragment
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.participant_assignments import (
    AssignmentResult as AssignmentResult,
)
from pipeline.transforms.strategy.participant_assignments import (
    CandidatePool as CandidatePool,
)
from pipeline.transforms.strategy.participant_assignments import (
    Member as Member,
)
from pipeline.transforms.strategy.participant_assignments import (
    evaluate_participants as evaluate_participants,
)
from pipeline.transforms.strategy.player_bindings import attack_destination_guard
from pipeline.transforms.strategy.typed_guards import OBJECT_FIELDS


def population_test(effect: ev.Effect) -> ev.Test | None:
    """A result may test the size of one entire selection instead of scaling by it."""
    if not CANONICAL or not isinstance(effect, (ev.StatChangeResult, ev.TokenResult)) or len(effect.check) != 1:
        return None
    if isinstance(effect, ev.StatChangeResult):
        if (
            effect.delta.per
            or not isinstance(effect.subject, p.Ref)
            or effect.subject.origin != 'self'
            or effect.subject.via
        ):
            return None
    elif not isinstance(effect.quantity, int):
        return None
    test = effect.check[0]
    ref, guard = test.participant, test.guard.as_guard()
    if ref.via or ref.role or ref.origin == 'trigger' or not isinstance(ref.origin, str):
        return None
    if guard.fragment or guard.slot != 'object' or guard.snapshot != 'resolution':
        return None
    program = guard.program
    if program and program.names == {'event.count'}:
        return test
    return None


def collection(effect: ev.Effect) -> str | None:
    """Name the local exhaustive selection supplying a quantity or result condition."""
    if isinstance(effect, ev.EntryResult) and isinstance(effect.tapped, ev.TappedWhen):
        return effect.tapped.origin
    if test := population_test(effect):
        return str(test.participant.origin)
    if isinstance(effect, ev.StatChangeResult) and effect.delta.per:
        return effect.delta.per.origin
    if isinstance(effect, (ev.TokenResult, ev.ManaResult, ev.CountedResult)) and ev.is_population(effect.quantity):
        return effect.quantity.origin
    return None


def shuffle_groups(action: ac.Ability, effect: ev.ShuffleInto) -> None:
    """CR 400.3 and 701.24d. Each player shuffles their own sets, even when all are empty."""
    if not isinstance(action, ac.Selecting) or not isinstance(effect.subject, p.Ref):
        raise ValueError('Name the players shuffling their libraries')
    slots = {slot.id: slot for slot in action.targets}
    ref = effect.subject
    player = slots.get(ref.origin) if isinstance(ref.origin, str) else None
    if (
        ref.via
        or ref.role not in (None, 'subject')
        or not isinstance(player, p.NamedParticipant)
        or not isinstance(player.eligible, p.Player)
        or player.count.kind != 'each'
        or player.targeting
        or player.group_by
        or player.mode not in (None, effect.mode)
        or len(set(effect.groups)) != len(effect.groups)
    ):
        raise ValueError('A shuffle needs one player group and distinct sets')
    for name in effect.groups:
        slot = slots.get(name)
        if not (
            isinstance(slot, p.NamedParticipant)
            and slot.group_by == 'owner'
            and slot.count.kind == 'each'
            and not slot.targeting
            and slot.mode in (None, effect.mode)
            and isinstance(slot.eligible, p.Object)
            and slot.eligible.destination == 'library'
            and slot.eligible.zone in ('hand', 'graveyard')
            and slot.eligible.snapshot == 'resolution'
        ):
            raise ValueError('Name each set of cards shuffled by owner')


def _population_domain(obj: p.EligibleObject, action: ac.Ability) -> bool:
    """Check available inputs, leaving the membership predicate to CEL.

    An exhaustive selection has no pending result, sibling assignments or
    announcement. Each candidate supplies its own facts at the requested
    snapshot. A graveyard card has an owner but no battlefield controller.
    """
    if not CANONICAL or obj.snapshot == 'objects':
        return (
            obj.zone == 'battlefield'
            and obj.controller == 'you'
            and (obj.snapshot == 'resolution' or isinstance(action, ac.StaticSelection))
        )
    if obj.zone == 'graveyard':
        if obj.controller not in (None, 'either') or obj.token is not False:
            return False
    elif obj.zone != 'battlefield' or isinstance(obj.controller, p.Ref):
        return False

    def bound(name: str) -> bool:
        if name in ('actor.identity', 'source.identity', 'event.actor', 'event.source', 'candidate.identity'):
            return True
        if name.startswith('candidate.resolution.'):
            return True
        if name == 'candidate.owner':
            return True
        if name == 'candidate.controller':
            return obj.zone == 'battlefield'
        domain, _, field = name.partition('.')
        if domain != 'event' or field not in OBJECT_FIELDS:
            return False
        return obj.zone == 'battlefield' or field in ('object', 'owner', 'object_owner', 'zone', 'origin', 'token')

    return all(
        guard.slot == 'object' and guard.snapshot == obj.snapshot and all(map(bound, guard.as_guard().names))
        for guard in obj.guards
    )


def _entry_population(action: ac.Ability, slot: p.NamedParticipant) -> bool:
    """The collection must belong to this mandatory static entry, with no separate election."""
    if not isinstance(action, ac.StaticSelection) or len(action.targets) != 1 or len(action.effects) != 1:
        return False
    entry = action.effects[0]
    if (
        type(entry) is not ev.EntryResult
        or not ev.own_tapped_entry(entry)
        or entry.line not in (None, action.line)
        or entry.optional is not False
        or slot.mode
        or action.payments
        or action.choices
        or action.requires
        or entry.mode
        or entry.payment
        or entry.guards
        or entry.requirements
    ):
        return False
    eligible = slot.eligible
    if isinstance(eligible, p.Player):
        return eligible.player == 'opponent' and not eligible.guards
    return isinstance(eligible, p.Object) and eligible.zone == 'battlefield' and eligible.snapshot == 'resolution'


def population_slot(action: ac.Ability, name: str) -> p.NamedParticipant:
    """Reject subsets, alternative suppliers and controller bindings outside this action."""
    if isinstance(action, ac.Selecting):
        for slot in action.targets:
            if (
                slot.id == name
                and isinstance(slot, p.NamedParticipant)
                and slot.count.kind == 'each'
                and not (slot.targeting or slot.group_by or slot.distinct_from)
            ):
                entry = any(
                    isinstance(e, ev.EntryResult) and isinstance(e.tapped, ev.TappedWhen) and e.tapped.origin == name
                    for e in action.effects
                )
                if entry:
                    if not _entry_population(action, slot):
                        continue
                    if isinstance(slot.eligible, p.Player):
                        return slot
                if (
                    isinstance(slot.eligible, p.Object)
                    and slot.eligible.destination is None
                    and _population_domain(slot.eligible, action)
                ):
                    return slot
    targets = action.targets if isinstance(action, ac.Selecting) else []
    matches = [s.model_dump(by_alias=True) for s in targets if s.id == name]
    raise RuleViolation(
        'A population needs an exhaustive collection within its declared domain'
        if CANONICAL
        else 'A population needs an exhaustive controlled battlefield collection',
        code='population-collection',
        expected=(
            'from must name one local each selection without targeting, grouping or exclusions. '
            + (
                'Use destination=null. Count battlefield objects or non-token graveyard cards at resolution. '
                'Filter each member using its own facts and snapshot. Use owner, not controller, in a graveyard.'
                if CANONICAL
                else 'Use one battlefield object filter with controller=you, destination=null and snapshot=resolution '
                'unless the ability is static.'
            )
        ),
        observed=f'kind={action.kind!r}, members.from={name!r}, ids={[s.id for s in targets]}, matching={matches}',
    )


def population_source(action: ac.Ability, effect: ev.Effect, name: str, scope: Scope) -> p.NamedParticipant:
    """Match the population to this result and route before admitting its count."""
    slot = population_slot(action, name)
    if (
        population_test(effect)
        and isinstance(effect, ev.StatChangeResult)
        and not isinstance(action, ac.StaticSelection)
    ):
        raise ValueError('A bonus with a count condition requires a continuous effect')
    ref = p.DirectRef.model_validate({'from': name, 'role': None, 'via': None})
    if not scope.single(ref, {slot.options[0].kind}).selection:
        raise ValueError('The count must read a local Participant')
    return slot


def attached_population(
    action: ac.Ability, effect: ev.Effect, slot: p.NamedParticipant, card: dict, line: str, *, token: bool = False
) -> None:
    """Corroborate a printed filter on one continuous modifier. Never infer a selector from text."""
    obj = slot.eligible
    if not (
        isinstance(action, ac.StaticSelection)
        and len(action.targets) == len(action.effects) == 1
        and not (
            action.modifies
            or action.source_clause
            or action.conditions
            or action.requires
            or action.payments
            or action.choices
        )
        and isinstance(effect, ev.StatChangeResult)
        and effect.line in (None, action.line)
        and (effect.optional is False or (token and effect.optional is None))
        and not (effect.mode or effect.requires or effect.check or effect.after or effect.payment or slot.mode)
        and isinstance(effect.subject, p.Ref)
        and effect.subject.origin == 'self'
        and (effect.subject.via is None if token else effect.subject.via in ('equipped', 'enchanted'))
        and not (token and (effect.subject.role or effect.guards))
        and isinstance(obj, p.Object)
        and obj.token is None
        and not obj.guards
        and re.fullmatch(r't:[a-z]+', obj.fragment)
    ):
        raise ValueError('A printed collection requires a corroborated continuous modifier')
    via = effect.subject.via
    equipment = via == 'equipped'
    if not token and compile_fragment('t:equipment' if equipment else 't:aura')(card) is not True:
        raise ValueError('The holder must supply the declared attachment')
    # Equipment requires a creature (CR 301.5c). Auras need independent typed evidence.
    if (
        not token
        and not equipment
        and not any(
            g.slot == 'object' and g.fragment == 't:creature' and g.snapshot == 'objects' for g in effect.guards
        )
    ):
        raise ValueError('Missing creature restriction on the enchanted object')
    delta = effect.delta
    scale = f'for each {obj.fragment[2:]} you control'
    holder = f'{via.capitalize()} creature' if via else 'This token'
    expected = f'{holder} gets {delta.power:+d}/{delta.toughness:+d} {scale}.'
    if line != expected or effect.conditions not in ([], [scale], [expected]):
        raise ValueError('The declared population and modifier need their own printed command')


def slot_options(slot: p.Declaration) -> list:
    """Read both archived slots and the single provider declaration shape."""
    return slot.options if isinstance(slot, (p.NamedParticipant, p.LibraryParticipant, p.Alternatives)) else [slot]


def is_targeting(slot: p.Declaration) -> bool:
    """Only archived target slots imply targeting without an explicit operation flag."""
    return slot.targeting if isinstance(slot, p.NamedSlot) else True


def slot_bounds(slot: p.Declaration) -> tuple[int | None, int | None]:
    """Return known bounds without guessing a value for a reference or unrestricted choice."""
    if not isinstance(slot, p.NamedSlot):
        return slot.minimum, slot.maximum
    if isinstance(slot, p.ConditionalTarget):
        # No fixed cardinality until the cast supplies the condition.
        return 0, None
    count = slot.count
    if isinstance(count, p.LibraryCount):
        # Empty libraries are possible. Each-player bounds apply per owner,
        # not to the combined assignment, and through counts have no fixed cap.
        return 0, count.top if isinstance(count.top, int) and count.owner != 'each-player' else None
    if isinstance(count, p.CountRange):
        return count.minimum, count.maximum
    if isinstance(count, p.PossibleCount):
        return 0, count.amount
    if isinstance(count, (p.UnboundedCount, p.ManaValueBudget)):
        return 0, None
    amount = count.amount if isinstance(count.amount, int) else None
    return (amount if count.kind == 'exact' else 0), amount


def count_references(slot: p.Declaration) -> tuple[p.NamedValue, ...]:
    """Keep each named bound visible for deterministic source and scope admission."""
    if not isinstance(slot, p.NamedSlot):
        return ()
    count = slot.count
    value = (
        count.amount
        if isinstance(count, p.BoundedCount)
        else count.maximum
        if isinstance(count, p.ManaValueBudget)
        else None
    )
    refs = () if value is None or isinstance(value, int) else (value,)
    if isinstance(slot, p.ConditionalTarget) and isinstance(slot.change.count, p.BoundedCount):
        extra = slot.change.count.amount
        if not isinstance(extra, int):
            return (*refs, extra)
    return refs


def target_needs_resolved_x(slot: p.Declaration, *, triggered: bool) -> bool:
    """A trigger chooses its targets after the originating spell's X has taken effect."""
    return is_targeting(slot) and any(
        ref.origin == 'action' and (ref.property == 'effective_x' or (triggered and ref.property == 'chosen_x'))
        for ref in count_references(slot)
    )


def selection_slots(
    slot: p.Declaration, options: list[Supply], scope: Scope, line: int, gap: Callable[[int, RuleViolation], None]
) -> list[Supply]:
    """Keep each alternative once. An exclusion can only cite an earlier slot on this route.

    A single-slot query cannot establish the identities assigned to other
    slots. Keep the comparison unresolved in that case, including on uses
    of the selected participant, and expose the limitation to the caller.
    """
    if isinstance(slot, p.LibraryParticipant):
        if isinstance(slot.count.top, p.LibraryThrough):
            if not slot.count.top.through.strip():
                raise ValueError('A library stop requires a nonempty card predicate')
            compile_fragment(object_fragment(slot.count.top.through))
        owner = slot.count.owner
        if isinstance(owner, p.LibraryOwner):
            # Resolve the object before applying its controller relationship.
            # Its later move is independent of selecting from that library.
            reference = p.DirectRef.model_validate({'from': owner.origin, 'role': None, 'via': None})
            prior = replace(scope, mode=slot.mode).resolve(reference, {'object'})
            if len(prior) != 1 or not (
                prior[0].selection and prior[0].single_selection and prior[0].fields.get('origin') == 'battlefield'
            ):
                raise ValueError('Library owner requires an earlier single battlefield object selection')
    earlier = {}
    exclude_trigger = False
    for name in slot.distinct_from:
        if name == 'self':
            if any(option.kind != 'object' for option in options):
                gap(
                    line,
                    RuleViolation(
                        f'Cannot apply a self exclusion to a selection with non-object alternatives: {slot.id}',
                        code='selection-self-exclusion',
                        expected=(
                            "A distinct_from entry of 'self' requires only object options. "
                            f'To exclude this source on a spell or on the permanent arm of a mixed target, '
                            f'use {p.GUARD_EXAMPLES["other_object"]} on that arm alone.'
                        ),
                        observed=f'slot={slot.id!r}, excluded={name!r}, kinds={[o.kind for o in options]}',
                    ),
                )
                return []
            continue
        previous = scope.names.get(name)
        if name == 'trigger' and isinstance(slot, p.NamedSlot):
            if previous and len(previous) == 1:
                observed = previous[0]
                subject = observed.kind == 'object' and observed.role == 'subject'
                recipient = observed.kind == 'player' and observed.role == 'recipient' and observed.event in _DAMAGE
                if (subject or recipient) and all(o.kind == observed.kind for o in options):
                    # Both ports bind the observed participant in the Event's object slot.
                    exclude_trigger = True
                    continue
            gap(
                line,
                RuleViolation(
                    'The exclusion requires one matching object subject or player damage recipient',
                    code='selection-trigger-exclusion',
                    expected=(
                        "For 'trigger' in distinct_from, every option must match the sole trigger participant, "
                        'an object subject or a player recipient of damage.'
                    ),
                    observed=(
                        f'slot={slot.id!r}, kinds={[o.kind for o in options]}, '
                        f'trigger (kind, role, event)={[(s.kind, s.role, s.event) for s in previous or []]}'
                    ),
                ),
            )
            return []
        if not previous or any(not s.selection or (s.mode and s.mode != slot.mode) for s in previous):
            gap(
                line,
                RuleViolation(
                    f'Unavailable earlier selection {name} for {slot.id}',
                    code='selection-unavailable',
                    expected='A distinct_from name must select an earlier slot shared across modes or in this mode.',
                    observed=(
                        f'slot={slot.id!r}, mode={slot.mode!r}, excluded={name!r}, '
                        f'prior (selection, mode)={[(s.selection, s.mode) for s in previous or []]}'
                    ),
                ),
            )
            return []
        earlier[name] = previous

    supplies = []
    for i, option in enumerate(options):
        if option in options[:i]:
            gap(
                line,
                RuleViolation(
                    f'Duplicate alternative on selection {slot.id}',
                    code='duplicate-alternative',
                    expected='Each one_of alternative must supply a distinct option.',
                    observed=f'slot={slot.id!r}, one_of[{i}] matches one_of[{options.index(option)}] ({option.kind})',
                ),
            )
            continue
        if option.kind == 'player' and (guards := [g for g in option.fields['guards'] if not g.unavailable]):
            # A referenced destination belongs to this trigger alone. A player
            # selection has no card snapshot on which to run a generic filter.
            # An explicit unknown needs no snapshot. It stays on the supply
            # and cannot discharge the other tests on this player.
            trigger = scope.names.get('trigger', [])
            if not (
                isinstance(slot, p.NamedSlot)
                and slot.count.kind == 'each'
                and not (slot.targeting or slot.group_by or slot.distinct_from)
                and len(options) == 1
                and len(trigger) == 1
                and trigger[0].event in ('creature-attacks', 'player-is-attacked')
                and len(guards) == 1
                and guards[0].same_constraints(attack_destination_guard())
            ):
                raise RuleViolation(
                    'Unsupported player selection guards',
                    code='guarded-player-selection',
                    expected=(
                        'One named, non-targeting each player option without grouping or exclusions. '
                        'One creature-attacks or player-is-attacked trigger. The only guard must bind '
                        'attack_target to $trigger_destination on the object at resolution.'
                    ),
                    observed=(
                        f'slot={slot.model_dump(by_alias=True)}, options={len(options)}, '
                        f'triggers={[t.event for t in trigger]}'
                    ),
                )
        exclusions = [
            Guard(selection=name, condition='event.object != event.selected_object')
            for name, previous in earlier.items()
            if any(s.kind == option.kind for s in previous)
        ]
        if 'self' in slot.distinct_from:
            guard = Guard(condition='event.object != event.source')
            fields = {**option.fields, 'guards': [*option.fields['guards'], guard]}
            option = replace(option, fields=fields)
        if exclude_trigger:
            identity = Guard(condition='candidate.identity != trigger.identity')
            fields = {**option.fields, 'guards': [*option.fields['guards'], identity]}
            option = replace(option, fields=fields)
        if exclusions:
            gap(
                line,
                RuleViolation(
                    f'Selection {slot.id} requires a distinct assignment to another target',
                    code='joint-assignment-required',
                    expected=(
                        'Preserve the existing distinct_from constraint. Only a joint assignment can verify '
                        'that the selected participants are distinct.'
                    ),
                    observed=f'slot={slot.id!r}, distinct_from={slot.distinct_from}, kinds={[o.kind for o in options]}',
                ),
            )
            fields = {**option.fields, 'guards': [*option.fields['guards'], *exclusions]}
            option = replace(option, fields=fields)
        supplies.append(option)
    return supplies


def selected_slots(action: ac.Selecting, mode: str | None, modes: tuple[str, ...]) -> list[p.Declaration]:
    """All chosen modes contribute targets. Resolution-only choices stay local to their result."""
    return [s for s in action.targets if s.mode in (None, mode) or (s.mode in modes and is_targeting(s))]


def single_target(slots: Sequence[p.Declaration]) -> bool | None:
    """A range alone cannot establish exactly one selected participant."""
    slots = [s for s in slots if is_targeting(s) and slot_bounds(s)[1] != 0]
    bounds = [slot_bounds(s) for s in slots]
    if not slots or any(lo is None or hi is None or lo != hi for lo, hi in bounds):
        return None
    if any(isinstance(s, p.NamedSlot) and s.group_by for s in slots):
        return None
    return len(slots) == 1 and bounds[0] == (1, 1)


def _details(ability: ac.Ability, mode: str | None) -> dict[str, Any]:
    """A mode owns its local selections and shares any selection printed on the header."""
    if not isinstance(ability, ac.Selecting) or not any(s.mode for s in ability.targets):
        return {}
    slots = [s for s in ability.targets if s.mode in (None, mode) and is_targeting(s) and slot_bounds(s)[1] != 0]
    players = {
        option.player
        for slot in slots
        for option in slot_options(slot)
        if isinstance(option, (p.Player, p.PlayerSelection))
    }
    return {
        'targets': bool(slots),
        'target_player': 'either' if len(players) > 1 else next(iter(players), None),
        'single_target': single_target(slots),
    }


def selection_base(ability: ac.Ability, mode: str | None, base: dict) -> dict:
    """Check each result against only the target details of its own choice."""
    return {**base, **_details(ability, mode)}


def selection_branch(ability: ac.Ability, branch: Branch) -> Branch:
    """Project the same details after the shared instruction expands the whole action."""
    details = _details(ability, branch.mode)
    return branch.model_copy(update=details) if details else branch


def independent_mode(ability: ac.Ability, lines: list[str]) -> bool:
    """Recognize an optional extension to an otherwise complete two-mode declaration.

    Both single choices remain available. This does not authorize choosing
    both, infer the condition or resolve a missing price on a different header.
    """
    if not isinstance(ability, ac.SpellAbility) or not ability.choices:
        return False
    choices = ability.choices
    return bool(
        not isinstance(choices, ac.ConditionalChoices)
        and not (ability.additional or ability.payments or ability.source_clause or choices.repeatable)
        and choices.minimum == choices.maximum == 1
        and len(choices.options) == 2
        and all(not m.cost for m in choices.options)
        and {(m.id, m.line) for m in choices.options} == {(e.mode, e.line) for e in ability.effects}
        and re.fullmatch(
            r'Choose one\. If [^.,:{}"]+, you may choose both instead\.',
            lines[ability.line - 1].rpartition(' | ')[2],
        )
    )
