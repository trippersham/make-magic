"""Resolve an observed object to the exact earlier result that produced its Event.

The trigger and its effects can select different objects. Keep this dependency
on the input so the graph checks the producer and listener on one participant.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy import ability_participants as p
from pipeline.transforms.strategy.ability_resolution import Scope, Supply
from pipeline.transforms.strategy.attachment_roles import attached_role, binding
from pipeline.transforms.strategy.card_rules import Endpoint
from pipeline.transforms.strategy.compiler_diagnostics import RuleViolation

if TYPE_CHECKING:
    from pipeline.transforms.strategy.ability_compiler import Receipt
    from pipeline.transforms.strategy.event_evidence import Ability, AbilityKey


def upkeep_continuation(action: ac.TriggeredAbility, trigger: ac.Trigger, text: str) -> bool:
    """Corroborate a next-turn window on a separate command or a trailing clause."""
    from pipeline.transforms.strategy.payment_selectors import cards_match

    timing = "at the beginning of the next turn's upkeep"
    if (
        not action.created_by
        or action.triggers != [trigger]
        or trigger.same_as
        or trigger.role
        or trigger.match.as_endpoint() != Endpoint(event='upkeep-begins', subject='player', actor='either', fragment='')
        or not action.source_clause
        or action.conditions != [timing]
        or action.targets
        or action.requires
        or action.payments
        or action.choices
        or action.missing_trigger
        or len(action.effects) != 1
    ):
        return False
    result = action.effects[0]
    clause = action.source_clause
    suffix = f' {timing}.'
    if (
        not isinstance(result, ev.CountedResult)
        or result.event != 'draw-a-card'
        or result.line not in (None, action.line)
        or result.guards
        or result.after
        or result.payment
        or result.check
        or result.mode
        or result.requires
        or not clause.endswith(suffix)
    ):
        return False
    if isinstance(result.subject, p.Ref):
        if (
            result.subject.via != 'controller-before-move'
            or result.subject.role not in (None, 'subject')
            or not isinstance(result.subject.origin, str)
            or action.occurrence != 2
            or text.partition('. ')[2] != clause
            or '"' in text
        ):
            return False
        prefix = 'Its controller '
        verb = 'draws '
    else:
        if (
            result.subject != p.Player(kind='player', player='you', guards=[])
            or action.occurrence != 1
            or text != clause
        ):
            return False
        prefix = 'You '
        verb = 'draw '
    command = clause.removesuffix(suffix).removeprefix(prefix)
    if result.optional is True:
        verb = 'may draw '
        # The offer may retain the exact timing already verified on the action.
        if result.conditions not in ([command], [command + suffix]):
            return False
    elif result.optional or result.conditions:
        return False
    amount = result.quantity
    if isinstance(amount, p.BoundedCount) and amount.kind == 'up-to':
        verb += 'up to '
        amount = amount.amount
    return (
        clause.startswith(prefix)
        and command.startswith(verb)
        and isinstance(amount, int)
        and cards_match(command.removeprefix(verb), amount, '')
    )


def return_schedule(action: ac.TriggeredAbility) -> str | None:
    """Corroborate a trailing step only on a declared return of the named cards."""
    timing = 'at the beginning of the next end step'
    if (
        not action.created_by
        or action.created_by.via
        or action.created_by.role not in (None, 'action')
        or action.triggers != [ac.Step(step='end-step', player='either')]
        or action.conditions != [timing]
        or action.targets
        or len(action.effects) != 1
    ):
        return None
    entry = action.effects[0]
    if (
        not isinstance(entry, ev.EntryResult)
        or not isinstance(entry.subject, p.Ref)
        or not isinstance(entry.subject.origin, str)
        or entry.subject.via
        or entry.line not in (None, action.line)
    ):
        return None
    # Match the whole command. A separate selection or an intervening
    # condition must not become a return of the original exile.
    tapped = 'tapped ' if entry.tapped else ''
    for subject, owner in (
        ('that card', "under its owner's control"),
        ('the exiled cards', "under their owners' control"),
    ):
        if entry.conditions == [owner] and action.source_clause == (
            f'Return {subject} to the battlefield {tapped}{owner} {timing}.'
        ):
            return timing
    return None


def scheduled_transfer(
    index: int,
    declaration: ac.Extraction,
    visible: dict[str, list[Supply]],
    evidence: Mapping[str, Receipt],
) -> str | None:
    """Identify the creator by the transferred result, even if the spell has sibling effects."""
    action = declaration.abilities[index]
    if not isinstance(action, ac.TriggeredAbility) or not action.created_by or not return_schedule(action):
        return None
    entry = action.effects[0]
    assert isinstance(entry, ev.EntryResult) and isinstance(entry.subject, p.Ref)
    supply = Scope(visible).single(entry.subject, {'object'})
    key = supply.receipt
    receipt = evidence.get(key) if key else None
    if (
        not key
        or not receipt
        or receipt.effect is None
        or not 0 <= receipt.ability < index
        or supply.event != 'card-exiled'
        or supply.fields.get('origin') != 'battlefield'
        or len(supply.selected_by) != 1
        or supply.selected_by != receipt.created_from
    ):
        raise ValueError('A scheduled return needs the selected exile result')
    owner = declaration.abilities[receipt.ability]
    if (
        not isinstance(owner, ac.SpellAbility)
        or owner.id != action.created_by.origin
        or owner.line != action.line
        or owner.additional
        or owner.choices
        or owner.payments
        or owner.requires
        or sum(isinstance(e, ev.ObjectResult) and e.event == 'card-exiled' for e in owner.effects) != 1
        or not 0 <= receipt.effect < len(owner.effects)
    ):
        raise ValueError('A scheduled return needs its creating spell on the same line')
    effect = owner.effects[receipt.effect]
    target = evidence.get(supply.selected_by[0])
    if (
        not isinstance(effect, ev.ObjectResult)
        or effect.event != 'card-exiled'
        or effect.result_id != entry.subject.origin
        or effect.line not in (None, owner.line)
        or not isinstance(effect.subject, p.Ref)
        or not target
        or target.ability != receipt.ability
        or target.slot != effect.subject.origin
    ):
        raise ValueError('The exile must use a target of the creating spell')
    return key


def resolve_trigger(
    entry: ac.Trigger | ac.Step | None,
    index: int,
    declaration: ac.Extraction,
    visible: dict[str, list[Supply]],
    evidence: Mapping[str, Receipt],
    *,
    port: Endpoint | None = None,
) -> tuple[str, ...]:
    """Resolve all alternatives from the current face before adding any local selections.

    A schedule has a separate creator check. For a reflexive Event the named
    action must own the very result being observed. A missing witness cannot
    silently turn a restricted trigger into an ordinary one.
    """
    if not isinstance(entry, ac.Trigger):
        return ()
    action = declaration.abilities[index]
    creator = action.created_by if isinstance(action, ac.TriggeredAbility) else None
    ref = entry.same_as
    if not ref:
        if creator:
            results = [
                (effect.result_id, getattr(effect, 'event', None), effect.line or owner.line)
                for owner in declaration.abilities[:index]
                if owner.id == creator.origin
                for effect in owner.effects
            ]
            raise RuleViolation(
                'A reflexive trigger needs the exact creating result',
                code='reflexive-result',
                expected=(
                    'For a reflexive trigger, created_by.from names the earlier ability id. '
                    'triggers[].same_as.from must name its object result_id on this line with event=match.event. '
                    'A player match cannot witness an object result.'
                ),
                observed=(
                    f'created_by.from={creator.origin!r}, same_as=None, match.event={entry.match.event!r}, '
                    f'match.subject={entry.match.subject!r}, line={action.line}. '
                    f'Creator (result_id, event, line)={results!r}'
                ),
            )
        return ()
    if ref.via in ('equipped', 'enchanted'):
        expected = 'dealer' if entry.role == 'source' else 'object'
        if creator or not port or attached_role(port) != expected:
            witness = binding(port, 'attached_to') if port else None
            raise RuleViolation(
                'Missing attachment witness on the observed participant',
                code='attachment-witness',
                expected=f'created_by=null and same_as.via={ref.via!r} must resolve to attached_to=${expected}.',
                observed=(
                    f'role={entry.role!r}, created_by.from={creator.origin if creator else None!r}, '
                    f'match.event={entry.match.event!r}, attached_to={witness!r}'
                ),
            )
        return ()
    role = 'recipient' if entry.match.event == 'damage-dealt' else 'subject'
    if (entry.role or 'subject') != role or entry.match.subject == 'player' or ref.via:
        raise RuleViolation(
            'Trigger must observe the supplied object directly',
            code='trigger-participant',
            expected=f'same_as.via=null, role={role!r} (null means subject) and a nonplayer match.subject.',
            observed=(
                f'match.event={entry.match.event!r}, match.subject={entry.match.subject!r}, '
                f'role={entry.role!r}, same_as.via={ref.via!r}'
            ),
        )

    scope = Scope(visible)
    branches = []
    for name in [ref.origin] if isinstance(ref.origin, str) else ref.origin:
        # Keep each name paired with its own alternatives when checking receipts.
        for result in scope.resolve(ref.model_copy(update={'origin': name}), {'object'}):
            key = result.receipt
            receipt = evidence.get(key) if key else None
            if (
                not key
                or result.selection
                or result.role != role
                or result.event != entry.match.event
                or not receipt
                or receipt.slot is not None
                or receipt.effect is None
                or not 0 <= receipt.ability < index
            ):
                location = (receipt.ability, receipt.effect, receipt.slot) if receipt else None
                raise RuleViolation(
                    f'Trigger needs an earlier {entry.match.event} result for {name}',
                    code='trigger-result',
                    expected=(
                        f'same_as.from must identify an earlier effect result_id with event={entry.match.event!r} '
                        f'and role={role!r}. A selection alone cannot supply the result.'
                    ),
                    observed=(
                        f'same_as.from={name!r}, event={result.event!r}, role={result.role!r}, '
                        f'selection={result.selection}, trigger index={index}, '
                        f'receipt (ability, effect, slot)={location}'
                    ),
                )
            owner = declaration.abilities[receipt.ability]
            count = len(owner.triggers) if isinstance(owner, ac.TriggeredAbility) else 1
            if not 0 <= receipt.route < count:
                raise ValueError(f'Missing trigger alternative for {name}')
            if not 0 <= receipt.effect < len(owner.effects):
                raise ValueError(f'Missing effect for {name}')
            effect = owner.effects[receipt.effect]
            # The adapter also projects stack actions onto deck positions.
            # Their provenance cannot witness a physical object.
            if isinstance(effect, (ev.SpellResult, ev.ActivationResult, ev.CounterResult)):
                raise ValueError(f'Trigger needs an object result for {name}')
            if effect.result_id != name or getattr(effect, 'event', None) != result.event:
                raise ValueError(f'Trigger receipt does not identify {name}')
            if creator and (owner.id != creator.origin or (effect.line or owner.line) != action.line):
                raise RuleViolation(
                    f'The creating action must supply {name} on the trigger line',
                    code='reflexive-creator',
                    expected='created_by.from must match the id owning same_as.from on this trigger line.',
                    observed=(
                        f'created_by.from={creator.origin!r}, line={action.line}, same_as.from={name!r}, '
                        f'owner id={owner.id!r}, result line={effect.line or owner.line}'
                    ),
                )
            branches.append(key)
    return tuple(branches)


type ResultKey = tuple[int, AbilityKey | None, AbilityKey | None, str]


def result_key(source: Ability, branch: str) -> ResultKey:
    """An effect key is local to a printed position, token holder and grant."""
    return source.position, source.holder, source.granted_by, branch


def matches_trigger(source: Ability, target: Ability, producer: Endpoint, branches: tuple[str, ...]) -> bool:
    """Only the original output can witness the link. The graph still checks both ports."""
    if not branches:
        return True
    return (
        producer is source.output
        and target.trigger is not None
        and producer.event == target.trigger.event
        and any(result_key(source, source.branch) == result_key(target, branch) for branch in branches)
    )


class TriggerWitnesses:
    """Keep eligible inputs local to one traversal and one linked branch.

    Suppliers precede their dependent actions. A later choice can select
    independently, but an effect on the trigger object must keep its identity.
    """

    def __init__(self) -> None:
        self._inputs: dict[ResultKey, set[tuple]] = {}

    def record(self, target: Ability, participant: tuple | None, actor: str | None = None) -> None:
        """Record only successful producer-listener joins with a known object."""
        if target.needs_trigger_witness and participant is not None:
            key = (participant, actor) if target.binds_mana_source else participant
            self._inputs.setdefault(result_key(target, target.branch), set()).add(key)

    def allows(self, source: Ability, participant: tuple | None, actor: str | None = None) -> bool:
        """A missing incoming witness cannot enable an outgoing result."""
        if not source.needs_trigger_witness:
            return True
        inputs = self._inputs.get(result_key(source, source.branch))
        if source.binds_mana_source:
            return bool(inputs and (participant, actor) in inputs)
        same = source.binds_input or bool(source.from_results and set(source.from_results) <= set(source.trigger_from))
        return bool(inputs) and (not same or participant in inputs)
