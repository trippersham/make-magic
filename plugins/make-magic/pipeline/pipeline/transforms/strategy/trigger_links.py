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
from pipeline.transforms.strategy.attachment_roles import attached_role
from pipeline.transforms.strategy.card_rules import Endpoint, graveyard_exile
from pipeline.transforms.strategy.compiler_diagnostics import RuleViolation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.source_citations import citation_body, cites_only

UPKEEP_WINDOW = "at the beginning of the next turn's upkeep"

if TYPE_CHECKING:
    from pipeline.transforms.strategy.ability_compiler import Receipt
    from pipeline.transforms.strategy.event_evidence import Ability, AbilityKey


def _upkeep_error(field: str, expected: str, observed: object) -> RuleViolation:
    """Locate the operand within the one declared schedule, before its route has a receipt."""
    return RuleViolation(
        f'Invalid delayed draw {field}',
        code='delayed-draw',
        suffix=f'/{field}',
        expected=expected,
        observed=str(observed),
    )


def upkeep_continuation(action: ac.TriggeredAbility, trigger: ac.Trigger, text: str) -> bool:
    """A failed next-upkeep draw cannot be repaired with a reflexive object witness."""
    from pipeline.transforms.strategy.payment_selectors import cards_match

    if not action.created_by or trigger.match.event != 'upkeep-begins' or trigger.same_as:
        return False
    if (
        action.triggers != [trigger]
        or action.targets
        or action.requires
        or action.payments
        or action.choices
        or action.missing_trigger
        or len(action.effects) != 1
    ):
        return False
    result = action.effects[0]
    if not isinstance(result, ev.CountedResult) or result.event != 'draw-a-card':
        return False

    if trigger.role:
        raise _upkeep_error('triggers/0/role', 'Use null for the upkeep trigger role.', trigger.role)
    match = Endpoint(event='upkeep-begins', subject='player', actor='either', fragment='')
    if trigger.match.as_endpoint() != match:
        raise _upkeep_error('triggers/0/match', 'Match the upkeep of either player.', trigger.match.model_dump())
    timing = UPKEEP_WINDOW
    clause = action.source_clause
    suffix = f' {timing}.'
    if not clause or not clause.endswith(suffix):
        raise _upkeep_error('source_clause', f'Cite the whole command ending in {suffix!r}.', clause)
    # The full command fixes the window. A separate citation must agree when present.
    if action.conditions and not cites_only(action.conditions, clause, timing):
        raise _upkeep_error('conditions', f'Omit the timing or cite {[timing]!r}.', action.conditions)
    if result.line not in (None, action.line):
        raise _upkeep_error('effects/0/line', f'Use null or the schedule line {action.line}.', result.line)
    if result.after:
        raise _upkeep_error(
            'effects/0' + (result.requirement_path('after') if CANONICAL else '/after'),
            'Use created_by for the creating spell. A result can require success only in its own action.',
            result.after[0].origin if CANONICAL else [link.model_dump(by_alias=True) for link in result.after],
        )
    if result.guards or result.payment or result.check or result.mode or result.requires:
        return False

    # The cited command identifies the recipient even when the submitted selector is wrong.
    if clause.startswith('Its controller ') and text.partition('. ')[2] == clause and '"' not in text:
        prefix, verb, occurrence = 'Its controller ', 'draws ', 2
        subject = result.subject
        if not isinstance(subject, p.Ref):
            field = 'subject'
        elif subject.via != 'controller-before-move':
            field = 'subject/via'
        elif subject.role not in (None, 'subject'):
            field = 'subject/role'
        elif not isinstance(subject.origin, str):
            field = 'subject/from'
        else:
            field = None
        if field:
            raise _upkeep_error(
                f'effects/0/{field}',
                'Set subject.from to the single spell target of the creating spell, role to null or '
                'subject and via to controller-before-move.',
                f'created_by.from={action.created_by.origin!r}, subject={subject.model_dump(by_alias=True)!r}',
            )
    elif text == clause and clause.startswith(('You ', 'Draw ')):
        prefix, verb = ('You ', 'draw ') if clause.startswith('You ') else ('', 'Draw ')
        occurrence = 1
        if not p.is_unguarded_you(result.subject):
            raise _upkeep_error(
                'effects/0/subject',
                'Use the caster of the creating spell as the draw recipient (player=you, guards=[]).',
                result.subject.model_dump(by_alias=True),
            )
    else:
        raise _upkeep_error('source_clause', f'Cite the separate or trailing draw command in {text!r}.', clause)
    if action.occurrence != occurrence:
        raise _upkeep_error('occurrence', f'Use occurrence {occurrence} for {clause!r}.', action.occurrence)
    command = clause.removesuffix(suffix).removeprefix(prefix)
    if command.startswith('may draw '):
        verb = 'may draw '
        if result.optional is not True:
            raise _upkeep_error('effects/0/optional', f'Use true for {command!r}.', result.optional)
        # The offer may retain the exact timing already verified on the action.
        if result.conditions not in ([command], [command + suffix]) and not (
            CANONICAL and result.conditions == [clause]
        ):
            raise _upkeep_error(
                'effects/0/conditions', f'Cite {command!r} with or without the schedule.', result.conditions
            )
    elif result.optional:
        raise _upkeep_error('effects/0/optional', f'No offer appears in {command!r}.', result.optional)
    elif result.conditions:
        raise _upkeep_error('effects/0/conditions', f'No offer appears in {command!r}.', result.conditions)
    amount = result.quantity
    if isinstance(amount, p.BoundedCount) and amount.kind == 'up-to':
        verb += 'up to '
        amount = amount.amount
    if (
        not command.startswith(verb)
        or not isinstance(amount, int)
        or not cards_match(command.removeprefix(verb), amount, '')
    ):
        raise _upkeep_error(
            'effects/0/quantity', f'Match the count and any up-to bound in {command!r}.', result.quantity
        )
    return True


def return_schedule(action: ac.TriggeredAbility) -> str | None:
    """Check the typed step against the complete return command.

    The typed step specifies whose turn qualifies. The command fixes the
    next occurrence. A separate timing citation must agree when present.
    """
    timing = 'at the beginning of the next end step'
    if (
        not action.created_by
        or action.created_by.via
        or action.created_by.role not in (None, 'action')
        or action.triggers != [ac.Step(step='end-step', player='either')]
        or not action.source_clause
        or (action.conditions and not cites_only(action.conditions, action.source_clause, timing))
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
        if cites_only(entry.conditions, action.source_clause, owner) and action.source_clause == (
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
    if action.occurrence <= owner.occurrence:
        raise RuleViolation(
            'The scheduled return must follow its creator',
            code='schedule',
            suffix='/occurrence',
            expected=f'Use a later ability number than {owner.occurrence} on line {owner.line}.',
            observed=str(action.occurrence),
        )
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


def activation_continuation(action: ac.TriggeredAbility, entry: ac.Trigger, text: str) -> str | None:
    """Scope a reflexive trigger to its own sentence on a paid activation.

    The price belongs to an admitted action. Only its named result can
    witness this trigger. resolve_trigger verifies that receipt and its role.
    """
    from pipeline.transforms.strategy.corpus_rules import _printed

    if ':' not in text or not entry.same_as:
        return None
    header, _, clause = _printed(text).partition('. ')
    condition, _, result = clause.partition(', ')
    if ':' not in header or '"' in header or not condition.startswith('When ') or not condition.endswith(' this way'):
        return None
    if not action.created_by:
        raise RuleViolation(
            'A reflexive trigger needs its paid activation and result',
            code='reflexive-creator',
            expected='Name the earlier activation on this line in created_by and its result_id in same_as.',
            observed=f'line={action.line}, created_by=null, same_as={entry.same_as!r}',
        )
    if (
        (not action.source_clause and (action.occurrence != 2 or len(action.triggers) != 1))
        or '. ' in clause
        or ':' in clause
        or '"' in clause
        or not result
        or (action.source_clause and citation_body(action.source_clause, clause) != clause.removesuffix('.'))
    ):
        raise RuleViolation(
            'A linked trigger needs one complete reflexive sentence',
            code='activation-header',
            expected='Cite the complete trailing trigger in source_clause or identify it as the second occurrence.',
            observed=f'occurrence={action.occurrence}, source_clause={action.source_clause!r}, trailing={clause!r}',
        )
    return clause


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
            # An unrecognized schedule cannot be made reflexive. Keep this alternative
            # unavailable without asking a repair to discard another result or restriction.
            if entry.match.event == 'upkeep-begins':
                raise RuleViolation(
                    'Unsupported delayed upkeep schedule',
                    code='delayed-upkeep-unsupported',
                    expected='Keep all printed results and restrictions. This route supports a single scheduled draw.',
                    observed=f'created_by.from={creator.origin!r}, match.event={entry.match.event!r}, '
                    f'effects={len(action.effects)}',
                )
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
            witness = attached_role(port) if port else None
            raise RuleViolation(
                'Missing attachment witness on the observed participant',
                code='attachment-witness',
                expected=f'created_by=null and same_as.via={ref.via!r} requires event.attached_to == event.{expected}.',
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
            events = {result.event}
            if CANONICAL and graveyard_exile(
                result.event, result.fields.get('origin'), result.fields.get('destination')
            ):
                events.add('card-exiled')
            if (
                not key
                or result.selection
                or result.role != role
                or entry.match.event not in events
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
            if effect.result_id != name or getattr(effect, 'event', None) not in events:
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
    """Only a port on the exact creating result can witness the link."""
    if target.trigger and not target.trigger.accepts_grant(producer):
        return False
    if not branches:
        return True
    return (
        producer is source.result_port(producer.event)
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
