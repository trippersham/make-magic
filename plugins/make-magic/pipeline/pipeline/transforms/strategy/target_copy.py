"""Check a target copy on its selected original and its own completed creation."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy import ability_participants as p
from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction
from pipeline.transforms.strategy.entrant_copy import CopyDeparture, TargetCopy, _due, _subject, copy_details
from pipeline.transforms.strategy.instructions import Effect
from pipeline.transforms.strategy.participant_assignments import selected_token, token_controller

if TYPE_CHECKING:
    from pipeline.transforms.strategy.ability_resolution import Supply
    from pipeline.transforms.strategy.card_rules import Endpoint
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.event_evidence import Ability, Observation


def lower_target(
    action: ac.Ability,
    value: ev.TokenResult,
    ordinal: int,
    template: Supply,
    text: str,
    extras: dict,
    links: dict[int, Endpoint],
) -> tuple[Effect, tuple[str, ...]]:
    """Require a single battlefield target and an explicit link to that same original."""
    from pipeline.transforms.strategy.replacement_rules import copy_receipts

    slot = template.object_slot
    if (
        not isinstance(action, (ac.ActivatedAbility, ac.SpellAbility))
        or len(action.targets) != 1
        or not slot
        or not template.selection
        or not template.single_selection
        or not template.receipt
        or not _subject(value.subject, slot.id)
        or any(
            not isinstance(option, p.Object)
            or option.zone != 'battlefield'
            or option.destination is not None
            or isinstance(option.controller, p.Ref)
            for option in slot.options
        )
        or action.choices
        or action.payments
        or action.conditions
        or action.requires
        or value.line not in (None, action.line)
        or value.quantity != 1
        or value.optional is not False
        or value.mode
        or value.payment
        or value.guards
        or value.requires
        or value.after
        or value.check
        or value.conditions
    ):
        raise ValueError('Expected an ordinary copy of one creature target')
    receipts = copy_receipts(list(enumerate(action.effects)), [(ordinal, value)], text, original=slot.id)
    link = receipts.get(ordinal)
    if link is None or action.effects[link].optional is not False:
        raise ValueError('The copy must identify this target and this successful creation')
    links[link] = TargetCopy(event='creature-copied', subject='created', actor='you', fragment='', token=True)
    port = TargetCopy(event='token-created', subject='created', actor='you', fragment='', token=True)
    return Effect(output=port, quantity=1, tapped=value.tapped, **extras), (template.receipt,)


def bound_target_copy(graph: CompiledGraph, edge: Ability, pending: Observation) -> bool | None:
    """Replay the selection on the creator, even for a downstream copy or sacrifice."""
    suppliers = graph.dependency_roles(edge).get('subject', ())
    if len(suppliers) != 1 or not (prior := suppliers[0]) or not any(a is prior for a in graph.abilities):
        return None
    facts = pending.facts
    result = edge.printed_result
    if isinstance(result, ev.TokenResult):
        if (
            not isinstance(result.subject, p.Ref)
            or prior.selection_id != result.subject.origin
            or prior.declaration is not edge.declaration
        ):
            return False
        actor = pending.participants.actor if pending.participants else None
        return conjunction(
            (
                selected_token(graph, edge, pending, result.subject, creature=True),
                token_controller(edge, pending),
                compare_values('eq', facts.get('source_controller', actor), actor),
                compare_values('ne', facts.get('object'), edge.object_id),
            )
        )

    made = pending.trigger
    if not made or not made.completed or made.producer_key is None:
        return None
    if (
        not isinstance(prior.output, TargetCopy)
        or prior.output.event != 'token-created'
        or made.producer_key != prior.key
    ):
        return False
    token = made.facts.get('object')
    controller = made.participants.actor if made.participants else None
    checks = [
        graph.bind_pending(prior, replace(made, completed=False))[0],
        compare_values('eq', token, facts.get('object')),
        compare_values('eq', facts.get('object_controller'), controller),
        compare_values('eq', facts.get('source_controller', controller), controller),
        compare_values('eq', made.facts.get('source'), prior.object_id),
        made.action == made.cause == prior.source_id if made.action and made.cause else None,
    ]
    if isinstance(result, ev.CreatureCopy):
        if isinstance(token, str) and token in pending.objects:
            checks.append(copy_details(made.objects.get(token, {}), pending.objects[token]))
        checks.extend(
            (
                edge.action_id == prior.action_id and edge.after == (prior.branch,),
                compare_values('eq', facts.get('original'), made.facts.get('original')),
            )
        )
    elif isinstance(pending, CopyDeparture) and pending.survivor:
        checks.extend(
            (
                edge.created_by == prior.key,
                _due(pending.survivor, token, pending.beginning),
                compare_values('eq', pending.survivor.controller, controller),
            )
        )
    else:
        checks.append(None)
    return conjunction(checks)
