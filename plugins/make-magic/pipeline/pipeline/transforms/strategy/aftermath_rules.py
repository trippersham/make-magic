"""CR 702.127a. Only the selected spell can use its own printed Aftermath."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from pipeline.transforms.strategy.card_rules import RESULT_ZONE
from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction
from pipeline.transforms.strategy.combat_events import _identity
from pipeline.transforms.strategy.replacement_rules import ReplacementOutcome, apply_pending

if TYPE_CHECKING:
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.event_evidence import Ability, CastPaymentTotal, Observation
    from pipeline.transforms.strategy.regulations import Cast


def printed(edge: Ability) -> bool:
    """Shared keyword expansion supplies both ports from the same printed citation."""
    return edge.keyword_rule == 'aftermath' and not (edge.holder or edge.granted_by)


def replaces(edge: Ability) -> bool:
    return bool(printed(edge) and edge.output and edge.output.origin == 'stack' and edge.output.event == 'card-exiled')


def permission(action: Cast) -> bool | None:
    """Only this grant requires the caster's own graveyard. Other grants still obey the zone ban."""
    return conjunction(
        (
            compare_values('eq', action.origin, 'graveyard'),
            compare_values('eq', _identity(action.actor), _identity(action.origin_player)),
        )
    )


def departure(
    graph: CompiledGraph,
    cast: Ability,
    pending: Observation | None,
    receipt: CastPaymentTotal,
) -> ReplacementOutcome | None:
    """Bind an independent stack departure to this permitted cast, even if no effect resolves."""
    if not pending or pending.completed or not printed(cast):
        return None
    exits = [e for e in graph.abilities if e.source_id == cast.source_id and replaces(e)]
    if len(exits) != 1:
        return None
    edge = exits[0]
    facts = pending.facts
    identity = receipt.cast_id
    zone = RESULT_ZONE.get(pending.event)
    if (
        pending.event not in ('card-enters-graveyard', 'card-put-into-hand', 'card-exiled')
        or facts.get('destination', zone) != zone
        or facts.get('origin') != 'stack'
        or facts.get('object') != identity
        or facts.get('kind') != 'spell'
        or facts.get('copy') is not False
        or facts.get('is_card') is not True
        or facts.get('cast_id', identity) != identity
        or facts.get('caster', receipt.caster) != receipt.caster
        or pending.cast_payment not in (None, receipt)
        or pending.producer_key not in (None, edge.key)
        or pending.cause not in (None, edge.source_id)
        or pending.action not in (None, edge.source_id)
    ):
        return None
    original = replace(
        pending,
        cause=edge.source_id,
        action=edge.source_id,
        producer_key=edge.key,
        cast_payment=receipt,
        facts={**facts, 'cast_id': identity, 'caster': receipt.caster},
        objects={**pending.objects, identity: graph._cards[cast.position]},
    )
    if zone == 'exile':
        return apply_pending(edge, original, ())
    moved = replace(original, event='card-exiled', facts={**original.facts, 'destination': 'exile'})
    return replace(apply_pending(edge, moved, ()), proposed=original, applied=(edge.key,), status='substituted')


def target_evidence(graph: CompiledGraph, producer: Ability, pending: Observation) -> bool | None:
    """Bind the pending selection, cast or result to the same selected instruction."""
    from pipeline.transforms.strategy.ability_contract import SpellAbility
    from pipeline.transforms.strategy.event_evidence import CastPaymentTotal
    from pipeline.transforms.strategy.fuse_rules import selected_spell
    from pipeline.transforms.strategy.participant_assignments import current_target, named_participant

    cast = printed(producer) and pending.event == 'spell-cast'
    if not cast and (not isinstance(producer.declaration, SpellAbility) or producer.holder or producer.granted_by):
        return True
    position = producer.position
    # A later trigger can depend on this spell, never the reverse. Other
    # unsupported lines may hide an instruction, selection or casting term.
    if position in graph.incomplete:
        delayed = {a.line for a in graph.abilities if a.position == position and a.next_upkeep_from}
        if any(g.position == position and (not g.lines or set(g.lines) - delayed) for g in graph.gaps):
            return None
    if not cast and isinstance(producer.declaration, SpellAbility) and not producer.declaration.targets:
        return True
    try:
        spell = selected_spell(graph, position)
        slots, announced, complete = spell.announcement()
    except ValueError:
        return None
    # One ParticipantEvidence covers one declaration. A fused announcement
    # needs both local assignments and must go through SplitSpell.bind.
    if not complete or len(slots) != 1:
        return None
    (selector,) = announced
    edge = selector if cast else producer
    evidence, receipt = pending.participants, pending.cast_payment
    if not evidence:
        return None
    ((_, name),) = slots
    facts = pending.facts
    if (
        evidence.edge is not producer
        or (set(evidence.assignments) | set(evidence.pools)) - {name}
        or facts.get('caster', evidence.actor) != evidence.actor
        or (cast and facts.get('origin_player', evidence.actor) != evidence.actor)
    ):
        return False
    if not _identity(evidence.actor) or evidence.actor == 'you':
        return None

    # CR 601.2c precedes payment. A selection still needs its own stack
    # identity. A completed cast or result also needs the actual price.
    identity = facts.get('cast_id')
    paid: bool | None = True
    if receipt is not None:
        if not isinstance(receipt, CastPaymentTotal) or not receipt.matches(
            spell=producer.object_id, cast_id=identity, caster=evidence.actor
        ):
            return False
        identity = receipt.cast_id
    if producer is not selector:
        paid = spell.fixed_payment(receipt) if receipt else None
    if not _identity(identity):
        return None
    if facts.get('stack_identity', identity) != identity:
        return False
    uses = None
    slot = getattr(getattr(producer.printed_result, 'subject', None), 'origin', None)
    target = _identity(pending.facts.get('object'))
    if producer is selector:
        chosen = evidence.assignments.get(name)
        if not chosen or not target:
            return None
        if len(chosen) != 1 or chosen[0].identity != target:
            return False
    elif producer.result_index is not None and slot in evidence.assignments:
        if not target:
            return None
        uses = {(producer.result_index, 'subject'): (target,)}
    context = pending.context()
    eligible = graph.participants(
        edge,
        evidence.assignments,
        pools=evidence.pools,
        actor=evidence.actor,
        stack_identity=identity,
        uses=uses,
        context=context,
    ).possible
    # CR 608.2b. A supplied resolution snapshot affects all results of
    # the single-target spell, never its selection or cast.
    chosen = evidence.assignments.get(name, ())
    if producer.result_index is not None and isinstance(producer.declaration, SpellAbility) and len(chosen) == 1:
        (member,) = chosen
        if member.resolution is not None or member.identity in (context.resolution or {}):
            target_slot = named_participant(producer.declaration.targets[0])
            current = current_target(graph, edge, context, evidence.assignments, evidence.actor, target_slot, member)
            eligible = conjunction((eligible, current))
    return conjunction((eligible, paid))
