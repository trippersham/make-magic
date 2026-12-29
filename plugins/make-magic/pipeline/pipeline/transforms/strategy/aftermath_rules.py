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
    """A pending result alone cannot witness its spell's mandatory selection (CR 608.2b)."""
    from pipeline.transforms.strategy.ability_contract import SpellAbility

    declaration = producer.declaration
    if not isinstance(declaration, SpellAbility) or not producer.targets or producer.result_index is None:
        return True
    evidence, receipt = pending.participants, pending.cast_payment
    if not evidence or not receipt:
        return None
    if evidence.edge is not producer or not receipt.matches(
        spell=producer.object_id, cast_id=pending.facts.get('cast_id'), caster=evidence.actor
    ):
        return False
    uses = None
    slot = getattr(getattr(producer.printed_result, 'subject', None), 'origin', None)
    if slot in evidence.assignments:
        target = _identity(pending.facts.get('object'))
        if not target:
            return None
        uses = {(producer.result_index, 'subject'): (target,)}
    return graph.participants(
        producer,
        evidence.assignments,
        pools=evidence.pools,
        actor=evidence.actor,
        stack_identity=receipt.cast_id,
        uses=uses,
        context=pending.context(),
    ).possible
