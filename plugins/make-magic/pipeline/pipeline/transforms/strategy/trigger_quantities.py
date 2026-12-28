"""Verify a quantity on one proposed result before any replacement applies."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy import ability_participants as p
from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction
from pipeline.transforms.strategy.event_evidence import Ability, Observation
from pipeline.transforms.strategy.participant_assignments import _side

if TYPE_CHECKING:
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.participant_assignments import CandidatePool, Member


@dataclass(frozen=True)
class QuantityEvidence:
    """Retain the dependency even if the supplying occurrence lacks a value."""

    edge: Ability
    trigger: Observation | None
    result: Observation
    possible: bool | None
    amount: int | None


def _identity(value: object) -> bool | None:
    """The generic player domain in a static walk cannot identify a particular player."""
    return True if isinstance(value, str) and value.strip() and value != 'player' else None


def _supply(edge: Ability, incoming: Observation, actor: str | None) -> tuple[bool | None, int | None]:
    """An occurrence supplies its own value. A cast also has to own the payment."""
    read = edge.trigger_amount
    assert read and edge.trigger
    facts = incoming.facts
    checks: list[bool | None] = [_identity(facts.get('object'))]
    if read.property == 'amount':
        from pipeline.transforms.strategy.damage_rules import listens

        # A completed receipt names its producer. Only a separately bound
        # observation requires the caller to identify this listening action.
        checks.append(listens(edge, incoming))
        if not incoming.completed and incoming.event != 'damage-prevented' and not incoming.action:
            checks.append(None)
        checks.extend((_identity(facts.get('dealer')), incoming.cast_payment is None))
        if edge.trigger.subject == 'player':
            checks.append(compare_values('eq', facts.get('victim_type'), 'player'))
        amount = facts.get('amount')
    else:
        checks.append(incoming.check(edge.trigger, holder=edge.object_id))
        checks.append(incoming.action == edge.source_id if incoming.action else None)
        payment = incoming.cast_payment
        amount = payment.mana_spent if payment else None
        if payment:
            checks.extend(
                (
                    compare_values('eq', payment.cast_id, facts.get('cast_id')),
                    compare_values('eq', payment.spell, facts.get('object')),
                    compare_values('eq', payment.caster, facts.get('caster')),
                    _side(edge.trigger.actor, payment.caster, actor),
                )
            )
    checks.append(None if amount is None else type(amount) is int and compare_values('gte', amount, 0))
    return conjunction(checks), amount


def evaluate(
    graph: CompiledGraph,
    edge: Ability,
    incoming: Observation | None,
    result: Observation,
    *,
    assignments: Mapping[str, tuple[Member, ...]] | None,
    pools: Mapping[str, CandidatePool] | None,
    actor: str | None,
) -> QuantityEvidence:
    """A source citation can recur. The proposed result must cite this exact witness."""
    if not any(edge is candidate for candidate in graph.abilities):
        raise ValueError('The quantity must belong to this graph')
    effect = edge.printed_result
    if not (
        edge.trigger_amount
        and edge.trigger
        and edge.output
        and edge.result_index is not None
        and isinstance(effect, (ev.DamageResult, ev.PlacementResult, ev.CountedResult, ev.TokenResult))
    ):
        raise ValueError('Expected a result with a trigger quantity')
    valid, amount = _supply(edge, incoming, actor) if incoming else (None, None)
    recipient = result.facts.get('object')
    checks = [
        valid,
        result.producer_key in (None, edge.key),
        result.trigger is incoming if incoming and result.trigger else None,
        result.action == edge.source_id if result.action else None,
        result.cause == edge.source_id if result.cause else True,
        compare_values('eq', result.facts.get('source'), edge.object_id),
        result.check(edge.output, holder=edge.object_id, producer=True),
        _identity(recipient),
    ]
    if any(not any(suppliers) for suppliers in graph.dependency_roles(edge).values()):
        checks.append(None)
    uses: dict[tuple[int, str], tuple[str, ...]] = {}
    if isinstance(effect, ev.DamageResult):
        role, subject = 'recipient', effect.recipient
        dealer = result.facts.get('dealer')
        checks.append(_identity(dealer))
        if edge.dealer_from and isinstance(dealer, str):
            uses[edge.result_index, 'source'] = (dealer,)
    else:
        role, subject = 'subject', effect.subject
    # Both fields may cross the pending Event boundary. Neither may
    # contradict the other or fill a missing quantity on the supplier.
    for field in ('amount', 'quantity'):
        proposed = result.facts.get(field)
        if proposed is not None:
            checks.append(type(proposed) is int and compare_values('eq', proposed, amount, strict=True))
    if isinstance(subject, p.Player):
        if actor is not None and isinstance(recipient, str):
            checks.append(_side(subject.player, recipient, actor))
    elif isinstance(subject, p.Ref) and subject.origin == 'trigger':
        checks.append(compare_values('eq', recipient, incoming.facts.get('object') if incoming else None))
    elif isinstance(subject, p.Ref) and subject.origin == 'you':
        checks.append(compare_values('eq', result.facts.get('actor'), 'you'))
        if actor is not None:
            checks.append(compare_values('eq', recipient, actor))
    elif isinstance(subject, p.Ref) and subject.origin == 'self':
        checks.append(compare_values('eq', recipient, edge.object_id))
    elif isinstance(subject, p.Ref) and isinstance(recipient, str):
        uses[edge.result_index, role] = (recipient,)
    if uses:
        binding = graph.participants(
            edge,
            assignments or {},
            pools=pools,
            actor=actor,
            context=result.context(),
            uses=uses,
        )
        checks.append(binding.possible)
    possible = conjunction(checks)
    return QuantityEvidence(edge, incoming, result, possible, amount if possible else None)
