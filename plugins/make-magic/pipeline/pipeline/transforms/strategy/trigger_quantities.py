"""Verify a quantity on one proposed result before any replacement applies."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy import ability_participants as p
from pipeline.transforms.strategy.ability_resolution import _DAMAGE
from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction
from pipeline.transforms.strategy.combat_events import _identity as player_identity
from pipeline.transforms.strategy.combat_events import _supplier_matches
from pipeline.transforms.strategy.command_holders import CommandObservation
from pipeline.transforms.strategy.damage_rules import DamageLife, PreventionReceipt, life_evidence, listens
from pipeline.transforms.strategy.event_evidence import Ability, Observation
from pipeline.transforms.strategy.participant_assignments import _side, selected_target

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


def _life_amount(
    graph: CompiledGraph, edge: Ability, incoming: Observation, actor: str | None, holder: str | None
) -> tuple[bool | None, int | None]:
    """Read the surviving life change. A pending offer cannot supply its own completion."""
    port = edge.trigger
    assert port
    facts = incoming.facts
    amount = facts.get('amount')
    if (
        not incoming.completed
        or incoming.pending_damage
        or incoming.cast_payment is not None
        or incoming.event != port.event
        or incoming.action not in (None, edge.source_id, incoming.cause)
        or (amount is not None and (type(amount) is not int or amount <= 0))
    ):
        return False, None
    player = player_identity(facts.get('object'))
    checks = [
        _identity(player),
        compare_values('gt', amount, 0, strict=True),
        replace(incoming, action=edge.source_id).check(port, holder=holder),
    ]
    if actor is not None:
        checks.append(_side(port.actor, player, actor))
    if facts.get('quantity') is not None:
        checks.append(type(facts['quantity']) is int and compare_values('eq', facts['quantity'], amount, strict=True))
    producer = None
    if incoming.producer_key is not None:
        producer = next((a for a in graph.abilities if a.key == incoming.producer_key), None)
        if not producer or producer.source_id != incoming.cause or not graph._available(producer):
            return False, None
    parent = incoming.trigger
    output = producer.output if producer else None
    if producer and output and output.event == incoming.event and not isinstance(incoming, DamageLife):
        # A printed life effect can itself be triggered by damage.
        checks.append(_supplier_matches(edge, incoming, (producer, output)))
    elif isinstance(incoming, DamageLife) or (parent and parent.event in ('damage-dealt', 'combat-damage-dealt')):
        checks.append(life_evidence(graph, edge, producer, incoming))
    elif producer and output:
        checks.append(
            parent is not None
            and parent.completed
            and parent.producer_key == producer.key
            and parent.event == output.event == 'life-total-set'
        )
    elif producer:
        # An exchange supplies both changes without a primary output.
        from pipeline.transforms.strategy.provision_exchange import ExchangeLife

        checks.append(any(p.edge is producer and isinstance(p.rule, ExchangeLife) for p in graph.provisions))
    if producer is None and edge.trigger_from:
        checks.append(None)
    return conjunction(checks), amount


def _supply(
    graph: CompiledGraph, edge: Ability, incoming: Observation, actor: str | None, holder: str | None
) -> tuple[bool | None, int | None]:
    """An occurrence supplies its own value. A cast also has to own the payment."""
    read = edge.trigger_amount
    assert read and edge.trigger
    facts = incoming.facts
    checks: list[bool | None] = [_identity(facts.get('object'))]
    if read.property == 'amount':
        if edge.trigger.event in ('life-loss-drain', 'lifegain'):
            return _life_amount(graph, edge, incoming, actor, holder)
        # A completed receipt names its producer. Only a separately bound
        # observation requires the caller to identify this listening action.
        # A static amount read can bind a nonnegative literal without
        # establishing that a hit occurred. This is true of either damage
        # Event. Explicit combat observations and receipts still need a hit.
        literal = (
            incoming.event in ('damage-dealt', 'combat-damage-dealt')
            and not incoming.completed
            and 'combat' not in facts
            and 'occurrence' not in facts
        )
        checks.append(listens(graph, edge, incoming, literal=literal))
        if not incoming.completed and incoming.event != 'damage-prevented' and not incoming.action:
            checks.append(None)
        checks.extend((_identity(facts.get('dealer')), incoming.cast_payment is None))
        if edge.trigger.subject == 'player':
            checks.append(compare_values('eq', facts.get('victim_type'), 'player'))
        amount = facts.get('amount')
    else:
        checks.append(incoming.check(edge.trigger, holder=holder))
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


def _dealer_controller(incoming: Observation | None, result: Observation, actor: str | None) -> bool | None:
    """An opposing side may contain multiple players. Never pick one from the result."""
    if incoming is None:
        return None
    facts = incoming.controller_facts(result.resolution) if isinstance(incoming, PreventionReceipt) else incoming.facts
    side = facts.get('dealer_controller')
    controller = player_identity(facts.get('dealer_controller_id'))
    recipient = player_identity(result.facts.get('object'))
    target_side = result.facts.get('actor')
    checks = [
        compare_values('eq', result.facts.get('victim_type'), 'player'),
        compare_values('eq', recipient, controller),
        None if 'either' in (side, target_side) else compare_values('eq', target_side, side),
    ]
    for affiliation, identity in ((side, controller), (target_side, recipient)):
        if affiliation not in (None, 'either'):
            checks.append(affiliation in ('you', 'opponent'))
            if actor is not None:
                checks.append(_side(affiliation, identity, actor))
    if controller is not None:
        checks.append(controller not in incoming.objects and controller != facts.get('dealer'))
    return conjunction(checks)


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
    # Direct queries can supply the selection separately. During replacement
    # the result already carries it. Both paths must describe the same action.
    bound = result.participants
    if bound is not None:
        if (
            bound.edge is not edge
            or (assignments is not None and assignments != bound.assignments)
            or (pools is not None and pools != bound.pools)
            or (actor is not None and actor != bound.actor)
        ):
            return QuantityEvidence(edge, incoming, result, False, None)
        assignments, pools, actor = bound.assignments, bound.pools, bound.actor
    holder = result.holder.identity if isinstance(result, CommandObservation) else edge.object_id
    valid, amount = _supply(graph, edge, incoming, actor, holder) if incoming else (None, None)
    recipient = result.facts.get('object')
    checks = [
        valid,
        result.binds(graph, edge, actor) if isinstance(result, CommandObservation) else True,
        result.producer_key in (None, edge.key),
        result.trigger is incoming if incoming and result.trigger else None,
        result.action == edge.source_id if result.action else None,
        result.cause == edge.source_id if result.cause else True,
        compare_values('eq', result.facts.get('source'), holder),
        result.check(edge.output, holder=holder, producer=True),
        _identity(recipient),
    ]
    if (
        incoming
        and edge.trigger.event in ('life-loss-drain', 'lifegain')
        and edge.trigger.actor == edge.output.actor == 'you'
        and edge.output.subject == 'player'
    ):
        checks.append(compare_values('eq', recipient, incoming.facts.get('object')))
    if isinstance(incoming, PreventionReceipt) and edge.prevention_from is not None and incoming.scope:
        protected = incoming.scope.protected
        if actor is not None:
            checks.append(compare_values('eq', actor, protected))
        actor = protected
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
        if subject.role == 'source' and subject.via == 'controller' and edge.trigger.event in _DAMAGE:
            checks.append(_dealer_controller(incoming, result, actor))
        else:
            checks.append(compare_values('eq', recipient, incoming.facts.get('object') if incoming else None))
    elif isinstance(subject, p.Ref) and subject.origin == 'you':
        checks.append(compare_values('eq', result.facts.get('actor'), 'you'))
        if actor is not None:
            checks.append(compare_values('eq', recipient, actor))
    elif isinstance(subject, p.Ref) and subject.origin == 'self':
        checks.append(compare_values('eq', recipient, edge.object_id))
    elif isinstance(subject, p.Ref) and isinstance(recipient, str):
        uses[edge.result_index, role] = (recipient,)
    if bound is not None:
        checks.append(selected_target(graph, edge, result))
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
