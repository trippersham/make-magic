"""Evidence for one linked card during resolution of a triggered cast offer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from pipeline.transforms.strategy import ability_participants as p
from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction
from pipeline.transforms.strategy.fragments import compile_fragment
from pipeline.transforms.strategy.result_references import ResultName

if TYPE_CHECKING:
    from pipeline.transforms.strategy.ability_contract import Ability
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.event_evidence import Ability as Edge
    from pipeline.transforms.strategy.event_evidence import Observation
    from pipeline.transforms.strategy.participant_assignments import CandidatePool, Member
    from pipeline.transforms.strategy.regulations import Decision


class LibrarySource(p.Closed):
    """Name the library exile result on another ability of this holder."""

    ability: ResultName
    result: ResultName


class LinkedExile(p.Closed):
    """Offer one card from a library deposit or a previous payment of this trigger."""

    kind: Literal['linked-exile']
    actor: Literal['trigger-caster']
    library: LibrarySource
    payment: ResultName
    exclude: Literal['current-payment']
    card_filter: p.Fragment


def binding_of(result: object) -> LinkedExile | None:
    from pipeline.transforms.strategy.ability_events import RuleResult
    from pipeline.transforms.strategy.provision_regulation import AllowImmediate, CastRule

    if isinstance(result, RuleResult) and isinstance(result.rule, CastRule):
        offer = result.rule.disposition
        if isinstance(offer, AllowImmediate) and isinstance(offer.binding, LinkedExile):
            return offer.binding
    return None


def validate(binding: LinkedExile, ability: Ability, index: int) -> None:
    """Resolve the local result price separately from any surviving exile (CR 118.11-12)."""
    from pipeline.transforms.strategy import ability_contract as ac
    from pipeline.transforms.strategy import ability_events as ev

    if not isinstance(ability, ac.TriggeredAbility) or not all(
        isinstance(route, ac.Trigger) and route.match.event == 'spell-cast' for route in ability.triggers
    ):
        raise ValueError('A trigger-caster offer requires a spell cast')
    effect = ability.effects[index]
    prices = [e for e in ability.effects[:index] if e.result_id == binding.payment]
    if (
        binding_of(effect) is not binding
        or binding.library.ability == ability.id
        or effect.payment != binding.payment
        or effect.after
        or len(prices) != 1
        or not isinstance(price := prices[0], ev.ObjectResult)
        or price.event != 'card-exiled'
        or price.mode != effect.mode
        or (price.line or ability.line) != (effect.line or ability.line)
        or price.optional is not False
        or price.payment
        or price.after
        or not isinstance(price.subject, p.Ref)
        or price.subject.origin != 'trigger'
        or price.subject.via
        or price.subject.role not in (None, 'subject')
    ):
        raise ValueError('Link payment to the mandatory exile of this triggering spell')
    compile_fragment(binding.card_filter)


@dataclass(frozen=True, slots=True)
class Deposit:
    """Proposed move and its actual disposition. An exile occurrence ends on leaving exile."""

    edge: Edge
    incarnation: str | None
    pending: Observation
    destination: p.Zone | None
    occurrence: str | None


@dataclass(frozen=True, slots=True)
class LibraryDeposit(Deposit):
    resolved: bool | None
    members: tuple[Member, ...]
    pool: CandidatePool | None


@dataclass(frozen=True, slots=True)
class Payment(Deposit):
    started: bool | None
    # One trigger resolution can pay for one offer. A holder incarnation
    # can span many different resolutions and is not this identifier.
    resolution: str | None = None

    @property
    def cast_id(self) -> str | None:
        """The hand cast named by the trigger or its receipts. _paid checks agreement."""
        move = self.pending
        trigger = move.trigger
        for event in (trigger, move):
            if event is not None:
                if event.cast_payment is not None:
                    return event.cast_payment.cast_id
                if event.facts.get('cast_id') is not None:
                    return event.facts['cast_id']
        return None

    def same_trigger(self, other: Payment) -> bool:
        """Shared evidence identifies one trigger even across relabelled windows."""
        return self.edge is other.edge and (
            self.pending is other.pending
            or (self.pending.trigger is not None and self.pending.trigger is other.pending.trigger)
            or (self.cast_id is not None and self.cast_id == other.cast_id)
            or (self.occurrence is not None and self.occurrence == other.occurrence)
        )


@dataclass(frozen=True, slots=True)
class LinkedProposal:
    """A single proposed card and the exile occurrence it still occupies.

    The card identity follows the physical card. Its occurrence changes with
    each exile, independently of the incarnation of the ability holder.
    """

    payment: Payment
    deposit: LibraryDeposit | Payment
    card: Member
    occurrence: str | None

    @property
    def hand_cast_ids(self) -> tuple[str, ...]:
        """Only hand spells can supply these payments. An offered cast starts in exile."""
        return tuple(
            identity
            for item in (self.payment, self.deposit)
            if isinstance(item, Payment) and (identity := item.cast_id) is not None
        )


def _move(graph: CompiledGraph, deposit: Deposit) -> bool | None:
    """Check both ports. A compatible pending move alone cannot prove its trigger."""
    edge = deposit.edge
    trigger = deposit.pending.trigger
    if not edge.trigger or not edge.output or edge.output.event != 'card-exiled':
        return False
    valid, pending = graph.bind_pending(edge, deposit.pending)
    return conjunction(
        (
            valid,
            trigger.check(edge.trigger, holder=edge.object_id) if trigger else None,
            pending.facts.get('destination') in (None, 'exile'),
            pending.facts.get('amount', 1) == 1,
        )
    )


def _paid(graph: CompiledGraph, price: Edge, payment: Payment) -> bool | None:
    """Check initiation by the caster with the same spell, regardless of its later controller."""
    from pipeline.transforms.strategy.combat_events import _identity

    if payment.edge is not price:
        return False
    move = payment.pending
    trigger = move.trigger
    facts = trigger.facts if trigger else {}
    actor = _identity(facts.get('actor'))
    owner = move.facts.get('object_owner')
    cast_id = move.facts.get('cast_id')
    receipts = [r for r in (trigger.cast_payment if trigger else None, move.cast_payment) if r is not None]
    if receipts:
        first = receipts[0]
        if not first.matches(spell=facts.get('object'), cast_id=facts.get('cast_id', cast_id), caster=actor):
            return False
        if cast_id is not None and cast_id != first.cast_id:
            return False
        if any(r != first for r in receipts):
            return False
    hand = facts.get('origin_player') if facts.get('origin') == 'hand' else None
    return conjunction(
        (
            _move(graph, payment),
            compare_values('eq', payment.started, True),
            compare_values('eq', _identity(move.facts.get('object')), _identity(facts.get('object'))),
            compare_values('eq', _identity(move.facts.get('actor')), actor),
            compare_values('eq', owner, facts.get('object_owner')) if owner is not None else True,
            compare_values('eq', _identity(facts.get('caster', actor)), actor),
            compare_values('eq', _identity(move.facts.get('caster', actor)), actor),
            compare_values('eq', _identity(hand), actor) if hand is not None else True,
            compare_values('eq', facts.get('cast_id'), cast_id) if cast_id is not None else True,
            compare_values('eq', facts.get('cast', True), True),
        )
    )


def library_source(link: LibrarySource, grant: Edge, edge: Edge) -> tuple[str, int] | None:
    """Resolve the selection and result on a candidate edge of the same holder."""
    slot = edge.selection_id
    if (
        not slot
        or edge.result_index is None
        or edge.object_id != grant.object_id
        or edge.position != grant.position
        or not edge.declaration
        or edge.declaration.id != link.ability
        or not edge.printed_result
        or edge.printed_result.result_id != link.result
        or not edge.output
        or edge.output.origin != 'library'
    ):
        return None
    return slot, edge.result_index


def _library(
    graph: CompiledGraph, link: LibrarySource, grant: Edge, deposit: LibraryDeposit, card: Member
) -> bool | None:
    """One actual exile must belong to the named producer's checked library prefix."""
    edge = deposit.edge
    if not any(edge is e for e in graph.abilities):
        return False
    source = library_source(link, grant, edge)
    if source is None:
        return False
    slot, index = source
    facts = deposit.pending.facts
    identity = facts.get('object')
    if identity is not None and not isinstance(identity, str):
        return False
    assignment = graph.participants(
        edge,
        {slot: deposit.members},
        pools={slot: deposit.pool} if deposit.pool else None,
        uses={(index, 'subject'): (identity,)} if identity else None,
    )
    selected = next((m for m in deposit.members if m.identity and m.identity == identity), None)
    return conjunction(
        (
            _move(graph, deposit),
            compare_values('eq', deposit.resolved, True),
            assignment.possible,
            compare_values('eq', selected.owner, facts.get('actor')) if selected else None,
            compare_values('eq', selected.position, card.position, strict=True)
            if selected and selected.position is not None
            else True,
            compare_values('eq', selected.facts.get('library_rank'), facts.get('library_rank')) if selected else None,
        )
    )


def qualifies(
    graph: CompiledGraph, decision: Decision, proposal: LinkedProposal, *, window: str | None = None
) -> bool | None:
    """Prove one candidate, leaving the cast, window and remaining costs to the caller.

    A redirected payment can enable the offer. Only a card that actually went to
    exile and stayed there can supply the other half of the link (CR 607.2a).
    """
    from pipeline.transforms.strategy.regulations import Cast

    grant = decision.regulation
    binding = binding_of(grant.edge.printed_result)
    if binding is None or not isinstance(decision.action, Cast):
        raise ValueError('Expected a linked cast regulation')
    bound = grant.bind(graph, decision.action, decision.source)
    (price,) = graph.dependency_roles(grant.edge)['payment']
    if price is None:
        return None
    payment, deposit, card = proposal.payment, proposal.deposit, proposal.card
    # Source, payment and the resolving opportunity describe a single offer.
    # A different hand spell must come from a different trigger and cast.
    resolutions = {r for r in (window, decision.source.resolution, payment.resolution) if r is not None}
    if len(resolutions) > 1:
        return False
    if isinstance(deposit, LibraryDeposit):
        member = _library(graph, binding.library, grant.edge, deposit, card)
    else:
        if deposit.resolution in resolutions or payment.same_trigger(deposit):
            return False
        member = _paid(graph, price, deposit)
    owner = deposit.pending.facts.get('object_owner')
    if isinstance(deposit, Payment) and deposit.pending.trigger:
        owner = deposit.pending.trigger.facts.get('object_owner', owner)
    # A redirection need not have an exile receipt. An actual exile must
    # identify which occurrence this particular offer excludes.
    other = compare_values('ne', payment.occurrence, proposal.occurrence)
    if payment.destination not in (None, 'exile') and payment.occurrence is None:
        other = True
    return conjunction(
        (
            bound.applicable,
            _paid(graph, price, payment),
            compare_values('eq', decision.action.actor, payment.pending.facts.get('actor')),
            member,
            compare_values('eq', payment.incarnation, deposit.incarnation),
            compare_values('eq', deposit.destination, 'exile'),
            compare_values('eq', deposit.occurrence, proposal.occurrence),
            other,
            compare_values('eq', owner, card.owner) if owner and card.owner else True,
            compare_values('ne', payment.pending.facts.get('object'), card.identity),
            compare_values('eq', deposit.pending.facts.get('object'), card.identity),
            compare_values('eq', decision.action.subject, card.identity),
            compare_values('eq', card.zone, 'exile'),
            card.kind == 'object',
            compare_values('eq', card.token, False),
            compile_fragment(binding.card_filter)(card.resolution or {}),
        )
    )
