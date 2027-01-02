"""Prove a cast offered by one resolving Ability without turning the offer into a cast."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from pipeline.transforms.strategy import immediate_exile, linked_exile, regulations
from pipeline.transforms.strategy import provision_regulation as terms
from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction
from pipeline.transforms.strategy.event_evidence import CastPaymentTotal, Observation
from pipeline.transforms.strategy.participant_assignments import Member

if TYPE_CHECKING:
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.event_evidence import Ability


@dataclass(frozen=True, slots=True)
class Opportunity:
    """Bind one proposed use to this resolution, never to a subsequent priority window."""

    decision: regulations.Decision
    window: str
    active: bool | None
    trigger: Observation | None = None


@dataclass(frozen=True, slots=True)
class Commander:
    """Prior casts count only this commander cast by this actor from command."""

    card: Member
    prior_casts: int | None


@dataclass(frozen=True, slots=True)
class Payment:
    """Evidence for the proposed cast after waiving just its printed mana cost.

    Supply additional obligations independently of the mana total. Adjustments
    describe this proposal, including reductions and nonmana ways of paying
    generic mana. No available mana pool or actual turn history is inferred.
    """

    action: regulations.Cast
    window: str
    receipt: CastPaymentTotal
    extras_paid: bool | None
    alternative: bool | None = False
    selected_x: int | None = 0
    additional_mana: int | None = 0
    reduction: int | None = 0
    # No election, a missing decision, or the actual components on this new
    # cast. The resolving spell's own payments can never pay for this one.
    optional: tuple[Observation, ...] | None = ()
    modifiers: tuple[Ability, ...] = ()

    def bound_to(self, offer: Opportunity) -> bool:
        return (
            self.action is offer.decision.action
            and self.window == offer.window
            and self.receipt.matches(spell=self.action.subject, cast_id=None, caster=self.action.actor)
        )

    def elected_cost(self, graph: CompiledGraph, position: int | None) -> bool | None:
        from pipeline.transforms.strategy.bargain_rules import paid

        choices = [
            edge
            for edge in graph.abilities
            if position is not None
            and edge.object_id == str(position)
            and edge.casting
            and edge.casting.kind == 'optional'
            and edge.output
            and edge.output.event == 'spell-cast'
        ]
        if not choices:
            return not self.optional
        if self.optional is None:
            return None
        if not self.optional:
            return True
        if len(choices) != 1 or choices[0].keyword_rule != 'bargain':
            return None
        cast = choices[0]
        # The self port names a deck position. Check the offered identity
        # before projecting receipts onto that port for the shared price check.
        payments = []
        for part in self.optional:
            total = part.cast_payment
            if total is not None:
                if not isinstance(total, CastPaymentTotal) or total.spell != self.action.subject:
                    return False
                part = replace(part, cast_payment=replace(total, spell=cast.object_id))
            payments.append(part)
        spell = Observation(
            'spell-cast',
            {'object': cast.object_id, 'actor': 'you'},
            {},
            cast_payment=replace(self.receipt, spell=cast.object_id),
        )
        return paid(graph, cast, spell, elected=True, payments=payments, modifiers=self.modifiers)

    def qualifies(self, offer: Opportunity, tax: int | None, mandatory: str | None = '') -> bool | None:
        from pipeline.transforms.strategy.casting_costs import SelectedCost, mana_symbols

        if not self.bound_to(offer):
            return False
        if any(
            value is not None and (type(value) is not int or value < 0)
            for value in (self.selected_x, self.additional_mana, self.reduction)
        ):
            return False
        if mandatory is None:
            return None
        floor = 0
        if mandatory:
            minimum = SelectedCost(base_mana=mandatory, modes=(), additional=()).total_mana
            if minimum is None or self.additional_mana is None:
                return None
            if self.additional_mana < minimum:
                return False
            floor = sum(1 for symbol in mana_symbols(mandatory) if not symbol.isdecimal())
        total = (
            max(floor, tax + self.additional_mana - self.reduction)
            if tax is not None and self.additional_mana is not None and self.reduction is not None
            else None
        )
        return conjunction(
            (
                self.extras_paid,
                compare_values('eq', self.alternative, False),
                compare_values('eq', self.selected_x, 0, strict=True),
                compare_values('eq', self.receipt.mana_spent, total, strict=True),
            )
        )


@dataclass(frozen=True, slots=True)
class Result:
    """Retain eligibility when a player declines or a payment lacks evidence."""

    opportunity: Opportunity
    available: bool | None
    possible: bool | None
    command_tax: int | None
    cast: CastPaymentTotal | None
    additional_costs_waived: bool = False
    member: Commander | linked_exile.LinkedProposal | immediate_exile.ExiledProposal | None = None

    no_cast: bool | None = None
    # CR 406.3a. Only a proposed ordinary cast of a privately exiled
    # card can expose it this way. This precedes paying the spell's costs.
    reveals_face: bool | None = None

    @property
    def mana_cost_waived(self) -> bool:
        return self.cast is not None


def _commander(graph: CompiledGraph, decision: regulations.Decision, candidate: Commander) -> bool | None:
    action = decision.action
    if not isinstance(action, regulations.Cast):
        return False
    card = candidate.card
    position = card.position
    if position is not None and (type(position) is not int or not 0 <= position < len(graph._cards)):
        return False
    role = graph._cards[position].get('role') if position is not None else None
    return conjunction(
        (
            card.kind == 'object',
            compare_values('eq', role, 'commander'),
            compare_values('eq', card.identity, str(position)) if position is not None else None,
            compare_values('eq', card.identity, action.subject),
            compare_values('eq', card.token, False),
            compare_values('eq', card.owner, action.actor),
            compare_values('eq', card.zone, 'command'),
            compare_values('eq', decision.source.controller, action.actor),
            compare_values('eq', action.origin_player, action.actor),
        )
    )


def _trigger(graph: CompiledGraph, opportunity: Opportunity) -> bool | None:
    edge = opportunity.decision.regulation.edge
    seen = opportunity.trigger
    if not edge.trigger:
        return seen is None
    if seen is None:
        return None
    from pipeline.transforms.strategy.ability_resolution import _DAMAGE

    if edge.trigger.event in _DAMAGE:
        return graph.damage_listener(edge, seen)
    if seen.action not in (None, edge.source_id) or (seen.producer_key and not seen.completed):
        return False
    return seen.check(edge.trigger, holder=edge.object_id)


def evaluate(
    graph: CompiledGraph,
    opportunity: Opportunity,
    decisions: Sequence[regulations.Decision],
    member: Commander | linked_exile.LinkedProposal | immediate_exile.ExiledProposal,
    price: Payment | None,
    *,
    elected: bool | None,
    legal_spell: bool | None,
    prior: Sequence[tuple[regulations.Decision, int | None]] = (),
    bans: Sequence[regulations.BanEvidence] = (),
) -> Result:
    """Check the selected face, its origin and the actual offer before applying exceptions.

    legal_spell is independent evidence for the face and its casting requirements
    (including targets). It cannot override a prohibition or a failed payment.
    """
    d = opportunity.decision
    action = d.action
    rule = d.regulation.rule
    if not (
        isinstance(action, regulations.Cast)
        and isinstance(rule, terms.CastRule)
        and isinstance(rule.disposition, terms.AllowImmediate)
        and any(r is d for r in decisions)
    ):
        raise ValueError('Expected the selected immediate cast decision for this proposal')
    binding = rule.disposition.binding
    tax: int | None = 0
    if isinstance(binding, terms.Commander) and isinstance(member, Commander):
        match = _commander(graph, d, member)
        if member.prior_casts is None:
            tax = None
        elif type(member.prior_casts) is not int or member.prior_casts < 0:
            raise ValueError('Expected a nonnegative count of prior casts from command')
        else:
            tax = 2 * member.prior_casts
    elif isinstance(binding, terms.ExiledCard) and isinstance(member, immediate_exile.ExiledProposal):
        match = conjunction((member.window == opportunity.window, immediate_exile.qualifies(graph, d, member)))
    elif isinstance(binding, linked_exile.LinkedExile) and isinstance(member, linked_exile.LinkedProposal):
        match = conjunction(
            (
                opportunity.trigger is member.payment.pending.trigger,
                linked_exile.qualifies(graph, d, member, window=opportunity.window),
            )
        )
    else:
        raise ValueError('The proposed card must supply the evidence declared on this grant')
    position = member.card.position if member.card else None
    mandatory: str | None = ''
    if position is not None:
        from pipeline.transforms.strategy.casting_payments import additional_mana

        if type(position) is not int or not 0 <= position < len(graph._cards):
            return Result(opportunity, False, False, tax, None, member=member)
        mandatory = None if position in graph.incomplete else additional_mana(graph, str(position), selected=True)
    # The resolving grant supplies both origin and timing. Other prohibitions
    # and player-wide limits still bind this very same proposed action.
    owned = price is not None and price.bound_to(opportunity)
    if price and isinstance(member, immediate_exile.ExiledProposal) and price.receipt.cast_id == member.window:
        owned = False
    if price and isinstance(member, linked_exile.LinkedProposal) and price.receipt.cast_id in member.hand_cast_ids:
        owned = False
    permitted = regulations.resolve(
        graph,
        action,
        decisions,
        ordinary=True,
        timing=True,
        prior=prior,
        bans=bans,
        subject_position=position,
        mana_spent=price.receipt.mana_spent if price and owned else None,
    )
    available = conjunction(
        (
            bool(opportunity.window.strip()),
            d.source.resolution in (None, opportunity.window),
            opportunity.active,
            d.applicable,
            _trigger(graph, opportunity),
            match,
            legal_spell,
            permitted,
        )
    )
    paid = None
    if price:
        paid = (
            conjunction((price.qualifies(opportunity, tax, mandatory), price.elected_cost(graph, position)))
            if owned
            else False
        )
    possible = conjunction((available, elected, paid))
    # A foreign receipt disproves this attempted binding, not the possibility
    # that the player actually cast the spell using a different receipt.
    no_cast = None
    if possible is not None and (elected is False or available is False or owned):
        no_cast = not possible
    return Result(
        opportunity,
        available,
        possible,
        tax,
        price.receipt if price and possible is True else None,
        member=member,
        no_cast=no_cast,
        reveals_face=(
            conjunction((available, elected)) if isinstance(binding, terms.ExiledCard) and binding.face_down else None
        ),
    )


def compatible_payments(results: Sequence[Result]) -> bool | None:
    """Each cast needs its own receipt, enabling payment and chosen exile occurrence."""
    payments: list[linked_exile.Payment] = []
    receipts: set[str] = set()
    exiles: set[tuple[str, str]] = set()
    seen: set[tuple[int, int, int]] = set()
    hand_casts: set[str] = set()
    for result in results:
        offer = result.opportunity
        proof = (id(offer), id(result.member), id(result.cast))
        if proof in seen:
            continue
        seen.add(proof)
        if result.cast:
            if result.cast.cast_id in receipts:
                return False
            receipts.add(result.cast.cast_id)
            if isinstance(result.member, (linked_exile.LinkedProposal, immediate_exile.ExiledProposal)):
                occurrence = result.member.occurrence
                if occurrence is not None:
                    key = (result.cast.spell, occurrence)
                    if key in exiles:
                        return False
                    exiles.add(key)
        if isinstance(result.member, linked_exile.LinkedProposal):
            price = result.member.payment
            hand_casts.update(result.member.hand_cast_ids)
            if price.resolution not in (None, offer.window) or any(price.same_trigger(other) for other in payments):
                return False
            payments.append(price)
    if receipts & hand_casts:
        return False
    return conjunction(result.possible for result in results)
