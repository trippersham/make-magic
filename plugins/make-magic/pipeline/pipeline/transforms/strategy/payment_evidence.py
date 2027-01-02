"""Keep a payment on the right source, payer, zone and unit."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from pipeline.transforms.strategy.action_values import ActionValues
from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.payment_expressions import PaymentChoice, RepeatedExile

if TYPE_CHECKING:
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.event_evidence import Ability, Observation


def payment_seat(proposals: Sequence[Observation], seat: str | None = None) -> tuple[bool, str | None]:
    """Only a named life payer identifies a seat. A result's recipient has no such role."""
    for proposal in proposals:
        if proposal.event != 'life-loss-drain':
            continue
        if proposal.facts.get('controller') not in (None, proposal.facts.get('actor')):
            return False, None
        payer = proposal.facts.get('object')
        if payer is None or payer in ('you', 'opponent', 'player'):
            continue
        if not isinstance(payer, str) or not payer.strip() or seat not in (None, payer):
            return False, None
        seat = payer
    return True, seat


@dataclass(frozen=True)
class CastEvidence:
    """Facts common to a single proposed cast. An absent total never asserts a zero spend."""

    caster: str | None
    mana_spent: int | None


def cast_identity(
    spell: str | None,
    occurrence: Observation | None,
    proposals: Sequence[Observation],
    choices: Sequence[ActionValues] = (),
) -> CastEvidence | None:
    """Unify cast witnesses. Return None only for a contradiction.

    Only a payment can identify the payer through its life-loss recipient.

    The result can name a recipient instead of the spell. Its actor is relative
    to the source, while the caster and the actor of a bound X choice name a seat.
    """
    from pipeline.transforms.strategy.event_evidence import CastPaymentTotal

    # A standalone payment is still a proposal. Only an independently
    # supplied result may name a controller other than the payer.
    evidence = (occurrence, *proposals) if occurrence is not None else proposals
    identities: dict[str, str] = {}
    for field in ('cast_id', 'caster'):
        for item in evidence:
            value = item.facts.get(field)
            if value is None:
                continue
            if not isinstance(value, str) or not value.strip() or identities.setdefault(field, value) != value:
                return None
    if CANONICAL:
        compatible, seat = payment_seat(proposals, identities.get('caster'))
        if not compatible:
            return None
        if seat is not None:
            identities['caster'] = seat
    # A cast has a single selected price. Each variable belongs to its
    # component of that price. Later effects may change effective X without
    # changing the choice made when paying.
    chosen: dict[int | None, int] = {}
    for choice in choices:
        if CANONICAL:
            if choice.price != choices[0].price:
                return None
            x = choice.chosen_x
            if x is not None and chosen.setdefault(choice.additional_index, x) != x:
                return None
        if identities.setdefault('cast_id', choice.identity) != choice.identity:
            return None
        if identities.setdefault('caster', choice.actor) != choice.actor:
            return None
    totals = [item.cast_payment for item in evidence]
    totals.extend(choice.payment for choice in choices)
    spent = None
    for receipt in totals:
        if receipt is None:
            continue
        if not isinstance(receipt, CastPaymentTotal) or not receipt.matches(
            spell=spell, cast_id=identities.get('cast_id'), caster=identities.get('caster')
        ):
            return None
        identities.update(cast_id=receipt.cast_id, caster=receipt.caster)
        if receipt.mana_spent is not None:
            if spent is not None and receipt.mana_spent != spent:
                return None
            spent = receipt.mana_spent
    if any(p.facts.get('controller') not in (None, p.facts.get('actor')) for p in proposals):
        return None
    return CastEvidence(identities.get('caster'), spent)


def cast_bound(edge: Ability) -> bool:
    """Prices paid while casting, including keyword costs observed by a later trigger.

    A triggered follow-up to a cast need not have kind spell. Replicate
    and offspring carry the spell's additional price on that follow-up.
    An offer paid during resolution has its own payment identity instead.
    """
    return edge.casting is not None or bool(
        edge.keyword_rule and (edge.kind == 'spell' or edge.keyword_rule in ('replicate', 'offspring', 'miracle'))
    )


def bind_activation(
    graph: CompiledGraph, uses: Sequence[tuple[Ability, Observation]]
) -> tuple[bool, str | None, ActionValues | None]:
    """Unify only supplied evidence of the activation behind these payments and results.

    Identity of a printed activation alone does not prove a second use paid
    for this one. An unnamed possibility is valid without a turn history.
    """
    identity = None
    actor = None
    choice = None
    for edge, item in uses:
        use = item.announcement
        if isinstance(use, ActionValues) and use.identity_field == 'activation_id' and use.owns(graph, edge):
            if identity is not None and identity != use.identity:
                return False, None, None
            if actor is not None and actor != use.actor:
                return False, None, None
            if choice is not None and use.chosen_x is not None and choice.chosen_x != use.chosen_x:
                return False, None, None
            identity, actor = use.identity, use.actor
            if use.chosen_x is not None:
                choice = use
        supplied = item.facts.get('activation_id')
        if supplied is not None:
            if not isinstance(supplied, str) or not supplied.strip() or identity not in (None, supplied):
                return False, None, None
            identity = supplied
        # The result can affect someone else. Only payments supply the payer.
        if edge.payment_component:
            payer = item.facts.get('actor')
            if payer is not None:
                if actor is not None and actor != payer:
                    return False, None, None
                actor = payer
    seat = actor if actor not in ('you', 'opponent', 'player', 'either') else None
    compatible, seat = payment_seat([item for edge, item in uses if edge.payment_component], seat)
    return compatible, seat, choice


def with_activation_choice(
    graph: CompiledGraph, edge: Ability, proposal: Observation, choice: ActionValues
) -> Observation:
    """Fill an absent choice only for a component of this reconciled activation."""
    if not choice.owns(graph, edge):
        return proposal
    use = proposal.announcement
    if use is None:
        return replace(proposal, announcement=choice)
    if isinstance(use, ActionValues) and use.owns(graph, edge) and use.chosen_x is None:
        return replace(proposal, announcement=replace(use, chosen_x=choice.chosen_x))
    return proposal


def with_payer(proposal: Observation, payer: str | None) -> Observation:
    """Use the reconciled casting seat without overwriting local evidence."""
    if not CANONICAL or payer is None or proposal.cast_payment or proposal.facts.get('caster') is not None:
        return proposal
    return replace(proposal, facts=dict(proposal.facts, caster=payer))


def _payer_zone(edge: Ability, proposal: Observation, choice: ActionValues | None, payer: str | None) -> bool | None:
    """For a card from the payer's hand or graveyard, compare supplied owner and zone evidence."""
    facts = proposal.facts
    checks: list[bool | None] = []
    if choice and choice.actor not in ('you', 'opponent', 'either', 'player') and payer is None:
        payer = choice.actor
    # A card payment from hand or graveyard excludes token objects.
    if facts.get('token') is not None or edge.keyword_rule == 'delve':
        checks.append(compare_values('eq', facts.get('token', False), False, strict=True))
    if edge.keyword_rule == 'delve':
        # The component contributes one card from this payer's graveyard.
        # Enforce this at observation time, even without a spell allocation.
        if all(facts.get(key) is None for key in ('object_owner', 'owner', 'origin_player')):
            checks.append(None)
        checks.append(facts.get('destination') in (None, 'exile'))
    if cast_bound(edge):
        # The spell has left the hand. Activations such as cycling can discard their own source.
        checks.append(compare_values('ne', facts.get('object'), edge.object_id))
        if proposal.cast_payment:
            payer = proposal.cast_payment.caster
        elif not choice and payer is None:
            payer = facts.get('caster')

    # Ownership can be relative or name a seat. Compare named owners with
    # each other and the origin zone even if the payer's seat is still unknown.
    actor = edge.output.actor if edge.output and edge.output.actor != 'either' else facts.get('actor')
    zone_owner = facts.get('origin_player')
    if zone_owner is not None:
        checks.append(compare_values('eq', zone_owner, payer))
    for key in ('owner', 'object_owner'):
        owner = facts.get(key)
        if owner in ('you', 'opponent'):
            checks.append(compare_values('eq', owner, actor))
        elif owner is not None:
            checks.append(compare_values('eq', owner, payer))
            if zone_owner is not None:
                checks.append(compare_values('eq', owner, zone_owner))
            else:
                zone_owner = owner
    return conjunction(checks)


def bind_payer(graph: CompiledGraph, edge: Ability, proposal: Observation) -> tuple[bool, str | None]:
    """Compare the original offer before a selected object's controller is projected onto the Event."""
    if not CANONICAL or not edge.payment_component:
        return True, None
    if edge.kind == 'activated':
        compatible, seat, _ = bind_activation(graph, [(edge, proposal)])
        return compatible, seat

    # A cost can itself trigger a listener before any dependent result is
    # queried. Reconcile the cast here even for payments with no zone selector.
    use = proposal.announcement
    choice = use if isinstance(use, ActionValues) and use.owns(graph, edge) else None
    if cast_bound(edge):
        choices = (choice,) if choice and choice.identity_field == 'cast_id' else ()
        identity = cast_identity(edge.object_id, None, (proposal,), choices)
        return (False, None) if identity is None else (True, identity.caster)
    return payment_seat((proposal,))


def eligible(graph: CompiledGraph, edge: Ability, proposal: Observation, *, payer: str | None = None) -> bool | None:
    """A holder can supply the participant. Do not ignore conflicting facts about it."""
    port = edge.output
    if not CANONICAL or not edge.payment_component or not port:
        return True
    facts = proposal.facts
    if port.event == 'discard' or (port.event == 'card-exiled' and port.origin in ('graveyard', 'hand')):
        use = proposal.announcement
        choice = use if isinstance(use, ActionValues) and use.owns(graph, edge) else None
        return _payer_zone(edge, proposal, choice, payer)
    if port.subject != 'self' or port.event not in (
        'became-tapped',
        'permanent-returned',
        'permanent-sacrificed',
        'counter-removed',
        'counter-placed',
    ):
        return True

    # For a selected permanent the selection establishes control and
    # origin. A printed self cost supplies these roles on its own.
    actor = port.actor if port.actor != 'either' else facts.get('actor')
    if actor in ('either', 'player'):
        actor = None
    expected: dict[str, object] = {'origin': 'battlefield', 'object_controller': actor, 'controller': actor}
    if port.event == 'became-tapped':
        expected['tapped'] = False
    return conjunction(
        [
            compare_values('eq', facts[key], value, strict=True)
            for key, value in expected.items()
            if facts.get(key) is not None
        ]
    )


def excluded_by_choice(edge: Ability, choice: ActionValues) -> bool:
    """On a reconciled cast only, exclude unchosen modes, prices and their dependent results."""
    if edge.mode is not None and edge.mode not in choice.price.modes:
        return True
    if not edge.payment_id or not edge.casting:
        return False
    if edge.casting.kind == 'optional':
        return choice.pay_optional is False
    # Paying mana instead of life excludes the payment Event. Both
    # alternatives can still buy the same result.
    return bool(
        edge.payment_component
        and edge.cost
        and isinstance(edge.cost.additional, PaymentChoice)
        and choice.choice == 'mana'
    )


def symbolic_price(graph: CompiledGraph, edge: Ability, proposal: Observation) -> tuple[bool | None, int | None]:
    """Only the chosen price can produce its payment Event. A later change to X cannot reprice it."""
    payment = edge.cost.additional if edge.cost else None
    if payment is None:
        return True, None
    use = proposal.announcement
    if not isinstance(use, ActionValues) or not use.owns(graph, edge):
        return None, None
    if isinstance(payment, PaymentChoice):
        (price,) = use.price.additional
        return price.life is not None, price.life
    if isinstance(payment, RepeatedExile):
        # The selected group supplies N independently of the target limit X.
        return use.pay_optional, None
    return compare_values('gt', use.chosen_x, 0, strict=True), use.chosen_x


def with_choice(
    graph: CompiledGraph, effect: Ability, result: Observation, edge: Ability, proposal: Observation
) -> Observation:
    """After same_cast, share the result's choice only with its own symbolic price."""
    use = result.announcement
    if (
        not isinstance(use, ActionValues)
        or not use.owns(graph, effect)
        or edge.declaration is not effect.declaration
        or edge.casting != effect.casting
    ):
        return proposal
    local = proposal.announcement
    if local is not None:
        if (
            isinstance(local, ActionValues)
            and local.owns(graph, edge)
            and local.additional_index == use.additional_index
            and local.chosen_x is None
            and use.chosen_x is not None
        ):
            return replace(proposal, announcement=replace(local, chosen_x=use.chosen_x))
        return proposal
    # Payment and result can cite different lines. Bind on the component
    # without rewriting the caller's proposal or borrowing a sibling choice.
    return replace(proposal, announcement=replace(use, edge=edge, payment=proposal.cast_payment or use.payment))


def fixed_unit(edge: Ability) -> bool:
    """A unit contribution or self payment binds one object without an authored count.

    A counter price is singular only if the activation proof verified
    its singular citation. A variable or unbound price has no default.
    """
    port = edge.output
    if not CANONICAL or not edge.payment_component or not port:
        return False
    if edge.keyword_rule in ('delve', 'improvise', 'convoke'):
        return True
    if port.subject != 'self':
        return False
    if port.event == 'counter-removed':
        return bool(edge.payment_evidence and edge.payment_evidence.counter_on_self)
    return port.event in ('became-tapped', 'permanent-sacrificed', 'permanent-returned', 'card-exiled', 'discard')
