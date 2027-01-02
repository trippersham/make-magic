"""Keep a payment on the right source, payer, zone and unit."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from pipeline.transforms.strategy.action_values import ActionValues
from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction, disjunction
from pipeline.transforms.strategy.fragments import compile_fragment
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.payment_expressions import PaymentChoice, RepeatedExile

if TYPE_CHECKING:
    from pipeline.transforms.strategy.card_rules import Endpoint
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


def _alternative_price(edge: Ability) -> bool:
    """A static alternative price belongs to its own cast, including the nonmana payment."""
    from pipeline.transforms.strategy.ability_contract import StaticAbility
    from pipeline.transforms.strategy.ability_events import RuleResult
    from pipeline.transforms.strategy.provision_prices import AlternativeManaPayment

    return bool(
        edge.payment_component
        and isinstance(edge.declaration, StaticAbility)
        and any(
            isinstance(effect, RuleResult) and isinstance(effect.rule, AlternativeManaPayment)
            for effect in edge.declaration.effects
        )
    )


def cast_bound(edge: Ability) -> bool:
    """Prices paid while casting, including keyword costs observed by a later trigger.

    A triggered follow-up to a cast need not have kind spell. Replicate
    and offspring carry the spell's additional price on that follow-up.
    An offer paid during resolution has its own payment identity instead.
    """
    return (
        edge.casting is not None
        or _alternative_price(edge)
        or bool(
            edge.keyword_rule and (edge.kind == 'spell' or edge.keyword_rule in ('replicate', 'offspring', 'miracle'))
        )
    )


def bind_activation(
    graph: CompiledGraph, uses: Sequence[tuple[Ability, Observation]]
) -> tuple[bool | None, str | None, ActionValues | None]:
    """Bind a joint use. A standalone price checks identity without asserting a mode."""
    from pipeline.transforms.strategy.ability_contract import ActivatedAbility

    compatible, seat, choice = _activation_identity(graph, uses)
    if not compatible or not CANONICAL or not uses:
        return compatible, seat, choice
    owner = uses[0][0]
    for edge, item in uses:
        # In a partial graph a registered price may have lost its producer.
        # complete_payment independently determines whether that price is proven.
        registry = graph.payments if edge.payment_component else graph.abilities
        if (
            not any(edge is candidate for candidate in registry)
            or edge.source_id != owner.source_id
            or edge.action_id != owner.action_id
            or edge.payment_id != owner.payment_id
            or edge.declaration is not owner.declaration
            or edge.route_index != owner.route_index
            or item.producer_key not in (None, edge.key)
            or item.action not in (None, edge.source_id)
            or item.cause not in (None, edge.source_id)
            or item.facts.get('source', edge.object_id) != edge.object_id
        ):
            return False, None, None

    # CR 606.6. A proposed loyalty payment needs current counters on
    # this permanent. Actor-only port checks and resolved effects do not.
    if owner.kind == 'loyalty' and (not owner.cost or owner.cost.loyalty is None):
        return None, seat, choice
    if owner.kind == 'loyalty' and owner.cost and owner.cost.loyalty is not None and owner.cost.loyalty < 0:
        from pipeline.transforms.strategy.bindings import Guard

        stock = Guard(condition=f'event.counter_kind == "loyalty" && event.counter_count >= {-owner.cost.loyalty}')
        affordable = conjunction(
            conjunction(
                (
                    compare_values('eq', item.facts.get('object'), owner.object_id),
                    stock.check(item.facts, item.objects),
                )
            )
            for _, item in uses
            if item.event == 'ability-activated'
        )
        if affordable is not True:
            return affordable, seat, choice

    declaration = owner.declaration
    modes = declaration.choices if isinstance(declaration, ActivatedAbility) else None
    if not modes or modes.minimum != 1 or modes.maximum != 1 or modes.repeatable:
        return True, seat, choice

    # An activation port may be carried by the payment or by a result.
    # Its announcement is evidence of the election, never another result.
    options = tuple(option.id for option in modes.options)
    selected = None
    missing = False
    results = []
    for edge, item in uses:
        announced = item.facts.get('choice')
        if item.event == 'ability-activated':
            if item.facts.get('object', edge.object_id) != edge.object_id:
                return False, None, None
            missing |= announced is None
        elif not edge.payment_component:
            # Distinct effects can implement the same choice. An identical
            # proposal for the same instruction cannot elect it twice.
            if (edge.key, item) in results:
                return False, None, None
            results.append((edge.key, item))
            if edge.mode is not None:
                if selected not in (None, edge.mode):
                    return False, None, None
                selected = edge.mode
        if announced is not None:
            if announced not in options or selected not in (None, announced):
                return False, None, None
            selected = announced
    if missing:
        return None, seat, choice
    return selected in options, seat, choice


def _activation_identity(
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
    if edge.keyword_rule == 'delve' or _alternative_price(edge):
        # An alternative exile price also names a card in the payer's own zone.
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
        compatible, seat, _ = _activation_identity(graph, [(edge, proposal)])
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


def token_activation_port(
    graph: CompiledGraph, edge: Ability, port: Endpoint, pending: Observation, payments: Sequence[Observation]
) -> tuple[Endpoint, bool | None]:
    """A token's own self costs and controller benefit follow the same activation.

    The graph scopes intrinsic ports to the maker's side. Only a self payment
    can witness a different controller. The joint price check still verifies
    every component, source, actor and activation identity.
    """
    if (
        not CANONICAL
        or not edge.holder
        or edge.granted_by
        or edge.kind != 'activated'
        or not edge.payment_id
        or port.actor == 'either'
        or not any(t.maker == edge.holder and t.actor == port.actor for t in graph.tokens)
    ):
        return port, True
    if edge.payment_component and port.subject == 'self':
        prices = [pending]
    elif (
        not edge.payment_component
        and payments
        and (port.subject == 'player' or (port.subject == 'self' and port.event == 'mana-produced' and edge.production))
    ):
        keys = {
            p.key
            for p in graph.payment_components
            if p.payment_id == edge.payment_id and p.holder == edge.holder and p.output and p.output.subject == 'self'
        }
        prices = [p for p in payments if p.producer_key in keys]
    else:
        return port, True

    # Check every supplied component, independently of proposal order.
    # Leave the receipt's actor and owner intact for listeners and prohibitions.
    actors = (p.facts.get(key) for p in prices for key in ('object_controller', 'actor'))
    actor = next((a for a in actors if a in ('you', 'opponent') and a != port.actor), None)
    checks = []
    if port.event == 'mana-produced':
        # The object is the mana source. Its controller receives the mana.
        for key in ('source_controller', 'object_controller'):
            if key in pending.facts:
                checks.append(compare_values('eq', pending.facts[key], actor or port.actor))
    if not actor:
        return port, conjunction(checks)
    for price in prices:
        checks.append(compare_values('eq', price.facts.get('actor'), actor))
        checks.append(compare_values('eq', price.facts.get('object_controller'), actor))
        if 'source_controller' in price.facts:
            checks.append(compare_values('eq', price.facts['source_controller'], actor))
        if not edge.payment_component:
            checks.append(compare_values('eq', pending.facts.get('activation_id'), price.facts.get('activation_id')))
    return port.model_copy(update={'actor': actor}), conjunction(checks)


def eligible(
    graph: CompiledGraph,
    edge: Ability,
    proposal: Observation,
    *,
    payer: str | None = None,
    port: Endpoint | None = None,
) -> bool | None:
    """A holder can supply the participant. Do not ignore conflicting facts about it."""
    port = port or edge.output
    if not edge.payment_component or not port:
        return True
    if not CANONICAL and not (port.event == 'counter-placed' and port.subject == 'self'):
        return True
    facts = proposal.facts
    if port.event == 'discard' or (port.event == 'card-exiled' and port.origin in ('graveyard', 'hand')):
        use = proposal.announcement
        choice = use if isinstance(use, ActionValues) and use.owns(graph, edge) else None
        return _payer_zone(edge, proposal, choice, payer)
    if port.subject == 'player' and port.event == 'counter-removed':
        from pipeline.transforms.strategy.named_counters import can_spend

        # A balance belongs to the payer. A player has no battlefield origin.
        actor = facts.get('actor')
        return conjunction(
            (
                facts.get('origin') is None,
                compare_values('eq', facts.get('object'), actor),
                compare_values('eq', facts.get('source_controller', actor), actor),
                can_spend(proposal, amount=edge.quantity),
            )
        )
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
    checks = [
        compare_values('eq', facts[key], value, strict=True)
        for key, value in expected.items()
        # Absent fields use the holder's implied role. An explicitly
        # unknown controller cannot establish the right to pay.
        if key in facts and (key != 'origin' or facts[key] is not None)
    ]
    # Only the cost proposal supplies a snapshot of the paying permanent.
    # A mana result can carry pre-tap facts alongside a later object state.
    subject = proposal.objects.get(edge.object_id, {}) if proposal.event == port.event else {}
    if 'zone' in subject:
        checks.append(compare_values('eq', subject['zone'], 'battlefield', strict=True))
    if port.event == 'counter-removed' and ('counter_count' in facts or 'counters' in subject):
        from pipeline.transforms.strategy.named_counters import can_spend

        checks.append(can_spend(proposal, amount=edge.quantity))
    if port.event == 'became-tapped':
        # CR 117.1b. Only a proposed nonmana activation needs priority
        # here. A mana ability may be used inside another payment.
        if edge.kind == 'activated' and edge.is_mana_ability is False and 'priority' in facts:
            checks.append(compare_values('eq', facts['priority'], True, strict=True))
        for state in (facts, subject):
            if 'tapped' in state:
                checks.append(compare_values('eq', state['tapped'], False, strict=True))
        # CR 302.6. A fresh creature needs haste for its own tap symbol.
        # Use the payment face, not a later resolution or an unbound grant.
        if edge.cost and edge.cost.tap:
            holder = graph._subjects.get(edge.holder, {}) if edge.holder else graph._cards[edge.position]
            face = proposal.objects.get(edge.object_id, {})
            # An animated noncreature gains a readiness restriction. Its ordinary
            # tap permission supplies neither tenure nor haste on this new face.
            animated = compile_fragment('-t:creature')(holder) and compile_fragment('t:creature')(face)
            if 'entered_this_turn' not in facts and not animated:
                return conjunction(checks)
            current = {**holder, **face}
            checks.append(
                disjunction(
                    (
                        compare_values('eq', facts.get('entered_this_turn'), False, strict=True),
                        face.get('type_line') == '' or compile_fragment('-t:creature')(current),
                        compile_fragment('kw:haste')(current),
                    )
                )
            )
    return conjunction(checks)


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
        if price.life == 'commander-colors':
            # Additional choices use fixed life. Commander identity is bound
            # separately when the graph prices an activation.
            return None, None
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
