"""Check one locked spell price with optional contributions (CR 601.2f/h, 702.51, 702.66, 702.126)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from pipeline.transforms.strategy import payment_evidence, payment_selection, regulations
from pipeline.transforms.strategy.ability_contract import SpellAbility
from pipeline.transforms.strategy.ability_costs import Cost
from pipeline.transforms.strategy.ability_events import Color
from pipeline.transforms.strategy.action_values import ActionValues
from pipeline.transforms.strategy.bargain_rules import matches_cast
from pipeline.transforms.strategy.casting_costs import mana_symbols
from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction, disjunction
from pipeline.transforms.strategy.event_evidence import Ability, AbilityKey, CastPaymentTotal, Observation
from pipeline.transforms.strategy.fragments import compile_fragment
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.payment_expressions import PaymentChoice
from pipeline.transforms.strategy.provision_prices import reduce_price

if TYPE_CHECKING:
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph

# These methods contribute units to the same spell's locked price (CR 702.51b, 702.66b).
CONTRIBUTIONS = frozenset({'convoke', 'delve'})


type Unit = Observation | Color | Literal['C'] | None


@dataclass(frozen=True)
class Assessment:
    """The allocation can cover the price even when the route is unavailable.

    Neither verdict establishes that the proposed cast took place.
    """

    spell: Observation
    paid: bool | None
    route: bool | None
    price: str | None = None

    @property
    def permitted(self) -> bool | None:
        return conjunction((self.paid, self.route))


def _price(
    graph: CompiledGraph,
    cast: Ability,
    increase: int | None,
    reduction: int | None,
    chosen_x: int | None,
    election: ActionValues | None,
) -> str | None:
    """Apply the generic reduction after adding all mandatory mana, including taxes."""
    printed = graph._cards[cast.position].get('mana_cost')
    if not printed or increase is None or cast.position in graph.incomplete:
        return None
    if type(increase) is not int or increase < 0:
        raise ValueError('Expected a nonnegative generic increase')
    extra = additional_mana(graph, cast.object_id, election=election)
    if extra is None:
        return None
    # Only the printed cost shares this choice. A later trigger can change X on
    # the stack without changing what the caster had to pay.
    if chosen_x is not None:
        printed = printed.replace('{X}', '{' + str(chosen_x) + '}')
    mana = printed + extra + '{' + str(increase) + '}'
    locked = reduce_price(Cost(mana=mana, events=(), loyalty=None, crew_power=None, additional=None), reduction)
    return locked.mana if locked else None


def additional_mana(
    graph: CompiledGraph, holder: str, *, selected: bool = False, election: ActionValues | None = None
) -> str | None:
    """Count each mandatory or elected price once, even when the base mana cost is waived."""
    prices = {}
    for edge in graph.abilities:
        if edge.object_id != holder or not edge.casting:
            continue
        cost = edge.casting.cost
        if edge.casting.kind == 'optional':
            if selected:
                # The selected route accounts for its own optional component.
                continue
            if not election or election.graph is not graph or election.edge.object_id != holder:
                return None
            if election.pay_optional is False:
                continue
            if election.pay_optional is None or election.price.additional != (cost,):
                return None
        elif edge.casting.kind != 'additional':
            return None
        if not cost:
            return None
        if cost.additional:
            # The selected price already represents exactly one payment.
            if not isinstance(cost.additional, PaymentChoice) or not election or not election.choice:
                return None
            if election.edge.object_id != holder or election.graph is not graph:
                return None
            (cost,) = election.price.additional
        prices[edge.payment_id] = cost.mana or ''
    return ''.join(prices.values())


def _tappable(proposal: Observation) -> bool | None:
    facts = proposal.facts
    return conjunction(
        (
            compare_values('eq', facts.get('origin'), 'battlefield'),
            compare_values('eq', facts.get('object_controller'), facts.get('actor')),
            compare_values('eq', facts.get('tapped'), False, strict=True),
        )
    )


def _eligible(component: Ability, proposal: Observation, symbol: str | None, caster: str) -> bool | None:
    """Check the offered mana slot. The candidate binds the participant and count on its payment edge."""
    if CANONICAL and component.keyword_rule in ('delve', 'improvise'):
        return symbol is None
    facts = proposal.facts
    actor = facts.get('actor')
    if component.keyword_rule == 'delve':
        return conjunction(
            (
                symbol is None,
                compare_values('eq', facts.get('origin_player', caster), caster),
                compare_values('eq', facts.get('object_owner', facts.get('owner')), actor),
                compare_values('eq', facts.get('token', False), False, strict=True),
                facts.get('destination') in (None, 'exile'),
            )
        )
    if component.keyword_rule == 'improvise':
        return conjunction((symbol is None, _tappable(proposal)))
    if component.keyword_rule != 'convoke':
        return False
    obj = payment_selection.unit_object(component, proposal)
    creature = proposal.objects.get(obj, {}) if isinstance(obj, str) else {}
    color = (
        True
        if symbol is None
        else disjunction(compile_fragment('c:' + option)(creature) for option in symbol.split('/') if option != 'C')
    )
    return color if payment_selection.selected(component) else conjunction((color, _tappable(proposal)))


def _component(
    graph: CompiledGraph,
    component: Ability,
    spell: Observation,
    proposal: Observation,
    modifiers: Sequence[Ability],
    roles: payment_selection.PaymentRoles | None,
) -> bool | None:
    """Use actual pending Events, including prohibitions on the proposed payment."""
    if not CANONICAL and not matches_cast(spell, proposal):
        return False
    if CANONICAL:
        from pipeline.transforms.strategy.payment_evidence import with_payer

        proposal = with_payer(proposal, spell.facts.get('caster'))
    outcome = graph._replace_pending(component, proposal, modifiers, roles)
    if component.cost and component.cost.life and proposal.event == 'life-loss-drain':
        # Bind the printed amount before any replacement changes the loss.
        receipt = outcome.proposed if CANONICAL else proposal
        amount = compare_values('eq', receipt.facts.get('amount'), component.cost.life, strict=True)
        return conjunction((outcome.permitted, amount))
    return outcome.permitted


@dataclass(frozen=True)
class _Receipts:
    """One view of the cast for price allocation and spending restrictions."""

    compatible: bool | None
    materials: tuple[tuple[Ability, Observation], ...]
    election: ActionValues | None
    mana_spent: int | None


def _receipts(
    graph: CompiledGraph,
    cast: Ability,
    spell: Observation,
    choice: ActionValues | None,
    components: dict[AbilityKey, Ability],
    units: Sequence[Unit],
    extras: Sequence[Observation],
) -> _Receipts:
    """Reconcile the same whole-cast evidence wherever the caller supplies it."""
    proposals = [unit for unit in units if isinstance(unit, Observation)]
    proposals.extend(extras)
    complete = True
    choices = []
    if choice is not None:
        choices.append(choice)
    # Compatibility alone cannot prove that this particular cast paid.
    if proposals and not (spell.cast_payment or spell.facts.get('cast_id')):
        complete = False
    materials: list[tuple[Ability, Observation]] = []
    for item in proposals:
        use = item.announcement
        edge = components.get(item.producer_key) if item.producer_key else None
        if edge is not None:
            materials.append((edge, item))
        if (
            CANONICAL
            and edge
            and isinstance(use, ActionValues)
            and use.identity_field == 'cast_id'
            and use.owns(graph, edge)
        ):
            choices.append(use)
        elif not (item.cast_payment or item.facts.get('cast_id')):
            complete = False
    if CANONICAL:
        identity = payment_evidence.cast_identity(cast.object_id, spell, proposals, choices)
        if identity is None or len(materials) != len(proposals):
            return _Receipts(False, (), None, None)
        spent = identity.mana_spent
    else:
        # The reader contract accepts unnamed components independently.
        receipts = [item.cast_payment for item in (spell, *proposals)]
        receipts.extend(use.payment for use in choices)
        totals = {r.mana_spent for r in receipts if isinstance(r, CastPaymentTotal) and type(r.mana_spent) is int}
        if len(totals) > 1:
            return _Receipts(False, (), None, None)
        spent = next(iter(totals), None)
    election = choices[0] if CANONICAL and choices else None
    return _Receipts(True if complete else None, tuple(materials), election, spent)


def _paid(
    graph: CompiledGraph,
    cast: Ability,
    caster: str,
    spell: Observation,
    price: str | None,
    units: Sequence[Unit],
    extras: Sequence[Observation],
    modifiers: Sequence[Ability],
    components: dict[AbilityKey, Ability],
    grant_costs: Sequence[Ability],
    evidence: _Receipts,
) -> bool | None:
    """Verify the proposed allocation. Each method consumes a distinct object for exactly one unit."""
    required = {key for key, p in components.items() if p.casting}
    # A missing component cannot turn a declared mandatory Event into a free price.
    declared = {
        (edge.payment_id, index, payment.event)
        for edge in graph.abilities
        if edge.object_id == cast.object_id
        and edge.casting
        and isinstance(edge.declaration, SpellAbility)
        and edge.declaration.additional
        for index, payment in enumerate(edge.declaration.additional.cost.events, 1)
    }
    # A partial view can lose both the payment and every result citing it.
    # Match the admitted components before filtering out a declined payment.
    declared.update(
        (p.payment_id, p.payment_component, p.output.event)
        for p in graph._admitted_payments
        if p.object_id == cast.object_id
        and p.casting
        and p.casting.kind in ('additional', 'optional')
        and p.output
        and p.payment_component
    )
    present = {
        (p.payment_id, p.payment_component, p.output.event) for p in components.values() if p.casting and p.output
    }
    checks: list[bool | None] = [True if declared == present else None]
    for charge in grant_costs:
        required.add(charge.key)
    if evidence.compatible is False:
        return False
    checks.append(evidence.compatible)
    materials = evidence.materials
    election = evidence.election
    if election and (election.choice == 'mana' or election.pay_optional is False):
        required = {key for key in required if not payment_evidence.excluded_by_choice(components[key], election)}
    # An unresolved mana allocation cannot authorize an explicitly
    # declined payment, even if the base price contains no X.
    if election and any(payment_evidence.excluded_by_choice(edge, election) for edge, _ in materials):
        return False
    bound = payment_selection.bind_materials(materials, payer=caster)
    if bound is None:
        return False
    roles = payment_selection.payment_roles(bound, caster, casting=True) if CANONICAL else None
    if price is None:
        return None
    symbols = mana_symbols(price)
    generic = sum(int(s) for s in symbols if s.isdecimal())
    colored = [s for s in symbols if not s.isdecimal()]
    if any(any(c not in ('W', 'U', 'B', 'R', 'G', 'C') for c in s.split('/')) for s in colored):
        return None
    if generic + len(colored) != len(units):
        return False
    spent = 0
    used = set()
    for index, unit in enumerate(units):
        symbol = None if index < generic else colored[index - generic]
        if unit is None:
            checks.append(None)
        elif isinstance(unit, str):
            if len(unit) != 1 or unit not in 'WUBRGC' or (symbol and unit not in symbol.split('/')):
                return False
            spent += 1
        else:
            component = components.get(unit.producer_key) if unit.producer_key else None
            if not component or component.casting:
                return False
            unit = payment_selection.with_materials(component, unit, bound)
            obj = payment_selection.unit_object(component, unit)
            if isinstance(obj, str):
                if obj in used:
                    return False
                used.add(obj)
            if not CANONICAL:
                for field in ('amount', 'quantity'):
                    if field in unit.facts:
                        checks.append(compare_values('eq', unit.facts[field], 1, strict=True))
            checks.extend(
                (
                    _eligible(component, unit, symbol, caster),
                    _component(graph, component, spell, unit, modifiers, roles),
                )
            )
    # The spell is already on the stack. A permanent can be tapped and
    # sacrificed, but cannot be sacrificed to two independent components.
    sacrificed = {cast.object_id}
    for extra in extras:
        key = extra.producer_key
        if key is None or key not in required:
            return False
        component = components[key]
        if extra.event in ('became-tapped', 'card-exiled', 'permanent-sacrificed'):
            # Only the declared selection may supply additional payment identities.
            identities = payment_selection.identities(component, extra)
            consumed = sacrificed if extra.event == 'permanent-sacrificed' else used
            for obj in identities:
                if not isinstance(obj, str) or not obj.strip():
                    checks.append(None)
                elif obj in consumed:
                    return False
                else:
                    consumed.add(obj)
        if extra.event == 'permanent-sacrificed' and not payment_selection.selected(component):
            checks.append(compare_values('eq', extra.facts.get('actor'), extra.facts.get('object_controller')))
        if extra.event == 'became-tapped' and not payment_selection.selected(component):
            checks.append(_tappable(extra))
        if election and election.choice and component.casting and extra.announcement is None:
            extra = replace(extra, announcement=replace(election, edge=component))
        extra = payment_selection.with_materials(component, extra, bound)
        required.remove(key)
        checks.append(_component(graph, component, spell, extra, modifiers, roles))
    if required:
        return False
    if evidence.mana_spent is not None and not spent <= evidence.mana_spent <= spent + sum(
        unit is None for unit in units
    ):
        return False
    return conjunction(checks)


def assess(
    graph: CompiledGraph,
    action: regulations.Cast,
    decisions: Sequence[regulations.Decision],
    spell: Observation,
    units: Sequence[Unit],
    *,
    timing: bool | None,
    increase: int | None = 0,
    reduction: int | None = 0,
    extras: Sequence[Observation] = (),
    modifiers: Sequence[Ability] = (),
    prior: Sequence[tuple[regulations.Decision, int | None]] = (),
    bans: Sequence[regulations.BanEvidence] = (),
) -> Assessment:
    """Propose generic units first, then colored symbols in printed order.

    A mana letter spends one mana. A pending payment names its graph component.
    None hides one unit's supplier. An omitted unit leaves a known shortfall.
    Supply mandatory nonmana Events separately, even after a full reduction.
    Bind printed X through the same cast's ActionValues on spell.announcement.
    A receipt checks the allocation but cannot supply a missing choice.
    """
    facts = spell.facts
    total = spell.cast_payment
    if (
        not isinstance(action, regulations.Cast)
        or spell.event != 'spell-cast'
        or spell.completed
        or facts.get('object') != action.subject
        or facts.get('actor') != 'you'
        or facts.get('caster', action.actor) != action.actor
        or facts.get('origin', action.origin) != action.origin
        or facts.get('origin_player', action.origin_player) != action.origin_player
        or (
            total is not None
            and (
                not isinstance(total, CastPaymentTotal)
                or not total.matches(spell=action.subject, cast_id=facts.get('cast_id'), caster=action.actor)
            )
        )
    ):
        return Assessment(spell, False, None)
    native = [a for a, port in graph.native if a.object_id == action.subject and port.event == 'spell-cast']
    if len(native) != 1:
        return Assessment(spell, None, None)
    cast = native[0]
    if (
        spell.producer_key not in (None, cast.key)
        or spell.action not in (None, cast.source_id)
        or spell.cause not in (None, cast.source_id)
        or facts.get('source', action.subject) != action.subject
    ):
        return Assessment(spell, False, None)
    card = graph._cards[cast.position]
    ordinary = conjunction(
        (
            action.priority,
            compare_values('eq', action.origin, 'hand'),
            compare_values('eq', action.actor, action.origin_player),
        )
    )
    # An explicit expenditure proves a spend even if the total is hidden.
    # An allocation without visible mana cannot by itself certify a zero total.
    spent = total.mana_spent if total else None
    use = spell.announcement
    identity = total.cast_id if total else facts.get('cast_id')
    printed_x = '{X}' in (card.get('mana_cost') or '')
    choice = use if isinstance(use, ActionValues) and (CANONICAL or printed_x) else None
    compatible = choice is None or (
        choice.graph is graph
        and choice.identity_field == 'cast_id'
        and choice.edge.object_id == cast.object_id
        and choice.actor == action.actor
        and identity in (None, choice.identity)
    )
    chosen_x = None
    if compatible and choice and identity is not None and choice.additional_index is None and printed_x:
        chosen_x = choice.chosen_x
    proposed = regulations.announced_face(card, chosen_x)
    face = action.matches_face(proposed)
    if action.origin in ('hand', 'graveyard') and 'object_owner' in facts:
        face = conjunction((face, compare_values('eq', facts['object_owner'], action.origin_player)))
    # A static permission may add a nonmana price on a different card.
    # Only the proposed components choose a route. Never charge every
    # available grant or use a free grant to authorize an unrelated cost.
    offered = {d.regulation.origin_price for d in decisions if d.regulation.origin_price}
    keys = {extra.producer_key for extra in extras}
    prices = frozenset(
        p.payment_id for p in graph.payment_components if p.key in keys and p.payment_id and p.payment_id in offered
    )
    grant_costs = [p for p in graph.payment_components if p.payment_id in prices]
    components = {p.key: p for p in graph.payment_components if p.object_id == cast.object_id}
    components.update((p.key, p) for p in grant_costs)
    named_spell = replace(spell, facts=dict(spell.facts, caster=action.actor))
    evidence = _receipts(graph, cast, named_spell, choice, components, units, extras)
    # An allocation is a lower bound even if the price is unknown. An
    # inconsistent zero must never bypass a prohibition on spending mana.
    visible = sum(isinstance(unit, str) for unit in units)
    if CANONICAL and compatible and identity and evidence.compatible:
        spent = evidence.mana_spent
    if visible and (spent is None or CANONICAL):
        spent = max(visible, spent or 0)
    route = regulations.resolve(
        graph,
        action,
        decisions,
        ordinary=ordinary,
        origin_prices=prices,
        chosen_x=chosen_x,
        timing=timing,
        mana_spent=spent,
        prior=prior,
        bans=bans,
    )
    route = conjunction((route, face))
    if not compatible:
        return Assessment(spell, False, route)
    price = _price(graph, cast, increase, reduction, chosen_x, evidence.election)
    paid = _paid(
        graph, cast, action.actor, named_spell, price, units, extras, modifiers, components, grant_costs, evidence
    )
    return Assessment(spell, paid, route, price)
