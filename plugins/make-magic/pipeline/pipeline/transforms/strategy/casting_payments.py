"""Check one locked spell price with optional contributions (CR 601.2f/h, 702.51, 702.66, 702.126)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from pipeline.transforms.strategy import regulations
from pipeline.transforms.strategy.ability_contract import SpellAbility
from pipeline.transforms.strategy.ability_costs import Cost
from pipeline.transforms.strategy.ability_events import Color
from pipeline.transforms.strategy.action_values import ActionValues
from pipeline.transforms.strategy.bargain_rules import matches_cast
from pipeline.transforms.strategy.casting_costs import mana_symbols
from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction, disjunction
from pipeline.transforms.strategy.event_evidence import Ability, CastPaymentTotal, Observation
from pipeline.transforms.strategy.fragments import compile_fragment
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
    graph: CompiledGraph, cast: Ability, increase: int | None, reduction: int | None, chosen_x: int | None
) -> str | None:
    """Apply the generic reduction after adding all mandatory mana, including taxes."""
    printed = graph._cards[cast.position].get('mana_cost')
    if not printed or increase is None or cast.position in graph.incomplete:
        return None
    if type(increase) is not int or increase < 0:
        raise ValueError('Expected a nonnegative generic increase')
    extra = additional_mana(graph, cast.object_id)
    if extra is None:
        return None
    # Only the printed cost shares this choice. A later trigger can change X on
    # the stack without changing what the caster had to pay.
    if chosen_x is not None:
        printed = printed.replace('{X}', '{' + str(chosen_x) + '}')
    mana = printed + extra + '{' + str(increase) + '}'
    locked = reduce_price(Cost(mana=mana, events=(), loyalty=None, crew_power=None, additional=None), reduction)
    return locked.mana if locked else None


def additional_mana(graph: CompiledGraph, holder: str, *, selected: bool = False) -> str | None:
    """Count each mandatory price once, including when the base mana cost is waived."""
    prices = {}
    for edge in graph.abilities:
        if edge.object_id != holder or not edge.casting:
            continue
        if selected and edge.casting.kind == 'optional':
            # The optional component is accounted for separately on the selected route.
            continue
        if edge.casting.kind != 'additional' or not edge.casting.cost or edge.casting.cost.additional:
            # No election, mode or symbolic price selection was supplied.
            return None
        prices[edge.payment_id] = edge.casting.cost.mana or ''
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
    """The payment port checks the selector and self exclusion. Check the prepayment snapshot too."""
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
    obj = facts.get('object')
    creature = proposal.objects.get(obj, {}) if isinstance(obj, str) else {}
    color = (
        True
        if symbol is None
        else disjunction(compile_fragment('c:' + option)(creature) for option in symbol.split('/') if option != 'C')
    )
    return conjunction((color, _tappable(proposal)))


def _component(
    graph: CompiledGraph,
    component: Ability,
    spell: Observation,
    proposal: Observation,
    modifiers: Sequence[Ability],
) -> bool | None:
    """Use actual pending Events, including prohibitions on the proposed payment."""
    if not matches_cast(spell, proposal):
        return False
    facts = proposal.facts
    total = spell.cast_payment
    if total and not total.matches(
        spell=spell.facts.get('object'), cast_id=facts.get('cast_id'), caster=facts.get('caster')
    ):
        return False
    if (
        total
        and proposal.cast_payment
        and not proposal.cast_payment.matches(spell=total.spell, cast_id=total.cast_id, caster=total.caster)
    ):
        return False
    cast_id = total.cast_id if total else spell.facts.get('cast_id')
    supplied = proposal.cast_payment.cast_id if proposal.cast_payment else facts.get('cast_id')
    outcome = graph.replace_pending(component, proposal, modifiers)
    return conjunction((compare_values('eq', supplied, cast_id), outcome.permitted))


def _paid(
    graph: CompiledGraph,
    cast: Ability,
    caster: str,
    spell: Observation,
    price: str | None,
    units: Sequence[Unit],
    extras: Sequence[Observation],
    modifiers: Sequence[Ability],
    grant_costs: Sequence[Ability],
) -> bool | None:
    """Verify the proposed allocation. Each method consumes a distinct object for exactly one unit."""
    if price is None:
        return None
    symbols = mana_symbols(price)
    generic = sum(int(s) for s in symbols if s.isdecimal())
    colored = [s for s in symbols if not s.isdecimal()]
    if any(any(c not in ('W', 'U', 'B', 'R', 'G', 'C') for c in s.split('/')) for s in colored):
        return None
    if generic + len(colored) != len(units):
        return False
    components = {p.key: p for p in graph.payment_components if p.object_id == cast.object_id}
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
    present = {
        (p.payment_id, p.payment_component, p.output.event) for p in components.values() if p.casting and p.output
    }
    checks: list[bool | None] = [True if declared == present else None]
    for charge in grant_costs:
        components[charge.key] = charge
        required.add(charge.key)
    # A component can identify its caster even when the pending spell only
    # carries a cast ID. Compare it to the payer on the proposed action.
    spell = replace(spell, facts=dict(spell.facts, caster=caster))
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
            obj = unit.facts.get('object')
            if isinstance(obj, str):
                if obj in used:
                    return False
                used.add(obj)
            for field in ('amount', 'quantity'):
                if field in unit.facts:
                    checks.append(compare_values('eq', unit.facts[field], 1, strict=True))
            checks.extend(
                (_eligible(component, unit, symbol, caster), _component(graph, component, spell, unit, modifiers))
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
            identities = [extra.facts.get('object')]
            if component.output and any(g.slot == 'second' for g in component.output.guards):
                identities.append(extra.facts.get('second'))
            consumed = sacrificed if extra.event == 'permanent-sacrificed' else used
            for obj in identities:
                if not isinstance(obj, str) or not obj.strip():
                    checks.append(None)
                elif obj in consumed:
                    return False
                else:
                    consumed.add(obj)
        if extra.event == 'permanent-sacrificed':
            checks.append(compare_values('eq', extra.facts.get('actor'), extra.facts.get('object_controller')))
        if extra.event == 'became-tapped':
            checks.append(_tappable(extra))
        required.remove(key)
        checks.append(_component(graph, component, spell, extra, modifiers))
        if component.cost and component.cost.life and extra.event == 'life-loss-drain':
            checks.append(compare_values('eq', extra.facts.get('amount'), component.cost.life, strict=True))
    if required:
        return False
    # Each supplied total describes the entire cast, never just its own unit.
    # A hidden amount on the spell cannot erase a known amount on a tap.
    receipts = [spell.cast_payment, *(u.cast_payment for u in units if isinstance(u, Observation))]
    receipts.extend(extra.cast_payment for extra in extras)
    if isinstance(spell.announcement, ActionValues) and '{X}' in (graph._cards[cast.position].get('mana_cost') or ''):
        receipts.append(spell.announcement.payment)
    known = {r.mana_spent for r in receipts if isinstance(r, CastPaymentTotal) and type(r.mana_spent) is int}
    if len(known) > 1 or any(not spent <= amount <= spent + units.count(None) for amount in known):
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
    face = action.matches_face(card)
    if action.origin in ('hand', 'graveyard') and 'object_owner' in facts:
        face = conjunction((face, compare_values('eq', facts['object_owner'], action.origin_player)))
    ordinary = conjunction(
        (
            compare_values('eq', action.origin, 'hand'),
            compare_values('eq', action.actor, action.origin_player),
        )
    )
    # An explicit expenditure proves a spend even if the total is hidden.
    # An allocation without visible mana cannot by itself certify a zero total.
    spent = total.mana_spent if total else None
    if spent is None:
        spent = sum(isinstance(unit, str) for unit in units) or None
    # A static permission may add a nonmana price on a different card.
    # Only the proposed components choose a route. Never charge every
    # available grant or use a free grant to authorize an unrelated cost.
    offered = {d.regulation.origin_price for d in decisions if d.regulation.origin_price}
    keys = {extra.producer_key for extra in extras}
    prices = frozenset(
        p.payment_id for p in graph.payment_components if p.key in keys and p.payment_id and p.payment_id in offered
    )
    grant_costs = [p for p in graph.payment_components if p.payment_id in prices]
    route = regulations.resolve(
        graph,
        action,
        decisions,
        ordinary=ordinary,
        origin_prices=prices,
        timing=timing,
        mana_spent=spent,
        prior=prior,
        bans=bans,
    )
    route = conjunction((route, face))
    use = spell.announcement
    chosen_x = None
    if isinstance(use, ActionValues) and '{X}' in (card.get('mana_cost') or ''):
        identity = total.cast_id if total else facts.get('cast_id')
        if (
            use.graph is not graph
            or use.identity_field != 'cast_id'
            or use.edge.object_id != cast.object_id
            or use.actor != action.actor
            or (identity is not None and use.identity != identity)
        ):
            return Assessment(spell, False, route)
        if identity is not None and use.additional_index is None:
            chosen_x = use.chosen_x
    price = _price(graph, cast, increase, reduction, chosen_x)
    paid = _paid(graph, cast, action.actor, spell, price, units, extras, modifiers, grant_costs)
    return Assessment(spell, paid, route, price)
