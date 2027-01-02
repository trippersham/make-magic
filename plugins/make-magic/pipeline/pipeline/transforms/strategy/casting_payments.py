"""Check a proposed spell or activation price (CR 601.2f/h, 602.2b, 702.51, 702.66, 702.126)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal

from pipeline.transforms.strategy import payment_evidence, payment_selection, regulations
from pipeline.transforms.strategy.ability_contract import ConditionalChoices, SpellAbility
from pipeline.transforms.strategy.ability_costs import Cost
from pipeline.transforms.strategy.ability_events import Color
from pipeline.transforms.strategy.ability_participants import ConditionalTarget
from pipeline.transforms.strategy.action_values import ActionValues, has_spell_declaration, kicker_prices
from pipeline.transforms.strategy.bargain_rules import matches_cast
from pipeline.transforms.strategy.casting_costs import mana_symbols
from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction, disjunction
from pipeline.transforms.strategy.event_evidence import (
    Ability,
    AbilityKey,
    CastPaymentTotal,
    ManaFunding,
    ManaUnit,
    Observation,
    SourceAbilityId,
)
from pipeline.transforms.strategy.fragments import compile_fragment
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.payment_expressions import PaymentChoice
from pipeline.transforms.strategy.provision_prices import (
    AlternativeManaPayment,
    GrantedKeywordPrice,
    ManaCostWaiver,
    PriceAction,
    quote,
    reduce_price,
)

if TYPE_CHECKING:
    from pipeline.transforms.strategy.ability_provisions import BoundProvision
    from pipeline.transforms.strategy.ability_restrictions import RestrictionFacts
    from pipeline.transforms.strategy.adventure_rules import Permission
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.participant_assignments import CandidatePool
    from pipeline.transforms.strategy.provision_exile import CastOffer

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
    # The elected issuer and immutable payment must survive together. A
    # fabricated or dataclasses.replace'd assessment cannot attest a route.
    _election: tuple[Ability, CastPaymentTotal] | None = field(init=False, default=None, repr=False, compare=False)

    # Keep only immutable identities of units checked by _allocate.
    _spent: tuple[ManaUnit, ...] = field(init=False, default=(), repr=False, compare=False)

    @property
    def permitted(self) -> bool | None:
        return conjunction((self.paid, self.route))


def keyword_spend(graph: CompiledGraph, edge: Ability, spent: int | None) -> bool | None:
    """Check a receipt against the irreducible symbols, independently of generic adjustments.

    Only assess() has the allocation, increases and reductions. Convoke can
    supply colors without spending mana. A total alone cannot identify its units.
    """
    if not edge.cost or not edge.cost.mana or edge.cost.model_dump(exclude_defaults=True, exclude={'mana'}):
        # Composite prices are checked with their separate payment components.
        return True
    if spent is None:
        return None
    if any(p.object_id == edge.object_id and p.keyword_rule == 'convoke' for p in graph.payment_components):
        return True
    minimum = sum(symbol in ('W', 'U', 'B', 'R', 'G', 'C') for symbol in mana_symbols(edge.cost.mana))
    return spent >= minimum


def _price(
    graph: CompiledGraph,
    cast: Ability,
    increase: int | None,
    reduction: int | None,
    chosen_x: int | None,
    election: ActionValues | None,
    *,
    base: str | None,
) -> str | None:
    """Apply the generic reduction after adding all mandatory mana, including taxes."""
    printed = base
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
    locked = reduce_price(Cost.mana_price(mana), reduction)
    return locked.mana if locked else None


def additional_mana(
    graph: CompiledGraph, holder: str, *, selected: bool = False, election: ActionValues | None = None
) -> str | None:
    """Count each mandatory or elected price once, even when the base mana cost is waived."""
    prices = {}
    additional = election.price.additional if election else None
    # A native cast with no spell instruction can still use its ordinary price.
    # Never infer a kicker election from the allocation.
    if CANONICAL and kicker_prices(graph, holder) and (election or has_spell_declaration(graph, holder)):
        if (
            not election
            or election.graph is not graph
            or election.edge.object_id != holder
            or election.kicker_count is None
        ):
            return None
        if election.kicker_count:
            if not additional:
                return None
            # ActionValues appends the full elected keyword price after any ordinary component.
            prices['kicker'] = additional[-1].mana
            additional = additional[:-1]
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
            if election.pay_optional is None or additional != (cost,):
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
            if not additional or len(additional) != 1:
                return None
            (cost,) = additional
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
    # Production is a completed Event, not a proposal to tap or exile
    # another object. Its cast total must still agree with every component.
    observed = [unit for unit in units if isinstance(unit, Observation)]
    produced = [unit for unit in observed if CANONICAL and unit.event == 'mana-produced']
    proposals = [unit for unit in observed if not CANONICAL or unit.event != 'mana-produced']
    proposals.extend(extras)
    complete = all(unit.cast_payment is not None for unit in produced)
    choices = []
    if choice is not None:
        choices.append(choice)
    # Compatibility alone cannot prove that this particular cast paid.
    if (proposals or produced) and not (spell.cast_payment or spell.facts.get('cast_id')):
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
        identity = payment_evidence.cast_identity(cast.object_id, spell, [*proposals, *produced], choices)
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


def _production_available(graph: CompiledGraph, producer: Ability) -> bool:
    """A completed unit still needs the original output, holder and declared price in this view.

    A surviving activation port alone cannot replace a removed token maker or
    payment component. This checks the declaration, not actual payment history.
    """
    if not graph._available(producer) or not any(a is producer and port is a.output for a, port in graph.supplies):
        return False
    if producer.payment_id:
        parts = tuple(p for p in graph.payment_components if p.payment_id == producer.payment_id)
        if not graph.complete_payment(producer.payment_id, parts):
            return False
    return _admitted_holder(graph, producer)


def _admitted_holder(graph: CompiledGraph, producer: Ability) -> bool:
    if producer.holder:
        maker = graph._makers.get(producer.holder)
        if not maker or not graph.is_token_identity(producer.object_id) or not graph._available(maker):
            return False
        if not any(a is maker for a in graph.abilities):
            return False
    return producer.granted_by is None or any(
        a.key == producer.granted_by and graph._available(a) for a in graph.abilities
    )


def _ability_spend(graph: CompiledGraph, producer: Ability) -> bool | None:
    """Only a bound spending rule can distinguish a spell restriction from exclusive use."""
    if not producer.production:
        return None
    if not producer.production.spell_filter:
        return True
    # Token rules explicitly distinguish a restriction on spell casts from
    # spending on abilities. A standalone spell filter makes no such promise.
    for token in graph.tokens:
        if token.maker == producer.holder:
            for route in token.mana:
                mana = route.ability
                if (
                    route.source == (producer.granted_by or token.maker)
                    and mana.symbol == producer.production.symbol
                    and mana.spell_filter == producer.production.spell_filter
                    and mana.cost == producer.cost
                ):
                    return mana.permits_generic('activate', {})
    return None


def _distinct_mana(
    graph: CompiledGraph,
    units: list[tuple[Ability, str, ManaFunding | None]],
    activating: tuple[SourceAbilityId, str] | None,
) -> bool | None:
    """Check a single proposed allocation, including the units used for conversion.

    Sibling results can describe alternative symbols for one activation. Their
    separate keys do not prove the ability produced both in the same use.
    """
    spent = {activating} if activating else set()
    valid: bool | None = True
    for producer, identity, funding in units:
        activation = producer.source_id, identity
        if activation in spent:
            return False
        spent.add(activation)
        if not _production_available(graph, producer):
            valid = None
        if funding is None:
            valid = None
            continue
        if funding.unit != (producer.key, identity):
            return False
        for key, used in funding.inputs:
            sources = [edge for edge in graph.abilities if edge.key == key]
            if len(sources) > 1:
                return False
            if not sources:
                valid = None
                continue
            source = sources[0]
            if (source.source_id, used) in spent:
                return False
            spent.add((source.source_id, used))
            if not _production_available(graph, source):
                valid = None
    return valid


def _allocate(
    graph: CompiledGraph,
    price: str | None,
    units: Sequence[Unit] | None,
    *,
    face: dict | None = None,
    actor: str | None = 'you',
    total: int | None = None,
    activating: tuple[SourceAbilityId, str] | None = None,
    contribute: Callable[[Observation, str | None], bool | None] | None = None,
) -> bool | None:
    """Check one exact allocation, generic slots first, then printed symbols in order."""
    if price is None or units is None:
        return None
    symbols = mana_symbols(price)
    generic = sum(int(s) for s in symbols if s.isdecimal())
    colored = [s for s in symbols if not s.isdecimal()]
    # A proposed life contribution can cover only a Phyrexian slot.
    # Retain the original symbol for the contribution check below.
    colors = [s.removesuffix('/P') for s in colored] if face is None and contribute is not None else colored
    if any(any(c not in ('W', 'U', 'B', 'R', 'G', 'C') for c in s.split('/')) for s in colors):
        return None
    if generic + len(colored) != len(units):
        return False
    spent = 0
    checks: list[bool | None] = []
    produced: list[tuple[Ability, str, ManaFunding | None]] = []
    for index, unit in enumerate(units):
        symbol = None if index < generic else colored[index - generic]
        if CANONICAL and isinstance(unit, Observation) and unit.event == 'mana-produced':
            # A single-unit activation can supply only one slot. Keep the
            # producer until its restriction has seen the elected spell face.
            producers = [a for a in graph.abilities if a.key == unit.producer_key]
            if face is None and (unit.cast_payment or unit.facts.get('cast_id') is not None):
                return False
            if not unit.completed or len(producers) > 1:
                return False
            if not producers:
                checks.append(None)
                spent += 1
                continue
            producer = producers[0]
            production = producer.production
            if (
                not production
                or not producer.output
                or producer.output.event != unit.event
                or producer.kind != 'activated'
                or unit.action not in (None, producer.source_id)
                or unit.cause not in (None, producer.source_id)
            ):
                return False
            activation = unit.facts.get('activation_id')
            if not isinstance(activation, str) or not activation.strip():
                checks.append(None)
            else:
                produced.append((producer, activation, unit.funded_by))
            letter = unit.facts.get('mana_symbol')
            checks.extend(
                (
                    True if unit.action is not None and unit.cause is not None else None,
                    compare_values('eq', unit.facts.get('token'), True, strict=True) if producer.holder else True,
                    unit.check(producer.output, holder=producer.object_id, producer=True),
                    compare_values('eq', unit.facts.get('source'), producer.object_id),
                    compare_values('eq', unit.facts.get('actor'), actor),
                    compare_values('eq', unit.facts.get('amount'), 1, strict=True),
                    compare_values('eq', producer.quantity, 1, strict=True),
                    production.accepts(letter, unit.trigger, graph._commander_colors),
                    compile_fragment(production.spell_filter)(face)
                    if face is not None
                    else _ability_spend(graph, producer),
                )
            )
            if letter is None:
                # The supplier is known to spend mana even if its color is hidden.
                spent += 1
                continue
            if not isinstance(letter, str):
                return False
            unit = letter
        if unit is None:
            checks.append(None)
        elif isinstance(unit, str):
            if len(unit) != 1 or unit not in 'WUBRGC' or (symbol and unit not in symbol.split('/')):
                return False
            spent += 1
        elif contribute is not None:
            checks.append(contribute(unit, symbol))
        else:
            return False
    if total is not None and not spent <= total <= spent + sum(unit is None for unit in units):
        return False
    checks.append(_distinct_mana(graph, produced, activating))
    return conjunction(checks)


def allocate_ability_mana(
    graph: CompiledGraph,
    price: str | None,
    units: Sequence[Unit] | None,
    *,
    actor: str | None,
    total: int | None = None,
    activating: tuple[SourceAbilityId, str] | None = None,
) -> bool | None:
    """Check the proposed spend on an ability, including a fee at resolution.

    A mana receipt must remain available to this payer and cannot already
    name a cast. The caller supplies the occasion and the printed price.
    """
    return _allocate(graph, price, units, actor=actor, total=total, activating=activating)


def can_pay_counter_cost(part: Ability, proposal: Observation) -> bool | None:
    """An exact self debit needs the balance even when a removal proposal alone is legal."""
    from pipeline.transforms.strategy.named_counters import can_spend

    if part.output and part.output.event == 'counter-removed' and part.output.subject == 'self':
        return can_spend(proposal, amount=part.quantity)
    return True


def assess_activation(
    graph: CompiledGraph,
    edge: Ability,
    activation: Observation,
    units: Sequence[Unit] | None,
    *,
    window: RestrictionFacts,
    payments: Sequence[Observation] = (),
    modifiers: Sequence[Ability] = (),
) -> bool | None:
    """Check one proposed activation price and its restrictions (CR 118.3, 602.2b).

    Supply the spend explicitly in assess() order. None withholds the allocation,
    an empty sequence offers zero. A pool never chooses or proves a payment.
    The pending activation carries its own source, payer, occurrence and any X.
    For a life election place a pending two-life payment in each elected
    Phyrexian slot. This quotes the price without claiming it was paid.
    """
    from pipeline.transforms.strategy.replacement_rules import payment_permission
    from pipeline.transforms.strategy.typed_guards import _citation

    if (
        not CANONICAL
        or edge.kind != 'activated'
        or edge.payment_component
        or not edge.payment_id
        or activation.event != 'ability-activated'
        or activation.completed
        or not any(edge is e for e in graph.abilities)
        or _citation(window.source) != edge.source_id
        or (activation.action is not None and _citation(activation.action) != edge.source_id)
    ):
        return False
    cost = edge.cost
    if not cost or cost.additional or cost.loyalty is not None or cost.crew_power is not None:
        return None
    parts = tuple(p for p in graph.payment_components if p.payment_id == edge.payment_id)
    if not cost.mana and not parts:
        return None
    if (
        not graph._available(edge)
        or not _admitted_holder(graph, edge)
        or not graph.complete_payment(edge.payment_id, parts)
    ):
        return None
    facts = activation.facts
    identity = facts.get('activation_id')
    actor = facts.get('actor')
    checks = [
        True if activation.action and identity is not None else None,
        compare_values('eq', facts.get('object'), edge.object_id),
        compare_values('eq', window.holder, edge.object_id),
        compare_values('eq', actor, window.controller),
        graph.check_restrictions(edge, window).possible,
    ]
    # CR 117.1b, 605.3a. Explicit lack of priority differs from an
    # unspecified seat. Only a mana ability can use the payment window.
    if 'priority' in facts and (window.outside_payment or edge.is_mana_ability is False):
        checks.append(compare_values('eq', facts['priority'], True, strict=True))
    if edge.mode:
        checks.append(compare_values('eq', facts.get('choice'), edge.mode))
    for item in (activation, *payments):
        if item is activation or item.facts.get('object') == edge.object_id:
            for role in ('object_controller', 'source_controller'):
                if role in item.facts:
                    checks.append(compare_values('eq', item.facts[role], window.controller))
        use = item.announcement
        if use is not None and (
            not isinstance(use, ActionValues) or not use.owns(graph, edge) or use.identity_field != 'activation_id'
        ):
            return False
        if item.event == 'became-tapped':
            checks.append(_tappable(item))
        if item.cast_payment or item.facts.get('cast_id') is not None:
            return False
        checks.append(compare_values('eq', item.facts.get('activation_id'), identity))
        checks.append(compare_values('eq', item.facts.get('actor'), actor))
    use = activation.announcement
    # An event-only price still requires all its proposals and an empty spend.
    price = cost.mana or '{0}'
    # CR 107.4f. An explicit all-mana election keeps the colored slot
    # of each Phyrexian symbol. Never infer a life payment from missing mana.
    if not edge.mode and facts.get('choice') == 'mana' and '/P}' in price:
        price = ''.join('{' + symbol.removesuffix('/P') + '}' for symbol in mana_symbols(price))
    chosen_x = use.chosen_x if isinstance(use, ActionValues) else None
    if isinstance(use, ActionValues):
        checks.append(compare_values('eq', use.actor, actor))
    if chosen_x is not None:
        price = price.replace('{X}', '{' + str(chosen_x) + '}')
    supplied = {item.producer_key: item for item in payments}
    for part in parts:
        # Zero selected objects means no Event. Only this action's choice can prove zero.
        if payment_selection.sacrifice_x(part):
            checks.append(None if chosen_x is None else (part.key in supplied) == (chosen_x > 0))
        elif part.key not in supplied:
            return False
        else:
            checks.append(can_pay_counter_cost(part, supplied[part.key]))
    total = facts.get('mana_spent')
    if total is not None and (type(total) is not int or total < 0):
        return False
    checks.append(payment_permission(graph, edge, activation, modifiers, payments)[0])
    activating = (edge.source_id, identity) if isinstance(identity, str) else None
    if (
        not edge.mode
        and facts.get('choice') == 'life'
        and units
        and any(isinstance(unit, Observation) and unit.event != 'mana-produced' for unit in units)
    ):
        from pipeline.transforms.strategy.ability_proof import payment_events
        from pipeline.transforms.strategy.replacement_rules import _prohibition
        from pipeline.transforms.strategy.token_rules import Cost as Price

        # CR 107.4f. The elected symbol supplies its own conditional price.
        # Never add an unconditional life payment to the printed components.
        debit = Price(life=2)
        (loss,) = payment_events(debit)
        offered: list[Observation] = []

        def contribute(unit: Observation, symbol: str | None) -> bool | None:
            if (
                not symbol
                or not symbol.endswith('/P')
                or unit.event != loss.event
                or unit.completed
                or unit in offered
                or unit.cast_payment
                or unit.facts.get('cast_id') is not None
                or unit.announcement is not None
            ):
                return False
            offered.append(unit)
            bound = None
            if unit.facts.get('source') is not None:
                bound, _, _ = payment_evidence.bind_activation(graph, ((edge, activation), (edge, unit)))
            claimed = {'mana_symbol': symbol, 'choice': 'life', 'source_controller': actor, 'quantity': debit.life}
            return conjunction(
                (
                    bound,
                    True if unit.action else None,
                    payment_evidence.payment_seat((unit,), actor)[0],
                    *(
                        compare_values('eq', unit.facts[k], v, strict=True)
                        for k, v in claimed.items()
                        if k in unit.facts
                    ),
                    compare_values('eq', unit.facts.get('activation_id'), identity),
                    compare_values('eq', unit.facts.get('actor'), actor),
                    compare_values('eq', unit.facts.get('object'), actor),
                    compare_values('eq', unit.facts.get('amount'), debit.life, strict=True),
                    _prohibition(modifiers, unit, None)[0],
                )
            )

        checks.append(
            _allocate(graph, price, units, actor=actor, total=total, activating=activating, contribute=contribute)
        )
    else:
        checks.append(allocate_ability_mana(graph, price, units, actor=actor, total=total, activating=activating))
    return conjunction(checks)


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
    face: dict | None = None,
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
    used: set[str] = set()

    def contribute(unit: Observation, symbol: str | None) -> bool | None:
        """Only a cast can use its own contribution methods instead of mana."""
        component = components.get(unit.producer_key) if unit.producer_key else None
        if not component or component.casting:
            return False
        unit = payment_selection.with_materials(component, unit, bound)
        obj = payment_selection.unit_object(component, unit)
        if isinstance(obj, str):
            if obj in used:
                return False
            used.add(obj)
        amounts = (
            ()
            if CANONICAL
            else (
                compare_values('eq', unit.facts[field], 1, strict=True)
                for field in ('amount', 'quantity')
                if field in unit.facts
            )
        )
        return conjunction(
            (
                *amounts,
                _eligible(component, unit, symbol, caster),
                _component(graph, component, spell, unit, modifiers, roles),
            )
        )

    allocated = _allocate(graph, price, units, face=face, total=evidence.mana_spent, contribute=contribute)
    if allocated is False or price is None:
        return allocated
    checks.append(allocated)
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
    return conjunction(checks)


def _alternative(
    graph: CompiledGraph,
    action: regulations.Cast,
    identity: str | None,
    via: tuple[BoundProvision, PriceAction],
    decisions: Sequence[regulations.Decision],
    bans: Sequence[regulations.BanEvidence],
    battlefield: CandidatePool | None,
) -> tuple[bool | None, str | None, list[Ability]]:
    """Requote the elected price on this cast. A detached quote cannot identify its payer or occurrence."""
    from pipeline.transforms.strategy.ability_provisions import BoundProvision

    if not CANONICAL or len(via) != 2:
        return False, None, []
    bound, use = via
    if (
        not isinstance(bound, BoundProvision)
        or not isinstance(use, PriceAction)
        or not isinstance(bound.rule, (AlternativeManaPayment, ManaCostWaiver))
        or not bound.belongs_to(graph)
        or bound.edge.object_id != action.subject
        or use.source != bound.edge.source_id
        or use.base_price is not None
    ):
        return False, None, []
    card = graph._cards[bound.position]
    if use.card is not None and any(use.card.get(k, card.get(k)) != card.get(k) for k in ('oracle_id', 'mana_cost')):
        return False, None, []
    turns = {d.source.turn_player for d in decisions}
    turns.update(facts.turn_player for _, _, facts in bans)
    turns.add(use.turn_player)
    offer = quote(bound, use, graph=graph, pool=battlefield)
    eligible = conjunction(
        (
            offer.possible,
            compare_values('eq', use.identity, identity),
            compare_values('eq', use.actor, action.actor),
            len(turns - {None, 'either'}) <= 1,
        )
    )
    cost = offer.cost
    price = bound.edge.payment_id
    if not cost or not graph._available(bound.edge):
        return conjunction((eligible, None)), None, []
    if isinstance(bound.rule, ManaCostWaiver):
        return eligible, None if offer.mandatory else cost.mana, []
    if not price:
        return conjunction((eligible, None)), None, []
    parts = [p for p in graph.payment_components if p.payment_id == price]
    # A missing component or a separate unbound obligation cannot produce a free allocation.
    if (
        offer.mandatory
        or cost.additional
        or cost.loyalty is not None
        or len(parts) != len(cost.events)
        or not graph.complete_payment(price, parts)
    ):
        return eligible, None, []
    return eligible, cost.mana or '{0}', parts


def assess(
    graph: CompiledGraph,
    action: regulations.Cast,
    decisions: Sequence[regulations.Decision],
    spell: Observation,
    units: Sequence[Unit],
    *,
    timing: bool | None,
    via: Ability | CastOffer | Permission | tuple[BoundProvision, PriceAction] | None = None,
    increase: int | None = 0,
    reduction: int | None = 0,
    extras: Sequence[Observation] = (),
    modifiers: Sequence[Ability] = (),
    prior: Sequence[tuple[regulations.Decision, int | None]] = (),
    bans: Sequence[regulations.BanEvidence] = (),
    battlefield: CandidatePool | None = None,
) -> Assessment:
    """Propose generic units first, then colored symbols in printed order.

    A mana letter spends one mana. A completed single-unit mana activation
    with its symbol and this cast's receipt also checks the producer's filter.
    A pending payment names its graph component.
    None hides one unit's supplier. An omitted unit leaves a known shortfall.
    Supply mandatory nonmana Events separately, even after a full reduction.
    Supply the same battlefield as for regulations.resolve at casting.
    Bind printed X through the same cast's ActionValues on spell.announcement.
    A receipt checks the allocation but cannot supply a missing choice.
    Pass an admitted keyword cast or a selected immediate exile offer as via.
    An Adventure departure's permission changes only the origin. Assess it
    in the normal view of the same card, with a fresh cast occurrence.
    For a static alternative, pass (bound provision, PriceAction) as via
    and its actual payment proposals in extras. It grants no zone access.
    Compare the proposed route under its own prerequisites. An origin alone
    never elects a price or proves that a prior setup took place.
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
    # A native proposal can still price a competing route. All supplied
    # stamps must agree on one producer, and bind_pending below requires
    # the selected keyword itself before that route can be used.
    if facts.get('source', action.subject) != action.subject or not any(
        isinstance(producer, Ability)
        and spell.producer_key in (None, producer.key)
        and spell.action in (None, producer.source_id)
        and spell.cause in (None, producer.source_id)
        for producer in (cast, via)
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
    if CANONICAL and graph._outside_stack.get(cast.position, {}).get('adventure'):
        from pipeline.transforms.strategy import adventure_rules

        face = conjunction((face, adventure_rules.matches(proposed, spell.objects.get(action.subject))))
    if action.origin in ('hand', 'graveyard') and 'object_owner' in facts:
        if isinstance(via, Ability) and via.keyword_rule == 'flashback':
            from pipeline.transforms.strategy.ability_restrictions import _same_player

            owner = _same_player(facts['object_owner'], action.origin_player)
        else:
            owner = compare_values('eq', facts['object_owner'], action.origin_player)
        face = conjunction((face, owner))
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
    visible = sum(
        isinstance(unit, str) or (CANONICAL and isinstance(unit, Observation) and unit.event == 'mana-produced')
        for unit in units
    )
    if CANONICAL and compatible and identity and evidence.compatible:
        spent = evidence.mana_spent
    if visible and (spent is None or CANONICAL):
        spent = max(visible, spent or 0)
    # The selected route supplies both its origin and its base. A second
    # permission cannot repair an ineligible price, or waive additional costs.
    if choice and choice.battlefield is not None:
        if battlefield is not None and battlefield != choice.battlefield:
            return Assessment(spell, False, False)
        battlefield = choice.battlefield
    base = card.get('mana_cost')
    selected: bool | None = True
    alternative = False
    elected: Ability | None = None
    if via is not None:
        from pipeline.transforms.strategy import adventure_rules
        from pipeline.transforms.strategy.ability_provisions import BoundProvision
        from pipeline.transforms.strategy.provision_exile import CastOffer

        if prices:
            return Assessment(spell, False, False)
        if isinstance(via, tuple):
            if len(via) == 2 and isinstance(via[0], BoundProvision) and isinstance(via[0].rule, GrantedKeywordPrice):
                bound, use = via
                if (
                    not CANONICAL
                    or not bound.belongs_to(graph)
                    or not isinstance(use, PriceAction)
                    or use.source != bound.edge.source_id
                    or use.base_price is not None
                    or (use.card is not None and use.card != card)
                ):
                    return Assessment(spell, False, False)
                # CR 702.152. An alternative cost on a spell is issued by
                # a different object. Recheck the grant on this stack face.
                (gift,) = graph.dependency_roles(bound.edge)['grant']
                if gift is None or not graph._available(bound.edge) or not graph._available(gift):
                    return Assessment(spell, None, None)
                from pipeline.transforms.strategy.ability_restrictions import _same_player

                own = _same_player(action.actor, use.controller)
                grant_facts = {
                    'object': action.subject,
                    'actor': 'you',
                    'origin': 'stack',
                    'caster': None if own is None else 'you' if own else 'opponent',
                }
                proposal = Observation('ability-granted', grant_facts, {action.subject: proposed})
                accepted = graph.bind_pending(gift, proposal)[0]
                offer = quote(bound, replace(use, card=proposed))
                if offer.mandatory:
                    return Assessment(spell, None, None)
                selected = conjunction(
                    (
                        accepted,
                        use.dependencies,
                        offer.possible,
                        compare_values('eq', use.identity, identity),
                        compare_values('eq', use.actor, action.actor),
                    )
                )
                base = offer.cost.mana if offer.cost else None
                elected = bound.edge
            else:
                selected, base, grant_costs = _alternative(graph, action, identity, via, decisions, bans, battlefield)
                if selected is True and isinstance(via[0].rule, ManaCostWaiver):
                    # The waiver supplies a price. The native cast still owns the stack object.
                    snapshot = spell.objects.get(action.subject, {})
                    if any(snapshot.get(k, card.get(k)) != card.get(k) for k in ('oracle_id', 'mana_cost')):
                        return Assessment(spell, False, False)
                    elected = cast
            alternative = True
        elif isinstance(via, adventure_rules.Permission):
            selected = via.allows(graph, action, identity, facts)
            elected = cast
        elif isinstance(via, CastOffer):
            selected = via.waives(graph, action)
            base = '{0}'
            alternative = True
        elif (
            isinstance(via, Ability)
            and via.object_id == action.subject
            and any(edge is via for edge in graph.abilities)
            and via.output
            and via.output.event == 'spell-cast'
            and via.keyword_rule in ('flashback', 'foretell')
            and via.cost
            and via.cost.mana
        ):
            # Nonmana keyword prices require their own selected payment components.
            if via.cost.model_dump(exclude_defaults=True, exclude={'mana'}):
                return Assessment(spell, None, None)
            base = via.cost.mana
            pending = replace(
                named_spell, facts=dict(named_spell.facts, origin=action.origin, origin_player=action.origin_player)
            )
            selected = conjunction((action.priority, graph.bind_pending(via, pending)[0]))
        else:
            return Assessment(spell, False, False)
        if not isinstance(via, tuple):
            ordinary = selected
    route = regulations.resolve(
        graph,
        action,
        decisions,
        ordinary=ordinary,
        origin_prices=prices,
        battlefield=battlefield,
        chosen_x=chosen_x,
        timing=timing,
        mana_spent=spent,
        prior=prior,
        bans=bans,
    )
    from pipeline.transforms.strategy.ability_selection import is_targeting, selected_slots

    modes = ()
    if choice and choice.intrinsic_choices and isinstance(choice.edge.declaration, SpellAbility):
        modes = choice.modes
        route = conjunction((route, choice.modes_allowed, compare_values('eq', identity, choice.identity)))
        if spell.participants is None and any(
            is_targeting(s) for s in selected_slots(choice.edge.declaration, choice.edge.mode, modes)
        ):
            # An allocation can pay the price without proving the target announcement.
            route = conjunction((route, None))
    elif CANONICAL and any(
        result.object_id == cast.object_id
        and isinstance(result.declaration, SpellAbility)
        and (
            isinstance(result.declaration.choices, ConditionalChoices)
            or any(isinstance(slot, ConditionalTarget) for slot in result.declaration.targets)
        )
        for result in graph.abilities
    ):
        route = conjunction((route, None))
    if CANONICAL and spell.participants is not None:
        proof = spell.participants
        if not proof.matches_announcement(choice):
            return Assessment(spell, False, False)
        source = proof.edge
        declaration = source.declaration
        # Establish the issuer before consulting its list of required targets.
        if source.object_id != cast.object_id or not any(source is a for a in graph.abilities):
            route = False
        elif isinstance(declaration, SpellAbility):
            # CR 601.2c. Reuse the selected spell's assignment checks. Its
            # library choices and other resolution participants can wait.
            slots = selected_slots(declaration, source.mode, modes)
            targets = [s.id for s in slots if is_targeting(s)]
            if targets:
                supplied = set(proof.assignments) | set(proof.pools)
                if proof.actor not in (action.actor, 'you') or supplied - {s.id for s in slots}:
                    route = False
                else:
                    assignment = graph.participants(
                        source,
                        proof.assignments,
                        pools=proof.pools,
                        actor=proof.actor,
                        affiliations=proof.affiliations,
                        context=replace(spell.context(), action=source.source_id),
                        stack_identity=identity,
                    )
                    route = conjunction((route, *(assignment.participants.get(name) for name in targets)))
    route = conjunction((route, face, selected))
    if not compatible or (alternative and selected is False):
        return Assessment(spell, False, route)
    if choice and choice.kicker_count is not None and identity is None:
        return Assessment(spell, None, route)
    price = _price(graph, cast, increase, reduction, chosen_x, evidence.election, base=base)
    paid = _paid(
        graph,
        cast,
        action.actor,
        named_spell,
        price,
        units,
        extras,
        modifiers,
        components,
        grant_costs,
        evidence,
        proposed,
    )
    if alternative:
        # CR 107.3b. Granted Blitz retains the X in the spell's mana cost.
        zero_x = printed_x and '{X}' not in (base or '')
        paid = conjunction((paid, selected, compare_values('eq', chosen_x, 0, strict=True) if zero_x else True))
    result = Assessment(spell, paid, route, price)
    if via is None or isinstance(via, Ability):
        elected = via or cast
    if result.permitted is True and total and elected:
        object.__setattr__(result, '_election', (elected, total))
        if CANONICAL:
            spent_units = tuple(
                unit.funded_by.unit
                for unit in units
                if isinstance(unit, Observation) and unit.event == 'mana-produced' and unit.funded_by
            )
            object.__setattr__(result, '_spent', spent_units)
    return result


def paid_trigger(
    graph: CompiledGraph, edge: Ability, pending: Observation, allocation: Assessment | None
) -> bool | None:
    """Check one proposed use of a unit, separately from the legality of spending it."""
    from pipeline.transforms.strategy.mana_rules import shares_commander_type

    incoming = pending.trigger
    if not allocation or not incoming or not edge.trigger:
        return None
    if allocation.permitted is not True:
        return allocation.permitted
    if not allocation._election:
        return None
    issuer, total = allocation._election
    if incoming is not allocation.spell or incoming.cast_payment != total:
        return False
    (producer,) = graph.dependency_roles(edge)['created-by']
    if not producer or not _production_available(graph, producer):
        return None
    if not any(a is issuer and port.event == 'spell-cast' for a, port in graph.supplies):
        return None
    activation = pending.facts.get('activation_id')
    facts = incoming.facts.copy()
    checks = [
        compare_values('eq', facts.get('object'), total.spell),
        compare_values('eq', facts.get('actor'), 'you'),
        payment_evidence.cast_identity(issuer.object_id, incoming, [pending]) is not None,
        disjunction(compare_values('eq', activation, used) for key, used in allocation._spent if key == producer.key)
        if allocation._spent
        else None,
    ]
    if 'mana_spent' in facts:
        checks.append(compare_values('eq', facts['mana_spent'], total.mana_spent, strict=True))
    facts['mana_spent'] = total.mana_spent
    face = graph._cards[issuer.position]
    submitted = incoming.objects.get(total.spell, {})
    checks.append(compare_values('eq', submitted.get('type_line'), face.get('type_line')))
    if edge.requires_commander_type:
        shared = shares_commander_type(graph, face)
        checks.append(shared)
        if shared is True:
            facts.setdefault('shares_creature_type_with', 'commander')
    checks.append(replace(incoming, facts=facts)._check_predicates(edge.trigger, holder=edge.object_id))
    if edge.output and edge.output.event == 'spell-copied':
        # A stack identity names the paid cast. A matching printing alone cannot do that.
        for identity in (total.cast_id, pending.facts.get('object')):
            if isinstance(identity, str):
                snapshot = pending.objects.get(identity, {})
                for name in ('name', 'mana_cost', 'type_line'):
                    if name in snapshot and name in face:
                        checks.append(compare_values('eq', snapshot[name], face[name]))
        checks.append(compare_values('eq', pending.facts.get('original'), total.cast_id))
        checks.append(compare_values('ne', pending.facts.get('stack_identity'), total.cast_id))
    return conjunction(checks)


def paid_blitz(
    graph: CompiledGraph,
    allocation: Assessment,
    *,
    identity: str | None,
    spell: str | None,
    caster: str | None,
) -> tuple[Ability, ...] | None:
    """Project CR 702.152 consequences only for this elected, funded grant.

    Use the casting graph for the evidence. A later proposal can use the
    returned permanent's own abilities independently of the grantor. This
    supplies neither entry nor a death or end-step occurrence.
    """
    from pipeline.transforms.strategy import corpus_spells
    from pipeline.transforms.strategy.direct_graph import rule_edges

    if not allocation._election or not identity or not spell or not caster:
        return None
    issuer, total = allocation._election
    if (
        allocation.spell.cast_payment != total
        or allocation.permitted is not True
        or not total.matches(spell=spell, cast_id=identity, caster=caster)
        or not any(p.edge is issuer and isinstance(p.rule, GrantedKeywordPrice) for p in graph.provisions)
    ):
        return None
    (grant,) = graph.dependency_roles(issuer)['grant']
    if not grant or not graph._available(grant) or not graph._available(issuer):
        return None
    recipients = [a for a, port in graph.native if a.object_id == spell and port.event == 'spell-cast']
    if len(recipients) != 1:
        return None
    pos = recipients[0].position
    face = graph._cards[pos]
    # The shared keyword template also includes a cast. That operation is
    # already elected and must never be granted a second time.
    _, *rows = corpus_spells._permanent('Blitz', {'mana': face['mana_cost']}, 1, granted=True)
    # Scope the granted actions to this cast while retaining the printed grant.
    owner = (pos, grant.line, f'grant@{(grant.key, total.cast_id, total.caster)}')
    return tuple(
        replace(
            edge,
            branch=f'{owner[2]}-{edge.branch}',
            cast_payment=total,
            line=grant.line,
            source_clause=grant.source_clause,
            granted_by=grant.key,
            action_id=(owner, number),
        )
        for number, row in enumerate(rows, 1)
        for edge in rule_edges(row, [grant.evidence], face, pos, number, keyword='blitz', occurrence=grant.occurrence)
    )


def stack_exit(
    graph: CompiledGraph,
    allocation: Assessment,
    *,
    identity: str | None,
    spell: str | None,
    caster: str | None,
) -> tuple[bool | None, Ability | None]:
    """Check the elected cast and find its own CR 702.34a replacement, if any.

    A price total, graveyard origin or available keyword alone cannot supply
    an election. An absent exit on an elected Flashback route is incomplete.
    """
    if allocation.permitted is not True or not allocation._election:
        return allocation.permitted if allocation.permitted is not True else None, None
    issuer, total = allocation._election
    if allocation.spell.cast_payment != total or not total.matches(spell=spell, cast_id=identity, caster=caster):
        return False, None
    if not identity or not spell or not caster:
        return None, None
    if issuer.object_id != total.spell:
        if paid_blitz(graph, allocation, identity=identity, spell=spell, caster=caster):
            return True, None
        return False, None
    if any(a is issuer for a, _ in graph.native):
        return True, None
    if not any(a is issuer for a in graph.abilities) or not graph._available(issuer):
        return False, None
    if issuer.keyword_rule != 'flashback':
        return True, None
    exits = [
        a
        for a in graph.abilities
        if a.source_id == issuer.source_id
        and a.keyword_rule == issuer.keyword_rule
        and a.output
        and a.output.origin == 'stack'
        and a.output.event == 'card-exiled'
    ]
    if len(exits) != 1:
        return None, None
    exit_edge = exits[0]
    proposed = Observation(
        'card-exiled',
        {'object': total.spell, 'origin': 'stack', 'actor': 'you', 'cast_id': identity, 'caster': caster},
        {total.spell: graph.cards[issuer.position]},
        action=exit_edge.source_id,
        cast_payment=total,
    )
    return graph.bind_pending(exit_edge, proposed)[0], exit_edge
