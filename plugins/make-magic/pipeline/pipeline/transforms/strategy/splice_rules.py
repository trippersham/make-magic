"""CR 702.47 and 612.10. Splice adds a price and text to one other spell."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from pipeline.transforms.strategy.casting_costs import CastingCost, SelectedCost
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.event_evidence import Ability, ActionId, CastPaymentTotal, Observation
    from pipeline.transforms.strategy.participant_assignments import Member
    from pipeline.transforms.strategy.regulations import BanEvidence, Cast, Decision
    from pipeline.transforms.strategy.token_rules import Cost

EVENTS: dict[str, str] = {}
TERMS = {'Splice': ('property:splice', 'card-revealed')}
KEYWORDS = {
    'Splice': 'Cite the quality and complete mana price, e.g. Splice onto Arcane {2}{U}. Author the spell separately.'
}


_HOSTS = {'splice onto arcane': 't:arcane', 'splice onto instant or sorcery': 't:instant or t:sorcery'}


def resolve(term: str, clause: str, line: int) -> list[dict]:
    """The keyword reader has verified the entire printed member, including the price."""
    from pipeline.transforms.strategy.casting_costs import mana_symbols
    from pipeline.transforms.strategy.corpus_properties import _property

    label, _, price = clause.rpartition(' ')
    if term != 'Splice' or label.casefold() not in _HOSTS:
        raise ValueError('Expected a supported Splice quality and a mana price')
    mana_symbols(price)
    reveal = {'event': 'card-revealed', 'subject': 'self', 'actor': 'you', 'origin': 'hand', 'fragment': ''}
    return [_property(line, term), {'line': line, 'cost': {'mana': price}, 'effects': [{'output': reveal}]}]


@dataclass(frozen=True, slots=True)
class Splice:
    """A candidate price on the host. No use or payment follows from discovery."""

    edge: Ability
    operation: Literal['cast'] = 'cast'
    verb: Literal['regulate'] = 'regulate'

    @property
    def price(self) -> CastingCost:
        from pipeline.transforms.strategy.casting_costs import CastingCost

        return CastingCost(kind='optional', line=self.edge.line, cost=self.edge.cost)


def bound(graph: CompiledGraph, action: Cast | None) -> Iterator[Splice]:
    """The cited quality restricts the host separately for each hand ability."""
    from pipeline.transforms.strategy.fragments import compile_fragment

    sources = {e.source_id for e in graph.abilities if e.property_name == e.keyword_rule == 'splice'}
    if not sources:
        return
    for edge in graph.abilities:
        if (
            edge.source_id in sources
            and edge.keyword_rule == 'splice'
            and edge.output
            and edge.output.event == 'card-revealed'
            and edge.payment_id
            and edge.cost
            and (action is None or action.subject != edge.object_id)
        ):
            quality = _HOSTS.get((edge.source_clause or '').rpartition(' ')[0].casefold())
            if quality and (
                action is None
                or (
                    not action.permanent_spell
                    and any(
                        p.event == 'spell-cast'
                        and e.object_id == action.subject
                        and compile_fragment(quality)(graph._cards[e.position])
                        for e, p in graph.native
                    )
                )
            ):
                yield Splice(edge)


@dataclass(frozen=True, slots=True)
class Evidence:
    """Payment survives a counter. The resolving instructions have one source on the stack."""

    paid: bool | None
    price: SelectedCost
    revealed: tuple[Observation, ...] = ()
    instructions: tuple[Ability, ...] = ()
    mana: tuple[Observation, ...] = ()


def _instructions(graph: CompiledGraph, position: int) -> tuple[Ability, ...]:
    """Preserve each admitted spell result once, excluding target announcements and properties."""
    from pipeline.transforms.strategy.ability_contract import SpellAbility
    from pipeline.transforms.strategy.graph_observation import Selector

    return tuple(
        edge
        for edge in graph.select(Selector(position, kind='spell'))
        if isinstance(edge.declaration, SpellAbility)
        and edge.printed_result
        and not graph.derived_from(edge)
        and edge.object_id == str(position)
    )


def _additions(
    graph: CompiledGraph,
    action: Cast,
    cast_id: str,
    payment: CastPaymentTotal | None,
    reveals: Sequence[Observation],
    price: SelectedCost,
) -> tuple[Evidence, dict[ActionId, Cost], tuple[int, ...]]:
    """Bind simultaneous hand reveals to the selected base before checking payment."""
    from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction

    checks: list[bool | None] = []
    routes = {r.edge.key: r for r in graph.discover_regulations(action) if isinstance(r, Splice)}
    guests = []
    shown = []
    expected = {}
    for reveal in reveals:
        route = routes.get(reveal.producer_key) if reveal.producer_key else None
        if not route or route.edge.position in guests:
            return Evidence(False, price), {}, ()
        edge = route.edge
        assert edge.payment_id and edge.cost
        guests.append(edge.position)
        valid, observation = graph.bind_pending(edge, reveal)
        shown.append(observation)
        facts = reveal.facts
        checks.extend(
            (
                valid,
                compare_values('eq', facts.get('cast_id'), cast_id),
                compare_values('eq', facts.get('origin_player'), action.actor),
                facts.get('caster') in (None, action.actor),
                all(facts.get(key) in (None, 'you', action.actor) for key in ('owner', 'object_owner')),
                facts.get('destination') in (None, 'hand'),
                facts.get('token', False) is False,
                reveal.cast_payment in (None, payment),
            )
        )
        selected = route.price.select(price.base_mana, pay_optional=True)
        expected[edge.payment_id] = edge.cost
        price = price.model_copy(update={'additional': price.additional + selected.additional})

    return Evidence(conjunction(checks), price, tuple(shown)), expected, tuple(guests)


def evidence(
    graph: CompiledGraph,
    action: Cast,
    *,
    cast_id: str,
    payment: CastPaymentTotal | None,
    reveals: Sequence[Observation],
    paid: Mapping[ActionId, Cost] | None,
    resolves: bool | None,
    controller: str | None,
    targets: Mapping[str, tuple[Member, ...]] | None = None,
    current: Member | None = None,
    ordinary: bool | None,
    timing: bool | None,
    decisions: Sequence[Decision] = (),
    bans: Sequence[BanEvidence] = (),
) -> Evidence:
    """Check one fixed-price cast, including an empty or ordered simultaneous reveal (CR 601.2b).

    Supply the actual additional components by payment holder and the total on this cast.
    A reveal alone cannot establish payment. Supply the original single target at announcement
    and its current identity and the host controller at resolution. Countering the host leaves the payment intact.
    """
    from pipeline.transforms.strategy import regulations
    from pipeline.transforms.strategy.casting_costs import SelectedCost
    from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction
    from pipeline.transforms.strategy.combat_events import _identity
    from pipeline.transforms.strategy.event_evidence import Observation
    from pipeline.transforms.strategy.typed_guards import PredicateContext

    host = next((a for a, port in graph.native if port.event == 'spell-cast' and a.object_id == action.subject), None)
    if not host:
        raise ValueError('Expected a native host spell in the proposed graph')
    card = graph._cards[host.position]
    price = SelectedCost(base_mana=card.get('mana_cost'), modes=(), additional=())
    matches = payment.matches(spell=host.object_id, cast_id=cast_id, caster=action.actor) if payment else None
    checks: list[bool | None] = [
        matches,
        True if _identity(cast_id) and action.origin else None,
        True if _identity(action.actor) and action.actor != 'you' else None,
        regulations.resolve(
            graph,
            action,
            decisions,
            ordinary=ordinary,
            timing=timing,
            bans=bans,
            mana_spent=payment.mana_spent if payment and matches else None,
        ),
    ]
    if action.origin == 'hand':
        checks.append(compare_values('eq', _identity(action.origin_player), _identity(action.actor)))
    if action.mana_value is not None:
        checks.append(compare_values('eq', action.mana_value, price.total_mana))
    added, expected, guests = _additions(graph, action, cast_id, payment, reveals, price)
    if added.paid is False:
        return added
    checks.append(added.paid)
    price = added.price
    shown = added.revealed
    checks.extend(
        (
            compare_values('eq', payment.mana_spent, price.total_mana, strict=True) if payment else None,
            paid == expected if paid is not None else None,
        )
    )
    # A single targeted host must have a legal choice at announcement (CR 702.47b).
    instructions = []
    targeted = None
    for position in (host.position, *guests):
        effects = _instructions(graph, position)
        if not effects or position in graph.incomplete:
            checks.append(None)
        for edge in effects:
            if edge.conditions or edge.requires or edge.optional or edge.mode or edge.payment_id:
                checks.append(None)
            if edge.targets:
                if targeted or not edge.single_target:
                    checks.append(None)
                targeted = edge
            instructions.append(edge)

    if targeted:
        from pipeline.transforms.strategy.graph_observation import Selector

        announcements = [
            e
            for e in graph.select(Selector(targeted.position, 'became-target'))
            if e.source_id == targeted.source_id and e.action_id == targeted.action_id
        ]
        if len(announcements) != 1 or not targets:
            checks.append(None)
        elif set(targets) != {announcements[0].selection_id} or any(len(group) != 1 for group in targets.values()):
            checks.append(False)
        else:
            checks.append(graph.participants(targeted, targets, actor=action.actor).possible)
    elif targets:
        checks.append(False)

    permitted = conjunction(checks)
    if permitted is not True:
        return Evidence(permitted, price)
    result = Evidence(True, price, tuple(shown))
    if resolves is not True or not _identity(controller):
        return result

    if targeted and targets:
        # One remaining legal target is necessary here. A decoy cannot replace the choice.
        ((slot, (chosen,)),) = targets.items()
        if not current or (current.identity, current.kind, current.position) != (
            chosen.identity,
            chosen.kind,
            chosen.position,
        ):
            return result
        context = None
        if current.identity and current.resolution is not None:
            context = PredicateContext(
                {'cast_id': cast_id}, {current.identity: current.resolution}, action=targeted.source_id
            )
            current = replace(current, position=None)
        if graph.participants(targeted, {slot: (current,)}, actor=controller, context=context).possible is not True:
            return result

    # CR 702.47c. The printed cause remains inspectable, but the spell produces the mana.
    mana = tuple(
        Observation(
            'mana-produced',
            {
                'source': host.object_id,
                'object': host.object_id,
                'actor': 'you',
                'controller': controller,
                'amount': edge.quantity,
                'mana_ability': edge.is_mana_ability,
                'tapped_for_mana': False,
                'cast_id': cast_id,
            },
            {host.object_id: deepcopy(card)},
            cause=edge.source_id,
            action=host.source_id,
            producer_key=edge.key,
            cast_payment=payment,
        )
        for edge in instructions
        if edge.production and edge.output and edge.output.subject == 'self'
    )
    return replace(result, instructions=tuple(instructions), mana=mana)
