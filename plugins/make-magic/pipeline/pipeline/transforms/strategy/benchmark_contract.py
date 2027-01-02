"""Check graph witnesses and encode observations for archived retention cases.

The archive omits filters and identity. Verify dependencies and restrictions
on the graph itself, where each supplier and alternative is still visible.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from pipeline.transforms.strategy.card_rules import Endpoint
from pipeline.transforms.strategy.event_evidence import Ability, AbilityKey
from pipeline.transforms.strategy.graph_observation import CompiledGraph, Interaction, Selector
from pipeline.transforms.strategy.payment_expressions import (
    PaymentChoice,
    RepeatedExile,
    VariableLife,
    VariableSacrifice,
)

type Claim = tuple[int, str, str]
type Claims = frozenset[Claim]


@dataclass(frozen=True)
class Projections:
    """Encode printed claims at the two resolutions stored in retention bundles.

    Keep observations outside the frozen scope separate for archive replay.
    Retention checks both sets for contradictions.
    """

    basic: Claims
    linked: Claims
    additional_basic: Claims
    additional_linked: Claims


# These codes belong to the frozen Basic and Linked data format. They deliberately
# discard object filters and identity, and must never be used to decide eligibility.
_ACTOR = {'you': 'y', 'opponent': 'o', 'either': 'a'}
_SUBJECT = {'self': 's', 'created': 'c', 'player': 'p', 'any': 'd', 'other': 'd', 'deck': 'd'}
_ENTRY = {'artifact-enters', 'permanent-enters-battlefield', 'land-enters-battlefield', 'creature-enters-battlefield'}


def _port(port: Endpoint | None, *, listener: bool = False) -> str:
    """Collapse equivalent entry, token and mana forms at the archive's resolution."""
    if port is None:
        return '-'
    event = port.event
    subject = _SUBJECT[port.subject]
    if subject == 's' and event in _ENTRY:
        event = 'permanent-enters-battlefield'
    if event == 'food-created':
        event = 'token-created'
    if listener and event == 'token-created' and subject == 'c':
        subject = 'd'
    if not listener and event == 'mana-produced':
        subject = 's'
    return f'{event}.{_ACTOR[port.actor]}.{subject}'


def _price(ability: Ability) -> str:
    """Count price kinds once, including symbolic and alternative casting costs."""
    cost = ability.cost
    if cost is None and ability.mana and ability.output and ability.output.event == 'mana-produced':
        cost = ability.mana.cost
    if not cost:
        return '-'
    if cost.additional:
        return {VariableLife: 'l', VariableSacrifice: 'f', RepeatedExile: 'h', PaymentChoice: 'v'}[
            type(cost.additional)
        ]
    # Basic and Linked record Crew as one price, including its selected taps.
    crew = ability.printed_number is not None and ability.printed_number.name == 'crew'
    kinds = {
        'm': cost.mana is not None,
        't': cost.tap,
        'p': cost.tap_permanent is not None and not crew,
        'f': cost.sacrifice is not None,
        's': cost.sacrifice_self,
        'd': bool(cost.discard),
        'l': cost.life is not None,
        'r': cost.remove_counter is not None,
        'c': cost.put_counter is not None,
        'b': cost.return_permanent is not None,
        'e': cost.exile_from_graveyard is not None,
        'h': cost.exile_from_hand is not None,
        'g': cost.exile_self_from_graveyard,
        'x': cost.exile_self_from_hand,
        'u': cost.unattach is not None,
        'w': crew or cost.crew_power is not None,
        'j': cost.loyalty is not None,
    }
    result = ''.join(sorted(code for code, present in kinds.items() if present))
    if not result:
        raise ValueError('Unmapped price in archived projection')
    return result


def project(snapshot: CompiledGraph, *, position: int = 0, mode_prices: frozenset[int] = frozenset()) -> Projections:
    """Project one selected face. Union each view independently across reviewed faces.

    Supply known mode-priced headers for incomplete historical casting evidence.
    Native actions, granted uses and token holders remain inspectable in the graph.
    The archive records printed operations and treats payments as prices only.
    """
    if not any(source.position == position for source in snapshot.sources):
        raise ValueError('Position outside the compiled fixture')
    basic: set[Claim] = set()
    linked: set[Claim] = set()
    from pipeline.transforms.strategy.casting_payments import CONTRIBUTIONS

    payments = {a.key for a in snapshot.payments}
    native_casts = {
        a.object_id: port for a, port in snapshot.native if a.position == position and port.event == 'spell-cast'
    }
    # The archived single-card instrument only saw derived targeting and
    # attachment when the card itself listened for or required the event.
    # Keep other targeting and attachment evidence in the additional sets.
    requested = {a.trigger.event for a in snapshot.abilities if a.position == position and a.trigger}
    requested.update(r.endpoint.event for a in snapshot.abilities if a.position == position for r in a.requires)
    additional_basic: set[Claim] = set()
    additional_linked: set[Claim] = set()
    secondary: dict[AbilityKey, list[Endpoint]] = {}
    for a, port in snapshot.secondary:
        # A searcher and the found card represent one search. The activation
        # marker only counts in the absence of a specific result at this scope.
        if port.event not in ('search-library', 'ability-activated'):
            secondary.setdefault(a.key, []).append(port)
    outcomes: dict[tuple[int, int, str, str], set[str]] = {}
    for a in snapshot.abilities:
        if a.position != position or a.holder is not None or a.granted_by is not None or not a.line:
            continue
        header = a.ability_line or a.line
        trigger = _port(a.trigger, listener=True)
        if a.trigger:
            basic.add((header, 'in', trigger.partition('.')[0]))
            linked.add((header, 'in', trigger))
        price = _price(a)
        if price != '-':
            priced_mode = header in mode_prices or (a.casting and a.casting.kind == 'spree')
            for code in price:
                claim = (a.line if priced_mode else header, 'pay', code)
                basic.add(claim)
                linked.add(claim)
        group = outcomes.setdefault((header, a.line, trigger, price), set())
        for port in secondary.get(a.key, ()):
            if port.event in ('became-target', 'permanent-attached') and port.event not in requested:
                additional_basic.add((a.line, 'out', port.event))
                additional_linked.add((a.line, 'out', f'{_port(port)}|{trigger}|{price}'))
            else:
                group.add(_port(port))
        # The archive paired each printed contribution with the cast it
        # can pay for. Preserve that view only when both ports still exist.
        if (
            a.key in payments
            and a.payment_component is not None
            and a.keyword_rule in CONTRIBUTIONS
            and (cast := native_casts.get(a.object_id)) is not None
        ):
            group.add(_port(cast))
        # An automatic consequence of paying a price is not a printed effect.
        if (snapshot.derived_from(a) or a).key in payments:
            continue
        if a.property_name:
            group.add(f'property:{a.property_name}')
        elif port := a.output or a.activation:
            group.add(_port(port))

    for (_, line, trigger, price), results in outcomes.items():
        if any(not result.startswith('ability-activated.') for result in results):
            results.discard('ability-activated.y.s')
        for result in results:
            basic.add((line, 'out', result.partition('.')[0]))
            linked.add((line, 'out', f'{result}|{trigger}|{price}'))
    return Projections(
        frozenset(basic), frozenset(linked), frozenset(additional_basic - basic), frozenset(additional_linked - linked)
    )


type Finding = Literal['supported', 'missing', 'unknown', 'mismatch']
type Expectation = Literal['supported', 'incompatible', 'absence']


def operation(snapshot: CompiledGraph, query: Selector) -> Finding:
    """One complete operation suffices, whether primary, native or rule-derived."""
    if snapshot.select(query) or any(query.matches(a, port) for a, port in snapshot.supplies):
        return 'supported'
    return 'missing'


def restriction(snapshot: CompiledGraph, query: Selector, qualifies: Callable[[Ability], bool | None]) -> Finding:
    """Check every selected primary result against an independent restriction.

    Select broadly enough to include a sibling that omits the restriction.
    Keep the predicate out of the selector so the omission remains observable.
    """
    alternatives = snapshot.select(query)
    if not alternatives:
        return 'missing'
    checks = [qualifies(a) for a in alternatives]
    if False in checks:
        return 'mismatch'
    return 'unknown' if None in checks else 'supported'


def dependency(snapshot: CompiledGraph, result: Selector, prior: Selector) -> Finding:
    """Require the named operation on every route to the selected result.

    A bypass needs a nonmatching supplier for every required role. A missing
    reference leaves the proof incomplete unless a bypass is already known.
    """

    def requires(ability: Ability) -> bool | None:
        roles = snapshot.dependency_roles(ability).values()
        if all(any(a is not None and not prior.matches(a) for a in group) for group in roles):
            return False
        return None if any(None in group for group in roles) else True

    return restriction(snapshot, result, requires)


def matches(answer: Interaction, expected: Expectation) -> bool:
    """Verify the receipt before accepting a witnessed outcome of the requested kind."""
    if expected not in ('supported', 'incompatible', 'absence'):
        raise ValueError('An expectation must name a verifiable outcome')
    answer.verify()
    return answer.status == expected
