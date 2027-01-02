"""Player roles supplied by an incoming Event, shared by selection and its result."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pipeline.transforms.strategy.ability_resolution import _DAMAGE
from pipeline.transforms.strategy.bindings import Guard
from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction, disjunction
from pipeline.transforms.strategy.combat_events import _identity
from pipeline.transforms.strategy.event_evidence import Ability, Observation
from pipeline.transforms.strategy.typed_guards import PredicateContext

if TYPE_CHECKING:
    from pipeline.transforms.strategy.participant_assignments import CandidatePool


def attack_destination_guard() -> Guard:
    """Compare a resolution attacker with the player attacked on the trigger."""
    return Guard(snapshot='resolution', condition='event.attack_target == event.trigger_destination')


def trigger_witness(edge: Ability, context: PredicateContext) -> Observation | None:
    """Bind the supplied trigger snapshot to this action before checking its player roles."""
    incoming, port = context.trigger, edge.trigger
    if incoming is None or port is None:
        return None
    if any(action is not None and action != edge.source_id for action in (context.action, incoming.action)):
        return None
    return Observation(
        incoming.event if incoming.event is not None else port.event,
        dict(incoming.facts),
        dict(incoming.objects),
        dict(incoming.resolution) if incoming.resolution is not None else None,
        cause=incoming.cause,
        action=edge.source_id,
    )


def trigger_player(edge: Ability, context: PredicateContext | None, *, damage: bool) -> tuple[bool | None, str | None]:
    """Check the incoming player role once, even if the proposed group is empty."""
    port = edge.trigger
    if not port:
        return False, None
    if damage:
        if port.event not in _DAMAGE or port.subject != 'player':
            return False, None
        # The damage source and the ability holder are distinct from the victim.
        role, domain = 'object', 'victim_type'
    elif port.event in ('creature-attacks', 'player-is-attacked', 'creature-unblocked'):
        role, domain = 'attack_target', 'attack_target_kind'
    else:
        return False, None
    if context is None or context.trigger is None:
        return None, None
    incoming = context.trigger
    witness = trigger_witness(edge, context)
    if witness is None:
        return False, None
    kind = compare_values('eq', incoming.facts.get(domain), 'player')
    # An actor category cannot identify an individual opposing seat.
    identity = _identity(incoming.facts.get(role)) if kind is True else None
    if port.event == 'player-is-attacked' and incoming.event is None:
        return None, None
    return conjunction((kind, witness.check(port, holder=edge.object_id), True if identity else None)), identity


def attacking(player: str | None, defender: str | None, attackers: CandidatePool | None) -> bool | None:
    """One attacker must supply both roles. Repeated witnesses still qualify a player only once."""
    if attackers is None:
        return None
    matches: list[bool | None] = []
    known: dict[tuple[str, int], str] = {}
    for attacker in attackers.members:
        if attacker.kind != 'object':
            raise ValueError('An attacker must be an object')
        if not attacker.identity or not attacker.identity.strip():
            matches.append(None)
            continue
        # Repeated evidence is harmless. A single occurrence cannot have two
        # different controllers or destinations in the same snapshot.
        controller = None if attacker.controller == 'either' else attacker.controller
        row = (controller, attacker.facts.get('attack_target_kind'), attacker.facts.get('attack_target'))
        # Keep known fields for conflict detection only. A match still needs one complete row.
        for index, value in enumerate(row):
            if isinstance(value, str) and value.strip():
                prior = known.setdefault((attacker.identity, index), value)
                if compare_values('ne', prior, value, strict=True) is True:
                    return False
        matches.append(
            conjunction(
                (
                    compare_values('eq', controller, player),
                    compare_values('eq', attacker.facts.get('attack_target_kind'), 'player'),
                    compare_values('eq', attacker.facts.get('attack_target'), defender),
                )
            )
        )
    if not attackers.complete:
        matches.append(None)
    return disjunction(matches)
