"""Bind placement kinds and expose player resources on the same direct Ability."""

from pipeline.transforms.strategy.ability_events import PlacementResult, PlayerResult
from pipeline.transforms.strategy.card_rules import Endpoint
from pipeline.transforms.strategy.event_evidence import Ability

# The Event catalog splits these player resources (ADR 0025). 'poisoned'
# describes a loss condition, which a single placement cannot establish.
PLAYER_COUNTERS = frozenset({'rad', 'experience', 'energy'})


def declared_counter_kind(ability: Ability) -> str | None:
    """Read the declared result only. A guard can restrict a kind but cannot supply it."""
    out = ability.output
    if not out or (out.event != 'counter-placed' and out.event not in PLAYER_COUNTERS):
        return None
    result = ability.printed_result
    if isinstance(result, PlacementResult) and result.event == out.event == 'counter-placed':
        return result.counter_kind
    if isinstance(result, PlayerResult) and out.subject == 'player' and result.event == out.event in PLAYER_COUNTERS:
        return out.event
    return None


def placement_alias(ability: Ability) -> Endpoint | None:
    """Keep the same recipient and guards. A secondary port cannot prove an earlier selection."""
    out = ability.output
    if not out or out.subject != 'player' or ability.counter_kind not in PLAYER_COUNTERS:
        return None
    if out.event not in ('counter-placed', ability.counter_kind) or ability.from_results or ability.unresolved_actor:
        return None
    event = ability.counter_kind if out.event == 'counter-placed' else 'counter-placed'
    return out.model_copy(update={'event': event})
