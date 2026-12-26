"""Bind placement kinds and expose player resources on the same direct Ability."""

from pipeline.transforms.strategy.ability_events import PlacementResult, PlayerResult
from pipeline.transforms.strategy.card_rules import Endpoint
from pipeline.transforms.strategy.event_evidence import Ability

# All these Events check placement guards. Only resource Events imply a placement in reverse (ADR 0025).
_RESOURCES = frozenset({'rad', 'experience', 'energy'})
PLAYER_COUNTERS = _RESOURCES | {'poisoned'}


def declared_counter_kind(ability: Ability) -> str | None:
    """Read the declared result only. A guard can restrict a kind but cannot supply it."""
    out = ability.output
    if not out or (out.event != 'counter-placed' and out.event not in _RESOURCES):
        return None
    result = ability.printed_result
    if isinstance(result, PlacementResult) and result.event == out.event == 'counter-placed':
        return result.counter_kind
    if isinstance(result, PlayerResult) and out.subject == 'player' and result.event == out.event in _RESOURCES:
        return out.event
    return None


def placement_alias(ability: Ability) -> Endpoint | None:
    """Keep the same recipient and guards. A secondary port cannot prove an earlier selection."""
    out = ability.output
    if not out or out.subject != 'player' or ability.from_results or ability.unresolved_actor:
        return None
    kind = ability.counter_kind
    # Like Toxic and Infect, report poison for a known player side. No total or loss follows (ADR 0024).
    if kind == 'poison' and out.actor != 'either' and declared_counter_kind(ability) == kind:
        return out.model_copy(update={'event': 'poisoned'})
    if kind not in _RESOURCES or out.event not in ('counter-placed', kind):
        return None
    event = kind if out.event == 'counter-placed' else 'counter-placed'
    return out.model_copy(update={'event': event})
