"""Typed schema for the a-priori engine-isolation surface.

This is the authoritative shape of the dict that :func:`strategy_graph.elect_engine_units`
produces and that the deck-comparison + recommend engines consume. It lives here, beside the
producer, so the one schema is typed ONCE at its source: annotating the producer makes pyright
verify every emitted dict literal against these ``TypedDict``\\ s, and the comparison consumers
import the same names instead of re-reading a raw ``dict[str, Any]``. A drifted key (a typo on
either side) then fails the type check instead of silently reading ``None``.

STRUCTURE-ONLY. These types describe the graph-isolation surface; they never carry a
strategy label or a strength score (those are separate contracts).
"""

from __future__ import annotations

from typing import NotRequired, TypedDict

__all__ = (
    'CommanderLoop',
    'EngineEntry',
    'EngineIsolation',
    'RankedUnit',
)


class EngineEntry(TypedDict):
    """One per-event engine unit, before mass election (the ``engines`` list).

    Emitted once per event that has an in-deck producer/consumer pair, plus once per
    pure-event-cycle event whose only enablers are live relay gates (``relay_loop``).
    """

    event: str
    interior_node: str | None
    enabler: str | None
    kind: str  # 'recursive-engine' | 'static-payoff'
    producers: list[str]
    consumers: list[str]
    payoff_archetypes: list[str]
    mass: float
    #: present (and ``True``) only on a producer-only pure-event-cycle unit.
    relay_loop: NotRequired[bool]


class RankedUnit(TypedDict):
    """One mass-elected, Jaccard-deduped engine unit (the ``ranked_units`` list)."""

    event: str
    interior_node: str | None
    mass: float
    share: float
    formation_mode: str
    recursive: bool
    commander_coupled: bool
    marginal: bool
    payoff_archetypes: list[str]


class CommanderLoop(TypedDict):
    """The commander-anchored loop probe (``commander_loop``; ``None`` when no commander)."""

    commander: list[str]
    produces: list[str]
    consumes: list[str]
    reaches_back_to: list[str]
    closes: bool


class EngineIsolation(TypedDict):
    """The full a-priori engine-isolation surface returned by ``elect_engine_units``."""

    relay_hubs: list[str]
    ranked_units: list[RankedUnit]
    engines: list[EngineEntry]
    forward_chains: list[list[str]]
    commander_loop: CommanderLoop | None
    determinism: str
    note: str
