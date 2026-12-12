"""Typed schema for the comparison engine surface (``DeckDump.engine``).

``deck_semantics.engine_surface_from_facts`` flattens the strategy engine's
``facts['engines']`` (+ the elected ``engine_units`` isolation) into the layer-② / ④
surface the comparison + recommend engines read. This module types that surface at its
producer, so pyright verifies the normalizer emits the schema and the consumers read it
with checked keys. The nested per-unit / loop shapes are the strategy engine's own
(:mod:`pipeline.transforms.strategy.engine_types`), reused here rather than re-modelled.

STRUCTURE-ONLY — the engine isolation, never a strength score or a strategy label.
"""

from __future__ import annotations

from typing import Any, TypedDict

from pipeline.transforms.strategy.engine_types import CommanderLoop, RankedUnit

__all__ = (
    'NormalizedEngine',
    'NormalizedEventEntry',
    'Surface',
    'empty_engine_surface',
)


class NormalizedEventEntry(TypedDict):
    """One event's in-deck producer/consumer anchor (``NormalizedEngine.events`` value)."""

    producers: list[str]
    consumers: list[str]
    mass: float | None
    kind: str | None


class NormalizedEngine(TypedDict):
    """The flattened engine surface stored in ``DeckDump.engine`` (layer ② / ④)."""

    # Each component is a dict (``{events, n_events, ...}``); the comparison engine_diff
    # reads it via ``.get('n_events')`` etc. Loosely typed (``dict``) until a dedicated
    # component schema is pinned with engine_diff strict.
    convergent_event_components: list[dict[str, Any]]
    ranked_units: list[RankedUnit]
    relay_hubs: list[str]
    commander_loop: CommanderLoop | None
    forward_chains: list[list[str]]
    events: dict[str, NormalizedEventEntry]


class Surface(TypedDict):
    """The ``{engine, card_attributes}`` pair ``intent_diff.diff_intent`` reads."""

    engine: NormalizedEngine
    card_attributes: list[dict[str, Any]]


def empty_engine_surface() -> NormalizedEngine:
    """A fresh, valid all-empty :class:`NormalizedEngine` (the ``DeckDump.engine`` default)."""
    return {
        'convergent_event_components': [],
        'ranked_units': [],
        'relay_hubs': [],
        'commander_loop': None,
        'forward_chains': [],
        'events': {},
    }
