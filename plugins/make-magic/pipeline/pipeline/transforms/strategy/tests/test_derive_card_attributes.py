"""Unit tests for the card-intrinsic attribute derivation (ADR 0001 one-named-rule).

Covers :func:`derive_full_card_attributes`, the composed per-card rule the recommend
anchor index and the comparison card-attribute join both call. A full ``StrategyAssets``
compiles only from the lake, so the stand-in below isolates the union offline: the
derivation reads only ``card_attr_preds`` / ``event_anchors`` (the otag-closure half)
and ``synth_predicates`` (the card-field half).
"""

from __future__ import annotations

from typing import cast

from pipeline.transforms.strategy.assets import StrategyAssets
from pipeline.transforms.strategy.derive_card_attributes import derive_full_card_attributes


class _MinimalAssets:
    """Hermetic stand-in exposing only the three members the full derivation reads."""

    #: otag-closure predicate: a card carries ``ramp`` iff its closure holds ``mana-rock``.
    card_attr_preds = (('ramp', lambda v: 'mana-rock' in v.otags),)
    event_anchors: frozenset[str] = frozenset()
    #: card-field predicate: a card carries ``vehicle`` iff its type line says Vehicle.
    synth_predicates = (('vehicle', lambda v: 'vehicle' in v.type_line.lower()),)


def test_derive_full_card_attributes_unions_otag_and_synth() -> None:
    """The full per-card rule unions the otag-closure half with the card-field synth half.

    Guards the one-named-rule shared by the recommend anchor index and the comparison
    card-attribute join: dropping either half (e.g. the synth union) is a behavior
    change, not a refactor, so this test fails if the composition is broken.
    """
    assets = cast(StrategyAssets, _MinimalAssets())
    card = {'otags': ['Mana-Rock'], 'type_line': 'Artifact Vehicle'}

    attrs = derive_full_card_attributes(card, assets)

    assert 'ramp' in attrs  # otag-closure half (the closure is lowercased before matching)
    assert 'vehicle' in attrs  # card-field synth half


def test_derive_full_card_attributes_otags_lowercased() -> None:
    """Mixed-case otags resolve the same key the lake registers (closure is lowercased)."""
    assets = cast(StrategyAssets, _MinimalAssets())
    assert 'ramp' in derive_full_card_attributes({'otags': ['MANA-ROCK']}, assets)
