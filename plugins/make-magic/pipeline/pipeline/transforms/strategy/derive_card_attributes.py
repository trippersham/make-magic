# Phase-A card-intrinsic attribute derivation
# ---------------------------------------------------------------------------
# The otag->CardAttribute derivation shared by the FACTS layer
# (:func:`.strategy_graph.compute_facts`, per deck) and the Phase-A combo-edge
# authoring (:mod:`.combo_edges`, ADR 0021 B1).  Extracted to its own module so
# the two reads of a card's attributes resolve through one named rule and never
# drift (ADR 0001 one-named-rule).
from __future__ import annotations

from typing import Any

from pipeline.transforms.strategy.assets import (
    EDHREC_ATTR_SLUGS,
    ENCH_ATTR_SLUGS,
    StrategyAssets,
)
from pipeline.transforms.strategy.distill_strategies import synth_attrs_for
from pipeline.transforms.strategy.query import CardView


def derive_card_attributes(closure: set[str], assets: StrategyAssets) -> set[str]:
    """Union the otag-derived CardAttributes for one card's otag closure.

    This is the otag->attribute derivation shared by :func:`.strategy_graph.compute_facts`
    (per deck) and the Phase-A combo-edge authoring (:mod:`.combo_edges`,
    ADR 0021 B1), so the two reads of a card's attributes never drift
    (ADR 0001 one-named-rule).  Synth attributes (card-field predicates) are
    NOT included here -- :func:`.strategy_graph.compute_facts` unions those separately
    from the full card via :func:`.distill_strategies.synth_attrs_for`.
    """
    # One matcher (ADR 0009): a CardAttribute -- bucket or payoff -- is carried iff
    # its compiled ``card_attributes`` query matches the card's otag closure. The
    # closure is the ancestor-closed otag set, so a view over just those otags
    # resolves every ``otag:`` query; this replaced the separate bucket
    # (OR-of-slug) and payoff (slug-intersection) tests with identical membership.
    # The event-anchor / enchantment / EDHREC lines stay direct closure
    # intersections (already clean ``otag:name`` membership, out of scope).
    view = CardView(otags=frozenset(closure), keywords=frozenset(), type_line='', oracle_text_lower='', mana_cost='')
    attrs = {name for name, pred in assets.card_attr_preds if pred(view)}
    attrs |= closure & assets.event_anchors
    attrs |= closure & ENCH_ATTR_SLUGS
    attrs |= closure & EDHREC_ATTR_SLUGS
    return attrs


def derive_full_card_attributes(card: dict[str, Any], assets: StrategyAssets) -> set[str]:
    """The complete per-card attribute set: otag-derived plus synthesized attributes.

    Composes the two halves of a card's attribute reading under one named rule
    (ADR 0001): :func:`derive_card_attributes` over the card's lowercased otag
    closure, unioned with :func:`.distill_strategies.synth_attrs_for` over the
    compiled card-field predicates. This is the full reading the recommend anchor
    index and the comparison card-attribute join both key against, so the two read a
    card's attributes identically and never drift. :func:`.strategy_graph.compute_facts`
    performs the same union inline on the byte-parity-held engine path.
    """
    closure = {t.lower() for t in card.get('otags', [])}
    return derive_card_attributes(closure, assets) | synth_attrs_for(card, assets.synth_predicates)
