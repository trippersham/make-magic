"""Unit test for `deck_semantics.card_attributes` after the CanonicalCard seam migration
(#160 T1 Phase 1). Proves the attribute-node projection is byte-identical when built through
`CanonicalCard` (via `from_card_dict`/`to_card_dict`) instead of raw dicts.

Offline + hermetic: a minimal assets stub exposes only the members the derivation reads
(`card_attr_preds` / `event_anchors` / `synth_predicates`), so no lake is needed.
"""

from __future__ import annotations

from typing import Any, cast

from pipeline.transforms.comparison.deck_semantics import LakeContext, card_attributes


class _MinimalAssets:
    """Only the three members `derive_full_card_attributes` touches."""

    card_attr_preds = (('ramp', lambda v: 'mana-rock' in v.otags),)
    event_anchors: frozenset[str] = frozenset()
    synth_predicates = (('vehicle', lambda v: 'vehicle' in v.type_line.lower()),)


def _ctx() -> LakeContext:
    return LakeContext(lake=None, meta={}, combos=[], assets=cast(Any, _MinimalAssets()))


def test_card_attributes_node_is_byte_identical_through_canonical_card() -> None:
    """Each card → an oracle_id-keyed node; the seam migration must not move a single field.

    The otag `mana-rock` derives `ramp`; the type line derives the synth attr `vehicle`; `cmc`
    maps to `mv`; `role == commander` sets the flag. (RED control: breaking the `cmc`→`mv`
    map or dropping a field changes the asserted node.)
    """
    deck = {
        'cards': [
            {
                'name': 'Sol Ring',
                'oracle_id': 'oid-sol-ring',
                'cmc': 1.0,
                'type_line': 'Artifact Vehicle',
                'otags': ['mana-rock'],
                'role': 'commander',
            }
        ]
    }
    assert card_attributes(deck, _ctx()) == [
        {
            'oracle_id': 'oid-sol-ring',
            'name': 'Sol Ring',
            'attrs': ['ramp', 'vehicle'],
            'mv': 1.0,
            'type_line': 'Artifact Vehicle',
            'commander': True,
        }
    ]


def test_card_attributes_unresolved_and_non_commander() -> None:
    """A name-only (unresolved) non-commander card: oracle_id None, mv 0.0, commander False."""
    deck = {'cards': [{'name': 'Future Spoiler', 'otags': ['mana-rock']}]}
    assert card_attributes(deck, _ctx()) == [
        {
            'oracle_id': None,
            'name': 'Future Spoiler',
            'attrs': ['ramp'],
            'mv': 0.0,
            'type_line': '',
            'commander': False,
        }
    ]
