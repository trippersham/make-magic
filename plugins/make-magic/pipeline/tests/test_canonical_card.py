"""Unit tests for `CanonicalCard` and its lossless card-dict converters (#160 T1 Phase 0).

Offline + fixture-free. Locks the seam contract: the converters round-trip the engine/lake
card-dict shape losslessly, map `cmc` ↔ `mana_value`, keep `oracle_id` as identity (None =
unresolved), and ignore deck-membership keys (`role`/`quantity`). No consumer imports this
yet — Phase 0 defines the type + converters only.
"""

from __future__ import annotations

from pipeline.contracts.canonical_card import CanonicalCard, from_card_dict, to_card_dict

# A fully-populated engine/lake card dict — every canonical key the engine reads.
_FULL = {
    'name': 'Sol Ring',
    'oracle_id': 'oid-sol-ring',
    'cmc': 1.0,
    'mana_cost': '{1}',
    'type_line': 'Artifact',
    'colors': [],
    'color_identity': [],
    'produced_mana': ['C'],
    'keywords': [],
    'oracle_text': '{T}: Add {C}{C}.',
    'power': None,
    'toughness': None,
    'otags': ['mana-rock', 'ramp'],
    'otag_buckets': ['ramp'],
}


def test_dict_round_trip_is_byte_exact_for_a_full_card() -> None:
    """A fully-populated card dict survives dict → CanonicalCard → dict unchanged."""
    assert to_card_dict(from_card_dict(_FULL)) == _FULL


def test_model_round_trips_through_the_dict() -> None:
    """CanonicalCard → dict → CanonicalCard is identity (model-side round-trip)."""
    cc = CanonicalCard(name='Sol Ring', oracle_id='oid-sol-ring', mana_value=1.0, otags=['mana-rock'])
    assert from_card_dict(to_card_dict(cc)) == cc


def test_cmc_maps_to_mana_value_both_directions() -> None:
    """The dict's `cmc` key is this model's `mana_value` — the one field rename in the seam."""
    assert from_card_dict({'name': 'x', 'cmc': 3.0}).mana_value == 3.0
    assert to_card_dict(CanonicalCard(name='x', mana_value=3.0))['cmc'] == 3.0


def test_name_only_is_an_unresolved_card() -> None:
    """A pre-release / unresolved card is representable with `name` alone (oracle_id None)."""
    cc = from_card_dict({'name': 'Future Spoiler'})
    assert cc.oracle_id is None and cc.mana_value is None
    assert from_card_dict(to_card_dict(cc)) == cc


def test_deck_membership_keys_are_ignored() -> None:
    """`role`/`quantity` are deck-entry concerns, not card identity — the converter drops them."""
    cc = from_card_dict({'name': 'Sol Ring', 'oracle_id': 'oid-sol-ring', 'role': 'commander', 'quantity': 1})
    assert cc == CanonicalCard(name='Sol Ring', oracle_id='oid-sol-ring')
    assert 'role' not in to_card_dict(cc) and 'quantity' not in to_card_dict(cc)


# --------------------------------------------------------------------------- #
# #165 — honest converter: `to_card_dict` lowers EVERY canonical field, carrying
# explicit `None` / `[]` for absent inputs. It does NOT omit default-valued keys,
# so the lowered dict is NOT "absent-equivalent" under `d.get(k, default)` —
# consumers MUST read with `or default`. This test pins that honest behavior.
# --------------------------------------------------------------------------- #


def test_sparse_dict_lowers_to_explicit_none_and_empty_lists() -> None:
    """A name-only card lowers to the full key set with explicit None / [] — never omitted."""
    lowered = to_card_dict(from_card_dict({'name': 'Future Spoiler'}))
    assert lowered == {
        'name': 'Future Spoiler',
        'oracle_id': None,
        'cmc': None,
        'mana_cost': None,
        'type_line': None,
        'colors': [],
        'color_identity': [],
        'produced_mana': [],
        'keywords': [],
        'oracle_text': None,
        'power': None,
        'toughness': None,
        'otags': [],
        'otag_buckets': [],
    }


def test_lowered_dict_is_not_absent_equivalent_under_get_default() -> None:
    """The honesty crux (#165): the key is PRESENT with None, so `.get(k, default)` returns
    None — NOT the default. Consumers must coerce with `or default`, as the docstring states."""
    lowered = to_card_dict(from_card_dict({'name': 'Future Spoiler'}))
    assert 'cmc' in lowered
    assert lowered.get('cmc', 0.0) is None  # the default is NOT used — the key exists
    assert (lowered.get('cmc') or 0.0) == 0.0  # the documented, correct way to read it
