"""Unit test for `deck_semantics.card_attributes` after the CanonicalCard seam migration
(#160 T1 Phase 1). Proves the attribute-node projection is byte-identical when built through
`CanonicalCard` (via `from_card_dict`/`to_card_dict`) instead of raw dicts.

Offline + hermetic: a minimal assets stub exposes only the members the derivation reads
(`card_attr_preds` / `event_anchors` / `synth_predicates`), so no lake is needed.
"""

from __future__ import annotations

from typing import Any, cast

import pytest
from pydantic import ValidationError

from pipeline.transforms.comparison.deck_semantics import (
    CardContractError,
    LakeContext,
    card_attributes,
)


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


# --------------------------------------------------------------------------- #
# #166 — the strict input contract is INTENTIONAL: a malformed card is a
# programming error surfaced as a clean `CardContractError`, never a raw
# `KeyError` / `pydantic.ValidationError` leaking the seam internals. No in-tree
# producer emits these shapes (the sole caller `build_deck_dump` feeds well-formed
# cards via `resolve_reference` → `attach_meta`); the enforcement only bites bugs.
# --------------------------------------------------------------------------- #


def test_card_missing_name_raises_clean_contract_error_not_keyerror() -> None:
    """A card dict with no `name` is malformed — a clean contract error, not a raw KeyError."""
    with pytest.raises(CardContractError) as excinfo:
        card_attributes({'cards': [{'oracle_id': 'oid-x'}]}, _ctx())
    assert 'name' in str(excinfo.value)
    # The raw leak this replaces was a bare KeyError from `d['name']`.
    assert not isinstance(excinfo.value, KeyError)


def test_mistyped_field_raises_clean_contract_error_not_pydantic() -> None:
    """`power` must be a string; an int is a malformed card → clean error naming card + field,
    NOT a raw `pydantic.ValidationError` (which is what leaks on the pre-enforcement code)."""
    with pytest.raises(CardContractError) as excinfo:
        card_attributes({'cards': [{'name': 'Bad Card', 'power': 2}]}, _ctx())
    exc = excinfo.value
    # CardContractError subclasses ValueError (so the CLI tracebacks it as the defect it is),
    # but it must NOT be a raw pydantic ValidationError — the whole point of the contract.
    assert not isinstance(exc, ValidationError)
    assert 'Bad Card' in str(exc) and 'power' in str(exc)


def test_empty_string_cmc_raises_clean_contract_error() -> None:
    """`cmc: ''` cannot become a `mana_value: float` → clean contract error, not raw pydantic."""
    with pytest.raises(CardContractError) as excinfo:
        card_attributes({'cards': [{'name': 'Bad Card', 'cmc': ''}]}, _ctx())
    assert not isinstance(excinfo.value, ValidationError)
    assert 'Bad Card' in str(excinfo.value)


def test_otags_none_coerces_to_empty_list_deliberately() -> None:
    """The one deliberately-lenient rule: `otags: None` coerces to `[]` (documented), so a
    card that carries an explicit None otags still produces a node (no attrs derived)."""
    deck = {'cards': [{'name': 'Plain Card', 'otags': None}]}
    assert card_attributes(deck, _ctx()) == [
        {
            'oracle_id': None,
            'name': 'Plain Card',
            'attrs': [],
            'mv': 0.0,
            'type_line': '',
            'commander': False,
        }
    ]
