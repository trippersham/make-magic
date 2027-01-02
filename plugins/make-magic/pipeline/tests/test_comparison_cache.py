"""Unit tests for the shared semantic-dump cache (``comparison.cache``).

Offline tests use a temporary store and an in-memory lake. They
lock the key scheme (reuses ``engine_cache.input_hash``, deck-input payload), the
two-layer freshness (input hash + ``DUMP_CACHE_VERSION``), the JSONL round-trip,
idempotent persist, and agreement with an uncached resolve after input edits.
"""

from __future__ import annotations

import sys
from dataclasses import replace

import pytest

from pipeline.transforms.comparison import DeckDump, LakeContext, SemanticDumpCache, cached_deck_dump
from pipeline.transforms.comparison.cache import (
    DUMP_CACHE_VERSION,
    DumpCacheRecord,
    dump_input_hash,
    load_cache,
    make_record,
    persist,
)
from pipeline.transforms.comparison.deck_semantics import deck_from_cards, resolve_deck_dump
from pipeline.transforms.strategy import engine_cache, load_assets
from pipeline.transforms.strategy.combo import normalize_combo


def _deck(cards: list[dict], bracket: int = 3) -> dict:
    return {'name': 'Test Deck', 'cards': cards, 'bracket': bracket}


def _dump(tag: str = 'x') -> DeckDump:
    return DeckDump(
        semantic_dump={'attributes': [tag]},
        degree_axes={'ramp': {'n': 24}},
        power_profile={'mean_efficiency': 0.26},
        curve={'mean_cmc': 3.83},
        identity_gap=0.185,
    )


def test_incomplete_v3_keys_are_stale(tmp_path) -> None:
    deck = _deck([{'name': 'Sol Ring', 'oracle_id': '1'}])
    persist(make_record('d', 'd', deck, _dump(), dump_version=3), tmp_path)
    assert load_cache(tmp_path).fresh_dump('d', dump_input_hash(deck)) is None


def test_deck_dump_carries_combo_projection_roundtrip(tmp_path) -> None:
    """DeckDump now carries n_win_combos + a small core_combos projection; JSONL round-trips."""
    dump = DeckDump(
        semantic_dump={'attributes': ['combo']},
        degree_axes={},
        power_profile={},
        curve={},
        n_win_combos=2,
        core_combos=[
            {'label': 'Win the game', 'win_kind': 'rule', 'requires': ['Demonic Consultation', "Thassa's Oracle"]},
            {'label': 'Infinite mill', 'win_kind': 'card', 'requires': ['Brain Freeze', 'Underworld Breach']},
        ],
    )
    deck = _deck([{'name': 'Sol Ring', 'oracle_id': '1'}])
    record = make_record('combo-deck', 'Combo Deck', deck, dump)
    persist(record, tmp_path)
    got = load_cache(tmp_path).get('combo-deck')
    assert got is not None
    assert got.dump.n_win_combos == 2
    assert got.dump.core_combos[0]['requires'] == ['Demonic Consultation', "Thassa's Oracle"]
    assert record.dump_version == DUMP_CACHE_VERSION


def test_deck_dump_from_dict_defaults_combo_fields_backward_safe() -> None:
    """A legacy record (no combo keys) rehydrates to the safe defaults (sibling reads this)."""
    legacy = {'semantic_dump': {}, 'degree_axes': {}, 'power_profile': {}, 'curve': {}}
    dump = DeckDump.from_dict(legacy)
    assert dump.n_win_combos == 0
    assert dump.core_combos == []


def test_key_reuses_engine_cache_input_hash_not_a_fork() -> None:
    deck = _deck([{'name': 'Sol Ring', 'oracle_id': 'oid1', 'role': None}], bracket=3)
    # The dump key is engine_cache.input_hash over the cheap deck-input payload —
    # same hashing primitive as the engine cache, different payload.
    card = {
        'name': 'Sol Ring',
        'oracle_id': 'oid1',
        'role': None,
        'type_line': None,
        'cmc': None,
        'mana_cost': None,
        'oracle_text': None,
        'otags': [],
        'keywords': [],
        'color_identity': [],
    }
    payload = {'cards': [engine_cache.input_hash(card)], 'bracket': 3, 'evidence': None}
    assert dump_input_hash(deck) == engine_cache.input_hash(payload)


def test_key_is_order_independent_in_card_list() -> None:
    a = _deck([{'name': 'Sol Ring', 'oracle_id': '1'}, {'name': 'Island', 'oracle_id': '2'}])
    b = _deck([{'name': 'Island', 'oracle_id': '2'}, {'name': 'Sol Ring', 'oracle_id': '1'}])
    assert dump_input_hash(a) == dump_input_hash(b)


def test_duplicate_cards_retain_their_own_metadata_and_multiplicity() -> None:
    a = {'name': 'Island', 'oracle_id': '2', 'otags': ['a', 'b']}
    b = {**a, 'otags': ['c']}
    key = dump_input_hash(_deck([a, b]))
    assert key == dump_input_hash(_deck([b, a]))
    assert key != dump_input_hash(_deck([a, a]))
    assert key != dump_input_hash(_deck([a, b, b]))


def test_key_changes_on_deck_edit() -> None:
    base = _deck([{'name': 'Sol Ring', 'oracle_id': '1'}])
    edited = _deck([{'name': 'Mana Crypt', 'oracle_id': '9'}])
    assert dump_input_hash(base) != dump_input_hash(edited)


def test_roundtrip_through_jsonl(tmp_path) -> None:
    deck = _deck([{'name': 'Sol Ring', 'oracle_id': '1'}])
    record = make_record('test-deck', 'Test Deck', deck, _dump('rt'))
    persist(record, tmp_path)
    loaded = load_cache(tmp_path)
    got = loaded.get('test-deck')
    assert got is not None
    assert got.dump.semantic_dump == {'attributes': ['rt']}
    assert got.dump.degree_axes == {'ramp': {'n': 24}}
    assert got.dump.identity_gap == 0.185
    assert got.dump.strength is None  # reserved slot default


def test_freshness_two_layers(tmp_path) -> None:
    deck = _deck([{'name': 'Sol Ring', 'oracle_id': '1'}])
    record = make_record('d', 'd', deck, _dump())
    persist(record, tmp_path)
    cache = load_cache(tmp_path)
    key = dump_input_hash(deck)
    assert cache.is_fresh('d', key)
    assert cache.fresh_dump('d', key) is not None
    # A different deck input is stale (input-hash miss).
    assert not cache.is_fresh('d', 'deadbeef')
    assert cache.fresh_dump('d', 'deadbeef') is None
    # A newer extraction version is stale (version miss).
    assert not cache.is_fresh('d', key, dump_version=DUMP_CACHE_VERSION + 1)


def test_persist_is_idempotent_for_a_fresh_slug(tmp_path) -> None:
    deck = _deck([{'name': 'Sol Ring', 'oracle_id': '1'}])
    record = make_record('d', 'd', deck, _dump())
    persist(record, tmp_path)
    persist(record, tmp_path)  # second write is a no-op (already fresh)
    store = tmp_path / 'semantic_dumps.jsonl'
    assert len([ln for ln in store.read_text().splitlines() if ln.strip()]) == 1


def test_missing_store_loads_empty(tmp_path) -> None:
    cache = load_cache(tmp_path / 'does-not-exist')
    assert isinstance(cache, SemanticDumpCache)
    assert cache.is_empty


def test_record_to_from_record_is_stable() -> None:
    deck = _deck([{'name': 'Sol Ring', 'oracle_id': '1'}])
    record = make_record('d', 'Name', deck, _dump('z'))
    rebuilt = DumpCacheRecord.from_record(record.to_record())
    assert rebuilt == record


def test_from_dict_legacy_without_engine_loads_tolerant() -> None:
    """KEEP tolerant (the one real partial producer): ``from_dict`` runs on EVERY JSONL line
    at load — including genuine pre-``engine`` (v1) legacy records — BEFORE the version filter
    discards them. A missing ``engine`` key is therefore real, so it loads tolerantly to the
    behavior-preserving ``{}`` default and never raises. (Reverts the round-1
    ``or empty_engine_surface()`` coercion, which no writer emits and which guarded nothing.)"""
    legacy = {'semantic_dump': {}, 'degree_axes': {}, 'power_profile': {}, 'curve': {}}
    assert DeckDump.from_dict(legacy).engine == {}


@pytest.fixture
def deck_and_context():
    """Keep the same resolved deck while changing one input to the real dump at a time."""

    class Lake:
        def __init__(self):
            self.tags = {'mana-rock', 'ramp'}

        def resolve(self, name):
            assert name == 'Arcane Signet'
            return '1', 'Artifact', self.tags

    meta = {'arcane signet': {'oracle_id': '1', 'cmc': 2, 'keywords': [], 'color_identity': []}}
    # Match by ID despite the alias. The walk writes its verdict back to this row.
    combo = normalize_combo('v', ['Alias'], ['1'], 'Win the game')
    ctx = LakeContext(Lake(), meta, [combo], load_assets())
    return deck_from_cards('Test Deck', [('Arcane Signet', False)], ctx), ctx


def test_comparison_without_test_packages(deck_and_context, monkeypatch):
    """Installed wheels omit the reproducibility harness and its fixture data."""
    excluded = ('pipeline.transforms.strategy.tests', 'pipeline.transforms.recommend.tests')
    # Collection can preload submodules, which bypass lookup of the parent package.
    for name in {*excluded, *sys.modules}:
        if name.startswith(excluded):
            monkeypatch.setitem(sys.modules, name, None)
    deck, ctx = deck_and_context
    dump = resolve_deck_dump(deck, ctx)
    assert dump.semantic_dump['pool'] == [['Arcane Signet', '1']]
    assert dump.curve['early_ramp_le2'] == 1


@pytest.mark.parametrize('change', ['otags', 'cmc', 'lake_tags', 'lake_meta', 'combo', 'config'])
def test_warm_dump_tracks_resolve_inputs(deck_and_context, tmp_path, change):
    deck, ctx = deck_and_context
    first, hit = cached_deck_dump(deck, ctx, store_dir=tmp_path)
    assert not hit
    assert first.curve['early_ramp_le2'] == 1
    assert first.n_win_combos == 1

    if change == 'otags':
        deck['cards'][0]['otags'] = []
    elif change == 'cmc':
        deck['cards'][0]['cmc'] = 4
    elif change == 'lake_tags':
        ctx.lake.tags.clear()
    elif change == 'lake_meta':
        ctx.meta['arcane signet']['cmc'] = 4
    elif change == 'combo':
        ctx.combos[0]['result'] = 'Infinite colorless mana'
    elif change == 'config':
        ctx.assets = load_assets(ctx.assets.cfg.with_overrides(combo_win_min=1))

    expected = resolve_deck_dump(deck, ctx)
    assert expected != first
    actual, hit = cached_deck_dump(deck, ctx, store_dir=tmp_path)
    assert actual == expected
    assert not hit
    reloaded, hit = cached_deck_dump(deck, ctx, store_dir=tmp_path)
    assert hit
    assert reloaded == expected


def test_name_matched_combo_appears_and_disappears(deck_and_context, tmp_path):
    deck, ctx = deck_and_context
    cached_deck_dump(deck, ctx, store_dir=tmp_path)
    ctx.combos.append(normalize_combo('second', [' ARCANE   SIGNET '], [], 'Infinite colorless mana'))
    added, hit = cached_deck_dump(deck, ctx, store_dir=tmp_path)
    assert not hit
    assert added.semantic_dump['archetype_identity']['n_detected_combos'] == 2
    ctx.combos.pop()
    removed, hit = cached_deck_dump(deck, ctx, store_dir=tmp_path)
    assert not hit
    assert removed.semantic_dump['archetype_identity']['n_detected_combos'] == 1


def test_hit_ignores_order_walk_outputs_and_unrelated_data(deck_and_context, tmp_path, monkeypatch):
    deck, ctx = deck_and_context
    ctx.combos.append(normalize_combo('second', ['Arcane Signet'], [], 'Infinite colorless mana'))
    first, _ = cached_deck_dump(deck, ctx, store_dir=tmp_path)

    def unexpected_resolve(*args, **kwargs):
        pytest.fail('a warm hit must not resolve the deck')

    monkeypatch.setattr('pipeline.transforms.comparison.deck_semantics.resolve_deck_dump', unexpected_resolve)
    deck['cards'][0]['otags'].reverse()
    deck['cards'][0]['notes'] = object()
    ctx.combos.reverse()
    ctx.combos[0]['win'] = True
    ctx.combos[0]['_walk_verdict'] = object()
    ctx.meta['unrelated'] = {'cmc': object()}
    ctx.combos.append({'oids': [], 'norm_names': ['missing'], 'result': object()})
    second, hit = cached_deck_dump(deck, ctx, store_dir=tmp_path)
    assert hit
    assert second.semantic_dump == first.semantic_dump


def test_warm_dump_invalidates_on_event_catalog_change(deck_and_context, tmp_path):
    """A taxonomy refresh can change the catalog without changing the settings."""
    deck, ctx = deck_and_context
    cached_deck_dump(deck, ctx, store_dir=tmp_path)
    events = dict(ctx.assets.events)
    draw = events['draw-a-card']
    events['draw-a-card'] = dict(draw, triggers=[*draw['triggers'], 'other-draw-trigger'])
    ctx.assets = replace(ctx.assets, events=events)
    updated, hit = cached_deck_dump(deck, ctx, store_dir=tmp_path)
    assert not hit
    assert updated == resolve_deck_dump(deck, ctx)
    assert cached_deck_dump(deck, ctx, store_dir=tmp_path)[1]
