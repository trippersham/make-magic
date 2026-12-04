"""Phase 6 — the MANDATORY behavioral acceptance gate for ``collection compare``.

Proves each of the four archetypal pairs' REAL play-difference actually surfaces from
the SHIPPED comparison pipeline (the exact code path ``collection compare`` runs:
``cached_deck_dump`` → ``diff_identity`` / ``diff_engine`` / ``diff_execution`` /
``diff_intent`` → ``comparison_payload`` / ``render_text``). A passing unit test is not the
deliverable — the surfaced strategic reading is — so each test asserts the KIND of
difference (tolerant to number drift on the rebased base) and prints the ACTUAL readings
(run with ``-s`` to see them; the transcript is archived in the Phase-6 outbox).

The four readings (plan Phase 6):

1. **Wakanda vs precon** (WITH the frozen T'Challa snapshot) — the ≥4-MV-artifact-CAST
   lean (``artifact-cast-mv4`` as a ``counter-placed`` producer, layer ②) surfaces ONLY
   with the snapshot; the default path is byte-identical; strength is reported with basis.
2. **World Reclaimer vs precon** — land-loop ACCESS: the convergent land-sac SCC + closing
   commander loop + relay hubs (recursion-land / reanimate-land / crucible), not a bare
   sac total; a value grind that closes, not a certified infinite.
3. **Nick Fury vs cEDH Nick Fury** — the speed/interaction/quality gap (early ramp ~3 vs
   ~23, counterspells ~1 vs ~9, orthogonal identity) PLUS the win-combo delta: the cEDH list
   closes on named two-/three-card kills (Oracle/Consultation, Underworld Breach lines) while
   the owned list has none — now surfaced in the compare render (the win-combo DETECTOR; the
   engine-family edges stay #90-deferred, ``combo_event_edges=None``).
4. **Queza vs Liesa** — draw-start (Queza's draw-a-card loop) vs lifegain-loop (Liesa),
   over a near-identical lifegain/burn identity, both closing the shared life-loss-drain
   drain loop (the shared "lifetrade" kill).

Lake-gated: the offline suite has no lake, so this module SKIPS there (keeping ``pytest``
green without a lake) and runs wherever ``MAKE_MAGIC_DATA_DIR`` points at a ready lake.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from pipeline.collection.resolver import lake_status

pytestmark = pytest.mark.skipif(
    lake_status() != 'ready',
    reason='needs a hydrated primary lake (set MAKE_MAGIC_DATA_DIR to a ready lake); offline suite skips',
)

_FIX = Path(__file__).parent.parent / 'fixtures' / 'comparison'
_PAIRS = _FIX / 'pairs'
_SNAPSHOT = (
    Path(__file__).parent.parent.parent
    / 'pipeline'
    / 'transforms'
    / 'strategy'
    / 'tests'
    / 'fixtures'
    / 'machine_vocab_tchalla_frozen.json'
)


@pytest.fixture(scope='module')
def ctx():
    from pipeline.transforms.comparison import LakeContext

    return LakeContext.build()


@pytest.fixture(scope='module')
def ranker():
    from pipeline.transforms.comparison.value_density import load_value_table, value_density

    table = load_value_table()

    def _rank(rec: dict[str, Any]) -> float:
        return value_density(set(rec.get('attrs') or ()), float(rec.get('mv') or 0.0), table=table)

    return _rank


def _spec(path: Path, key: str) -> dict[str, Any]:
    return json.loads(path.read_text())[key]


def _deck(spec: dict[str, Any], ctx, *, bundle: str = 'owned'):
    from pipeline.transforms.comparison.deck_semantics import deck_from_cards

    entries = [(name, bool(is_cmd)) for name, is_cmd in spec['entries']]
    return deck_from_cards(spec['name'], entries, ctx, bracket=spec.get('bracket') or 3, bundle=bundle)


def _run_compare(name_a, dump_a, hit_a, name_b, dump_b, hit_b, ranker) -> tuple[dict[str, Any], str]:
    """The exact ``collection compare`` orchestration over two resolved dumps."""
    from pipeline.transforms.comparison.engine_diff import diff_engine
    from pipeline.transforms.comparison.execution_diff import diff_execution
    from pipeline.transforms.comparison.identity_diff import diff_identity
    from pipeline.transforms.comparison.intent_diff import diff_intent
    from pipeline.transforms.comparison.report import comparison_payload, render_text

    id_diff = diff_identity(dump_a.semantic_dump, dump_b.semantic_dump)
    exec_diff = diff_execution(dump_a.execution_surface(), dump_b.execution_surface())
    engine_diff = diff_engine(dump_a.engine, dump_b.engine, a_name=name_a, b_name=name_b)
    intent_diff = diff_intent(
        dump_a.intent_surface(),
        dump_b.intent_surface(),
        a_name=name_a,
        b_name=name_b,
        a_ranker=ranker,
        b_ranker=ranker,
    )
    payload = comparison_payload(
        id_diff,
        exec_diff,
        a_name=name_a,
        b_name=name_b,
        a_identity_gap=dump_a.identity_gap,
        b_identity_gap=dump_b.identity_gap,
        cache_hits=(hit_a, hit_b),
        engine_diff=engine_diff,
        intent_diff=intent_diff,
        a_combos={'n_win_combos': dump_a.n_win_combos, 'core_combos': dump_a.core_combos},
        b_combos={'n_win_combos': dump_b.n_win_combos, 'core_combos': dump_b.core_combos},
    )
    return payload, render_text(payload)


def _axis(payload: dict[str, Any], axis: str) -> dict[str, Any]:
    return next(d for d in payload['execution']['axis_deltas'] if d['axis'] == axis)


def _divergent(payload: dict[str, Any], event: str) -> dict[str, Any] | None:
    return next((e for e in payload['intent']['divergent_events'] if e['event'] == event), None)


# --------------------------------------------------------------------------- #
# PAIR 1 — Wakanda vs WakandaForever precon, WITH the frozen T'Challa snapshot.
# --------------------------------------------------------------------------- #


def test_pair1_wakanda_cast_lean_surfaces_only_with_snapshot(ctx, ranker, tmp_path, capsys) -> None:
    from pipeline.transforms.comparison import cached_deck_dump
    from pipeline.transforms.comparison.deck_semantics import resolve_deck_dump, resolve_reference

    deck_a = _deck(_spec(_PAIRS / 'wakanda.json', 'owned_wakanda'), ctx)
    deck_b = resolve_reference('WakandaForever_2026', ctx)  # the live precon (CLI resolution path)

    def producers(engine: dict[str, Any], event: str) -> list[str]:
        return engine['events'].get(event, {}).get('producers', [])

    # The cast lean is the comparison-owned, opt-in snapshot path (bypasses the cache).
    default_a = resolve_deck_dump(deck_a, ctx)
    snap_a = resolve_deck_dump(deck_a, ctx, edges_snapshot=_SNAPSHOT)
    dump_b, hit_b = cached_deck_dump(deck_b, ctx, slug='WakandaForever_2026', store_dir=tmp_path)

    payload, text = _run_compare('Wakanda (snap)', snap_a, False, 'WakandaForever_2026', dump_b, hit_b, ranker)
    with capsys.disabled():
        print('\n=== PAIR 1 — Wakanda (snap) vs WakandaForever_2026 ===\n' + text)
        print('counter-placed producers  WITHOUT snapshot:', producers(default_a.engine, 'counter-placed'))
        print('counter-placed producers  WITH    snapshot:', producers(snap_a.engine, 'counter-placed'))

    # The ≥4-MV-artifact CAST lean: artifact-cast-mv4 is a counter-placed producer ONLY with
    # the snapshot (distinct from the bare artifact-enters event every Wakanda carries).
    assert 'artifact-cast-mv4' not in producers(default_a.engine, 'counter-placed')
    assert 'artifact-cast-mv4' in producers(snap_a.engine, 'counter-placed')

    # The default path is byte-identical to a plain resolve — the snapshot is the ONLY mover.
    baseline = resolve_deck_dump(deck_a, ctx)
    assert default_a.engine == baseline.engine
    assert default_a.semantic_dump == baseline.semantic_dump

    # Same artifact/combat/counters identity; strength reported WITH BASIS on signature cards.
    assert set(payload['identity']['a_identity']) == set(payload['identity']['b_identity'])
    assert payload['identity']['cosine_share'] >= 0.95
    some_strength = [
        ic['strength'] for e in payload['intent']['divergent_events'] for ic in (e['a_signature'] + e['b_signature'])
    ]
    assert any(s is not None for s in some_strength)  # value-density basis attached


# --------------------------------------------------------------------------- #
# PAIR 2 — World Reclaimer vs World Shaper precon: land-loop ACCESS.
# --------------------------------------------------------------------------- #


def test_pair2_world_reclaimer_land_loop_access_surfaces(ctx, ranker, tmp_path, capsys) -> None:
    from pipeline.transforms.comparison import cached_deck_dump
    from pipeline.transforms.comparison.deck_semantics import deck_from_cards
    from pipeline.transforms.comparison.engine_diff import REGIME_LOOP, classify_regime, heaviest_cycle

    wr_spec = _spec(_FIX / 'wr_vs_worldshaper.json', 'world_reclaimer')
    ws_spec = _spec(_FIX / 'wr_vs_worldshaper.json', 'world_shaper')
    wr = _deck(wr_spec, ctx)
    ws = deck_from_cards(
        ws_spec['name'],
        [(n, bool(c)) for n, c in ws_spec['entries']],
        ctx,
        bracket=ws_spec.get('bracket') or 3,
        bundle='precons',
    )
    dump_wr, hit_wr = cached_deck_dump(wr, ctx, slug='world_reclaimer', store_dir=tmp_path)
    dump_ws, hit_ws = cached_deck_dump(ws, ctx, slug='WorldShaper_EOE', store_dir=tmp_path)

    payload, text = _run_compare('World Reclaimer', dump_wr, hit_wr, 'World Shaper', dump_ws, hit_ws, ranker)
    cyc = heaviest_cycle(dump_wr.engine)
    assert cyc is not None  # WR is the loop-regime pair; it has a multi-event convergent cycle
    with capsys.disabled():
        print('\n=== PAIR 2 — World Reclaimer vs World Shaper ===\n' + text)
        print('WR heaviest cycle: size', cyc['size'], 'n_events', cyc['n_events'], 'weight', cyc['weight'])

    # The land-sac loop is a convergent multi-event SCC (NOT a bare sac count): the grind regime.
    assert classify_regime(dump_wr.engine) == REGIME_LOOP
    assert cyc['n_events'] >= 5
    assert {'land-enters-battlefield', 'permanent-sacrificed'} <= set(cyc['events'])

    eng = payload['engine']
    assert eng['regime_a'] == REGIME_LOOP
    # The closing commander loop reaches back to the continuous-replay hubs (free outlets + replay).
    assert eng['a_loop_closes'] is True
    assert {'recursion-land', 'reanimate-land', 'crucible-of-worlds'} <= set(eng['a_reaches_back'])
    assert {'sac', 'recursion-land', 'reanimate-land', 'crucible-of-worlds'} <= set(eng['a_relay_hubs'])
    # #90-honest: a value grind that closes, NOT a certified infinite.
    assert eng['a_certified_infinite'] is False
    assert 'value grind that closes, not a certified infinite' in eng['reading']

    # Layer ④: WR pours into the land-enters-battlefield access engine (free land tutors / landfall
    # / continuous replay) — the land-loop ACCESS, carried by real land-fetch cards, not a sac tally.
    leb = _divergent(payload, 'land-enters-battlefield')
    assert leb is not None and leb['leader'] == 'A'  # WR invests more in land access than the precon
    wr_land_attrs = {a for ic in leb['a_signature'] for a in ic['carried_attrs']}
    assert wr_land_attrs & {'landfall', 'tutor-land-to-battlefield', 'lands-matter', 'land-ramp'}


# --------------------------------------------------------------------------- #
# PAIR 3 — Nick Fury vs cEDH Nick Fury: the speed / interaction / quality gap.
# --------------------------------------------------------------------------- #


def test_pair3_nick_fury_vs_cedh_speed_interaction_gap_surfaces(ctx, ranker, tmp_path, capsys) -> None:
    from pipeline.transforms.comparison import cached_deck_dump

    nf = _deck(_spec(_PAIRS / 'nick_fury.json', 'owned_nick_fury'), ctx)
    nfc = _deck(_spec(_PAIRS / 'nick_fury.json', 'cedh_nick_fury'), ctx, bundle='cedh')
    dump_nf, h1 = cached_deck_dump(nf, ctx, slug='nick_fury', store_dir=tmp_path)
    dump_nfc, h2 = cached_deck_dump(nfc, ctx, slug='NickFury_5c_goodstuff', store_dir=tmp_path)

    payload, text = _run_compare('Nick Fury (owned)', dump_nf, h1, 'NickFury 5c cEDH', dump_nfc, h2, ranker)
    with capsys.disabled():
        print('\n=== PAIR 3 — Nick Fury (owned) vs cEDH Nick Fury ===\n' + text)

    # Orthogonal identity: the gap is NOT on a shared strategy axis — it is the quality axis.
    assert payload['identity']['cosine_share'] <= 0.1
    assert payload['identity']['added_in_b']  # the cEDH list brings wholly new strategies

    # The decisive real difference: the cEDH list is a fast, interactive, efficient pile.
    ramp, early = _axis(payload, 'ramp'), payload['execution']
    cs, tutor = _axis(payload, 'counterspells'), _axis(payload, 'tutor')
    assert ramp['b_n'] - ramp['a_n'] >= 15  # spike ~8 vs ~30
    assert early['b_early_ramp'] - early['a_early_ramp'] >= 15  # spike ~3 vs ~23
    assert cs['b_n'] - cs['a_n'] >= 6  # spike ~1 vs ~9
    assert tutor['b_n'] - tutor['a_n'] >= 6  # spike ~2 vs ~12
    assert early['b_mean_cmc'] < early['a_mean_cmc'] - 1.0  # the low cEDH curve
    pwr = payload['execution']['power']
    assert pwr['mean_efficiency'][1] > pwr['mean_efficiency'][0]  # cEDH cards are stronger per the proxy
    assert early['b_ramp_cedh'] is True and early['a_ramp_cedh'] is False

    # The win-combo DETECTOR now surfaces in the render: the cEDH pile closes on named
    # win combos (Oracle/Consultation + Underworld Breach lines) while the owned list has
    # none. This is the kill the speed/interaction axes alone could not express.
    combos = payload['combos']
    assert combos['a_n_win_combos'] == 0  # the owned build names no win combo
    assert combos['b_n_win_combos'] >= 1  # the cEDH build does (spike ~7)
    assert combos['b_core_combos']  # named per deck in the payload
    assert 'WIN COMBOS' in text
    assert 'A=0' in text  # the delta renders A=0 vs B>0
    # A named cEDH kill reaches the human-readable render (the Oracle line names Thassa's Oracle).
    assert "Thassa's Oracle" in text


# --------------------------------------------------------------------------- #
# PAIR 4 — Queza vs Liesa: draw-start vs lifegain-loop over a shared drain kill.
# --------------------------------------------------------------------------- #


def test_pair4_queza_vs_liesa_draw_start_vs_lifegain_loop_surfaces(ctx, ranker, tmp_path, capsys) -> None:
    from pipeline.transforms.comparison import cached_deck_dump
    from pipeline.transforms.comparison.deck_semantics import resolve_reference

    qz = _deck(_spec(_PAIRS / 'queza.json', 'owned_queza'), ctx)
    liesa = resolve_reference('orzhov__liesa-shroud-of-dusk', ctx)  # the live gauntlet kin
    dump_qz, hq = cached_deck_dump(qz, ctx, slug='queza', store_dir=tmp_path)
    dump_li, hl = cached_deck_dump(liesa, ctx, slug='liesa', store_dir=tmp_path)

    payload, text = _run_compare('Queza', dump_qz, hq, 'Liesa', dump_li, hl, ranker)
    with capsys.disabled():
        print('\n=== PAIR 4 — Queza vs Liesa ===\n' + text)

    # Near-identical lifegain/burn identity — the difference is NOT at the identity layer.
    assert set(payload['identity']['a_identity']) == set(payload['identity']['b_identity'])
    assert payload['identity']['cosine_share'] >= 0.95

    # Draw-start vs lifegain-loop surfaces at the surgical intent layer (layer ④):
    draw = _divergent(payload, 'draw-a-card')
    life = _divergent(payload, 'lifegain')
    assert draw is not None and draw['leader'] == 'A'  # Queza pours into the draw engine
    assert life is not None and life['leader'] == 'B'  # Liesa pours into the lifegain engine
    draw_carriers = {ic['name'] for ic in draw['a_signature']}
    assert draw_carriers & {'Rhystic Study', 'Mystic Remora', 'Esper Sentinel', 'Castle Locthwain'}

    # The engine layer: Queza's draw-a-card unit is A-only (Liesa has none); both close the
    # shared life-loss-drain / lifegain drain loop (the shared "lifetrade" kill-pairs).
    eng = payload['engine']
    draw_unit = next((u for u in eng['unit_deltas'] if u['event'] == 'draw-a-card'), None)
    assert draw_unit is not None and draw_unit['tag'] == 'only_A'
    assert eng['a_certified_infinite'] is True and eng['b_certified_infinite'] is True
    drain = _divergent(payload, 'life-loss-drain')
    assert drain is not None and drain['recursive'] is True  # the shared drain loop both close
