"""TDD tests for strength() — the external-pool scorer (comparison/strength.py).

Offline + deterministic: candidates are injected (``candidate_cards``) and strength
signals are injected (``strength_data``), so no lake and no network are needed. The
acceptance is the popularity-bias correction: role-scoped value-density ranks cheap-
premium draw (Mystic Remora / Phyrexian Arena) ABOVE the most-PLAYED-but-mediocre
Commander's Sphere, and a rank-blind crossover card reads UNKNOWN (not weak).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import ClassVar

import pytest

from pipeline.transforms.comparison.contracts import StrengthRecord
from pipeline.transforms.comparison.strength import strength
from pipeline.transforms.comparison.strength_fetch import StrengthData

FIX = Path(__file__).resolve().parents[0]
RELAY = (
    FIX.parent
    / 'pipeline'
    / 'transforms'
    / 'strategy'
    / 'tests'
    / 'fixtures'
    / 'relay_decks'
    / 'relay__queza-lichs-mastery.json'
)
DRAW5 = ['draw', 'draw-engine', 'pure-draw', 'repeatable-draw', 'repeatable-pure-draw']


@pytest.fixture()
def deck() -> dict:
    return json.loads(RELAY.read_text())


@pytest.fixture()
def draw_pool() -> dict[str, dict]:
    return {
        'remora': {'name': 'Mystic Remora', 'otags': DRAW5, 'type_line': 'Enchantment', 'cmc': 1.0},
        'arena': {'name': 'Phyrexian Arena', 'otags': DRAW5, 'type_line': 'Enchantment', 'cmc': 3.0},
        'sphere': {
            'name': "Commander's Sphere",
            'otags': ['draw', 'pure-draw', 'mana-rock', 'ramp', 'utility-mana-rock'],
            'type_line': 'Artifact',
            'cmc': 3.0,
        },
        'crossover': {'name': 'New Set MDFC', 'otags': DRAW5, 'type_line': 'Creature', 'cmc': 2.0},
    }


@pytest.fixture()
def draw_data() -> dict[str, StrengthData]:
    # Commander's Sphere is the MOST played (lowest rank) — the popularity trap.
    # The crossover card is absent entirely ⇒ UNKNOWN, not weak.
    return {
        'remora': StrengthData(edhrec_rank=103, game_changer=False, usd=1.2),
        'arena': StrengthData(edhrec_rank=106, game_changer=False, usd=3.0),
        'sphere': StrengthData(edhrec_rank=57, game_changer=False, usd=0.5),
    }


def test_returns_a_record_per_candidate(deck, draw_pool, draw_data) -> None:
    recs = strength(
        deck, list(draw_pool), anchor_event='draw-a-card', strength_data=draw_data, candidate_cards=draw_pool
    )
    assert set(recs) == set(draw_pool)
    assert all(isinstance(r, StrengthRecord) for r in recs.values())


def test_value_density_corrects_popularity_bias(deck, draw_pool, draw_data) -> None:
    """Role-scoped value-density ranks cheap-premium draw above ubiquitous filler."""
    recs = strength(
        deck, list(draw_pool), anchor_event='draw-a-card', strength_data=draw_data, candidate_cards=draw_pool
    )
    vd = {k: recs[k].strength_agnostic.value_density for k in recs}
    # Commander's Sphere is the MOST played but ranks LAST by value-density.
    assert vd['remora'] > vd['sphere']
    assert vd['arena'] > vd['sphere']
    # The cheaper premium engine out-densities the pricier one.
    assert vd['remora'] > vd['arena']


def test_crossover_is_unknown_not_weak(deck, draw_pool, draw_data) -> None:
    """A rank-blind crossover card reads UNKNOWN (rank None) yet keeps real value-density."""
    recs = strength(
        deck, list(draw_pool), anchor_event='draw-a-card', strength_data=draw_data, candidate_cards=draw_pool
    )
    cross = recs['crossover']
    assert cross.strength_agnostic.edhrec_rank is None
    assert cross.rank_known is False
    # Not weak: it has a healthy value-density and out-ranks the popular-but-mediocre filler.
    assert cross.strength_agnostic.value_density > recs['sphere'].strength_agnostic.value_density


def test_scripted_draw_slot_ranking_order(deck, draw_pool, draw_data) -> None:
    """The full corrected order, UNKNOWN card included (the acceptance transcript)."""
    recs = strength(
        deck, list(draw_pool), anchor_event='draw-a-card', strength_data=draw_data, candidate_cards=draw_pool
    )
    order = sorted(recs, key=lambda k: -recs[k].strength_agnostic.value_density)
    assert order == ['remora', 'crossover', 'arena', 'sphere']


def test_promote_flags_and_basis_travel(deck, draw_pool) -> None:
    """game_changer / combo promote-only flags surface; basis is always popularity-not-winrate."""
    data = {'remora': StrengthData(edhrec_rank=103, game_changer=True)}
    recs = strength(
        deck,
        ['remora', 'arena'],
        anchor_event='draw-a-card',
        strength_data=data,
        combo_oracle_ids={'arena'},
        candidate_cards=draw_pool,
    )
    assert recs['remora'].strength_agnostic.game_changer is True
    assert recs['arena'].strength_agnostic.combo is True
    assert recs['remora'].basis == 'popularity-not-winrate'
    assert recs['remora'].proxies_may_disagree is True


def test_commander_coupling_lifts_engine_participation(deck, draw_pool, draw_data) -> None:
    """Axis A engine_participation is non-negative and higher for a role-fitting candidate."""
    recs = strength(
        deck, list(draw_pool), anchor_event='draw-a-card', strength_data=draw_data, candidate_cards=draw_pool
    )
    # A full draw engine fits the draw role better than the mostly-off-role mana rock.
    assert recs['remora'].strength_relative.engine_participation > recs['sphere'].strength_relative.engine_participation
    assert recs['remora'].strength_relative.engine_participation >= 0.0


def test_commander_coupling_is_derived_not_raw() -> None:
    """A candidate that couples to the commander ONLY via a derived attr (raw otags
    disjoint) is still commander_coupled. Regression for the raw-vs-derived
    `_commander_attrs` bug (adversarial-review follow-up): the commander's raw otag
    `lifegain-matters` derives to `lifegain` but is not literally `lifegain`, and the
    candidate's `repeatable-lifegain` also derives to `lifegain` — a raw-otag comparison
    saw no overlap and dropped the coupling; the derived comparison catches it.

    With no `anchor_event`, `role_attrs` is `None` so `fit_overlap` is 0.0, making
    `engine_participation` exactly the commander-coupled bonus: 1.0 coupled, 0.0 not.
    The raw bug yielded 0.0 here.
    """
    deck = {
        'name': 'derived-coupling',
        'cards': [
            {'name': 'Cmdr', 'oracle_id': 'cmd-oid', 'role': 'commander', 'otags': ['lifegain-matters']},
        ],
    }
    cand = {'cand': {'oracle_id': 'cand', 'otags': ['repeatable-lifegain'], 'cmc': 2}}
    recs = strength(deck, ['cand'], candidate_cards=cand)
    assert recs['cand'].strength_relative.engine_participation == 1.0


def test_edhrec_synergy_is_none_offline(deck, draw_pool, draw_data) -> None:
    """Commander-conditioned EDHREC synergy is unavailable offline — None, not 0."""
    recs = strength(deck, ['remora'], anchor_event='draw-a-card', strength_data=draw_data, candidate_cards=draw_pool)
    assert recs['remora'].strength_relative.edhrec_synergy is None


def test_round_trips_through_json(deck, draw_pool, draw_data) -> None:
    """Every returned record is a clean JSON round-trip (the MCP seam)."""
    recs = strength(
        deck, list(draw_pool), anchor_event='draw-a-card', strength_data=draw_data, candidate_cards=draw_pool
    )
    for r in recs.values():
        assert StrengthRecord.model_validate_json(r.model_dump_json()) == r


# --------------------------------------------------------------------------- #
# M1 — an unknown / typo anchor_event must RAISE, never silently degrade to a
# whole-card density (which inverts the ranking: a kitchen-sink card beats a
# focused one). The catalog is the engine's own event set.
# --------------------------------------------------------------------------- #


def test_unknown_anchor_event_raises(deck, draw_pool, draw_data) -> None:
    """A bogus anchor_event raises ValueError rather than reading the whole card."""
    with pytest.raises(ValueError, match='anchor_event'):
        strength(
            deck,
            list(draw_pool),
            anchor_event='drwa-a-card',  # typo — not in the event catalog
            strength_data=draw_data,
            candidate_cards=draw_pool,
        )


def test_valid_anchor_event_still_role_scopes(deck, draw_pool, draw_data) -> None:
    """A valid anchor still role-scopes: value-density stays finite and ranked."""
    recs = strength(
        deck, list(draw_pool), anchor_event='draw-a-card', strength_data=draw_data, candidate_cards=draw_pool
    )
    assert recs['remora'].strength_agnostic.value_density > recs['sphere'].strength_agnostic.value_density


# --------------------------------------------------------------------------- #
# M2 — a NaN mana value must not launder into the `null` "not computed" sentinel.
# NaN is truthy, so `float(x or 0.0)` lets it through -> value_density = NaN ->
# serialises as null. The guard must treat a non-finite MV as missing (-> 0).
# --------------------------------------------------------------------------- #


def test_nan_mv_does_not_launder_to_null_value_density(deck, draw_data) -> None:
    """A candidate with cmc=NaN yields a finite value_density, never the null sentinel."""
    pool = {'nanny': {'name': 'NaN Card', 'otags': DRAW5, 'type_line': 'Enchantment', 'cmc': float('nan')}}
    recs = strength(deck, ['nanny'], anchor_event='draw-a-card', strength_data={}, candidate_cards=pool)
    vd = recs['nanny'].strength_agnostic.value_density
    assert vd is not None  # not the "not computed" sentinel
    assert math.isfinite(vd)  # and a real finite number (MV treated as 0)
    # Round-trips clean (the null-laundering bug surfaced as a serialised null).
    assert StrengthRecord.model_validate_json(recs['nanny'].model_dump_json()) == recs['nanny']


# --------------------------------------------------------------------------- #
# #139 — the lake branch of `_candidate_card` dropped `oracle_text`/`keywords`,
# so text/keyword-derived synth attrs (e.g. `monarch-maker` from "You become the
# monarch.") could never derive on the non-injected (lake) path and axis-A fit
# zeroed. The `meta` record from `corpus.load_card_meta()` DOES carry both.
# --------------------------------------------------------------------------- #


class _FakeLake:
    """Minimal lake stub for the `_candidate_card` lake branch (oracle_id indices)."""

    oid2slugs: ClassVar[dict[str, set[str]]] = {'mon-oid': {'monarch-matters'}}
    oid2type: ClassVar[dict[str, str]] = {'mon-oid': 'Enchantment'}
    #: #164: strength / marginal_participation thread this into ``load_card_meta(root=...)``.
    root: ClassVar[Path] = Path('/fake/lake/root')


def test_candidate_card_lake_branch_carries_oracle_text_and_keywords() -> None:
    """#139 regression: the lake-path dict carries oracle_text + keywords from meta."""
    from pipeline.transforms.comparison.strength import _candidate_card

    meta_by_oid = {
        'mon-oid': {
            'name': 'Monarch Maker',
            'cmc': 2.0,
            'oracle_text': 'You become the monarch.',
            'keywords': ['Flying'],
            'type_line_full': 'Enchantment',
        }
    }
    card = _candidate_card('mon-oid', card=None, lake=_FakeLake(), meta_by_oid=meta_by_oid)
    assert card['oracle_text'] == 'You become the monarch.'
    assert card['keywords'] == ['Flying']


def test_candidate_card_lake_branch_derives_text_synth_attr() -> None:
    """#139: the oracle-text synth attr (`monarch-maker`) now derives on the lake path."""
    from pipeline.transforms.comparison.strength import _candidate_card, _derive_attrs
    from pipeline.transforms.strategy.assets import load_assets

    meta_by_oid = {
        'mon-oid': {
            'name': 'Monarch Maker',
            'cmc': 2.0,
            'oracle_text': 'You become the monarch.',
            'keywords': [],
            'type_line_full': 'Enchantment',
        }
    }
    card = _candidate_card('mon-oid', card=None, lake=_FakeLake(), meta_by_oid=meta_by_oid)
    attrs = _derive_attrs(card.get('otags', []), load_assets(), card=card)
    assert 'monarch-maker' in attrs  # zero without #139 (oracle_text was dropped)


def test_strength_lake_branch_fit_no_longer_zeros(deck, monkeypatch) -> None:
    """#139 end-to-end: a lake-resolved monarch-maker now scores non-zero engine_participation.

    The candidate is NOT in ``candidate_cards``, so ``strength`` takes the lake branch and
    resolves meta via ``corpus.load_card_meta`` (monkeypatched). ``anchor_event='monarch'``
    scopes axis-A fit to the ``monarch-maker`` producer family — the derived synth attr the
    pre-#139 code could not synthesise (oracle_text dropped), so fit was 0.
    """
    from pipeline.transforms.strategy import corpus

    monkeypatch.setattr(
        corpus,
        'load_card_meta',
        lambda root=None: {
            'monarch-maker': {
                'oracle_id': 'mon-oid',
                'name': 'Monarch Maker',
                'cmc': 2.0,
                'oracle_text': 'You become the monarch.',
                'keywords': [],
                'type_line_full': 'Enchantment',
            }
        },
    )
    recs = strength(deck, ['mon-oid'], anchor_event='monarch', strength_data={}, lake=_FakeLake())
    assert recs['mon-oid'].strength_relative.engine_participation > 0.0


# --------------------------------------------------------------------------- #
# #138 — caller-supplied `role_attrs` scope (their option 1). A non-event target
# (Strategy / CardAttribute) has no 33-event anchor; the caller supplies the
# attribute family directly. `role_attrs` IS the scope (bypass anchor derivation);
# mutually exclusive with `anchor_event` (both ⇒ ValueError); anchor_event stays
# None on the record (there is no event).
# --------------------------------------------------------------------------- #


def test_role_attrs_is_the_scope_matches_anchor_family(deck, draw_pool, draw_data) -> None:
    """Passing the anchor's producer family directly as `role_attrs` reproduces the
    anchor_event scoring exactly — proving role_attrs IS the scope — while the record's
    anchor_event is None (role_attrs carries no event name)."""
    from pipeline.transforms.comparison.strength import _role_attrs
    from pipeline.transforms.strategy.assets import load_assets

    assets = load_assets()
    fam = _role_attrs('draw-a-card', assets)
    by_anchor = strength(
        deck,
        list(draw_pool),
        anchor_event='draw-a-card',
        strength_data=draw_data,
        candidate_cards=draw_pool,
        assets=assets,
    )
    by_role = strength(
        deck, list(draw_pool), role_attrs=fam, strength_data=draw_data, candidate_cards=draw_pool, assets=assets
    )
    for k in draw_pool:
        assert by_role[k].strength_agnostic.value_density == by_anchor[k].strength_agnostic.value_density
        assert by_role[k].strength_relative.engine_participation == by_anchor[k].strength_relative.engine_participation
    # The role-scoped path reports NO event (anchor_event stays as passed: None).
    assert by_role['remora'].strength_relative.anchor_event is None
    assert by_anchor['remora'].strength_relative.anchor_event == 'draw-a-card'


def test_role_attrs_ranks_family_member_above_nonmember(draw_pool) -> None:
    """A family member out-densities + out-fits a non-member when role_attrs scopes."""
    from pipeline.transforms.comparison.strength import _role_attrs
    from pipeline.transforms.strategy.assets import load_assets

    fam = _role_attrs('draw-a-card', load_assets())
    pool = {
        'member': {'name': 'Draw Engine', 'otags': DRAW5, 'type_line': 'Enchantment', 'cmc': 2.0},
        'nonmember': {'name': 'Aggro Dork', 'otags': ['aggro', 'haste'], 'type_line': 'Creature', 'cmc': 2.0},
    }
    deck = {'name': 'd', 'cards': []}
    recs = strength(deck, list(pool), role_attrs=fam, strength_data={}, candidate_cards=pool)
    assert recs['member'].strength_agnostic.value_density > recs['nonmember'].strength_agnostic.value_density
    assert (
        recs['member'].strength_relative.engine_participation > recs['nonmember'].strength_relative.engine_participation
    )


def test_strength_both_anchor_and_role_attrs_raises(deck, draw_pool, draw_data) -> None:
    """anchor_event and role_attrs are mutually exclusive — both set ⇒ ValueError."""
    with pytest.raises(ValueError, match='mutually exclusive'):
        strength(
            deck,
            list(draw_pool),
            anchor_event='draw-a-card',
            role_attrs={'pure-draw'},
            strength_data=draw_data,
            candidate_cards=draw_pool,
        )


def test_marginal_participation_passes_meta_by_oid_on_lake_path(deck, monkeypatch) -> None:
    """#161: the lake path must pass ``meta_by_oid`` to ``_candidate_card`` so a lake-only
    candidate recovers ``oracle_text``/``keywords`` (the #139 fix, on the engine-participation
    delta path). Spies on ``_candidate_card`` and short-circuits before the engine election, so
    no real lake/engine is needed.
    """
    import importlib

    from pipeline.transforms.strategy import corpus

    # import_module gives the real submodule (the `comparison` package __init__ shadows the
    # `strength` name with the function, so `import … as` / attr-chains resolve wrong).
    strength_mod = importlib.import_module('pipeline.transforms.comparison.strength')

    monkeypatch.setattr(
        corpus,
        'load_card_meta',
        lambda root=None: {
            'monarch-maker': {
                'oracle_id': 'mon-oid-161',
                'name': 'Monarch Maker',
                'cmc': 2.0,
                'oracle_text': 'You become the monarch.',
                'keywords': [],
                'type_line_full': 'Enchantment',
            }
        },
    )

    class _Stop(Exception):
        pass

    captured: dict = {}

    def _spy(oid, *, card, lake, meta_by_oid=None):
        captured['meta_by_oid'] = meta_by_oid
        raise _Stop

    monkeypatch.setattr(strength_mod, '_candidate_card', _spy)

    with pytest.raises(_Stop):
        strength_mod.marginal_participation(
            deck, 'mon-oid-161', candidate_card=None, lake=_FakeLake(), assets=object(), store=object()
        )

    assert captured.get('meta_by_oid'), 'lake path must pass a populated meta_by_oid (#161)'
    assert 'mon-oid-161' in captured['meta_by_oid']


# --------------------------------------------------------------------------- #
# #141 — the event-scope role family must include the CONSUMER side.
# `_role_attrs` read a DEAD `consumed_by` key (zero events carry it; ADR 0012
# freezes the node to {rule, produced_by, triggers, abbrev}), so every
# event-scoped reading was half-blind to the payoff/consumer otags. The scope
# must be `produced_by` + `triggers` (the engine's own consumer field).
# --------------------------------------------------------------------------- #


def test_role_attrs_includes_consumer_triggers_family() -> None:
    """`_role_attrs` unions the event's `triggers` (consumer) family, not a dead `consumed_by`.

    `draw-a-card` carries `draw-matters` in `triggers` but NOT in `produced_by`; the pre-#141
    code (`produced_by | consumed_by`, consumed_by absent) dropped it, so the role scope never
    saw the consumer side. RED on the old key (overlap empty).
    """
    from pipeline.transforms.comparison.strength import _role_attrs
    from pipeline.transforms.strategy.assets import load_assets

    assets = load_assets()
    fam = _role_attrs('draw-a-card', assets)
    assert fam is not None
    # The consumer/payoff otag lives in `triggers`, not `produced_by` — it must be in scope.
    assert 'draw-matters' in fam
    # Sanity: the producer side is still present (the union, not a replacement).
    assert 'draw' in fam
    assert 'draw-matters' not in set(assets.events['draw-a-card'].get('produced_by', []))


def test_strength_scores_consumer_side_card() -> None:
    """A candidate whose ONLY role attr is a consumer/payoff otag now fits the role (#141).

    `draw-matters` is a `draw-a-card` consumer (in `triggers`, not `produced_by`). With an
    empty deck (no commander coupling), axis-A `engine_participation` is exactly the role-fit
    overlap: >0 once the consumer side is in scope, 0 under the dead `consumed_by` key.
    """
    deck = {'name': 'no-commander', 'cards': []}
    pool = {'payoff': {'name': 'Draw Payoff', 'otags': ['draw-matters'], 'type_line': 'Enchantment', 'cmc': 2.0}}
    recs = strength(deck, ['payoff'], anchor_event='draw-a-card', strength_data={}, candidate_cards=pool)
    # Consumer-side fit is now counted: strictly positive (was 0.0 under `consumed_by`).
    assert recs['payoff'].strength_relative.engine_participation > 0.0


@pytest.mark.parametrize(('event', 'extra_fit'), [('lifegain', 1), ('life-loss-drain', 1), ('draw-a-card', 0)])
def test_strength_counts_relay_gate_once_per_incident_event(event: str, extra_fit: int) -> None:
    """Sanguine Bond's gain-to-drain gate consumes lifegain and produces life loss."""
    bond = {
        'name': 'Sanguine Bond',
        'type_line': 'Enchantment',
        'cmc': 5,
        'otags': ['lifegain-matters', 'opponent-loses-life'],
        'oracle_text': 'Whenever you gain life, target opponent loses that much life.',
    }
    # Keep the ordinary producer and consumer tags identical to isolate the synthesized gate.
    pool = {'bond': bond, 'control': {**bond, 'oracle_text': ''}}
    records = strength({'cards': []}, list(pool), anchor_event=event, strength_data={}, candidate_cards=pool)
    carrier, control = records['bond'], records['control']
    assert carrier.strength_relative.engine_participation == control.strength_relative.engine_participation + extra_fit
    # The table gives gain-to-drain 0.592 before mana normalization. Each record rounds to four decimals.
    assert carrier.strength_agnostic.value_density == pytest.approx(
        control.strength_agnostic.value_density + extra_fit * 0.592 / 6, abs=0.0001
    )


def test_strength_does_not_count_relay_source_as_output_producer() -> None:
    """The source event slug is also a card attribute. Lifegain alone cannot produce drain."""
    pool = {'gain': {'name': 'Life Burst', 'otags': ['lifegain'], 'type_line': 'Instant', 'cmc': 2}}
    records = strength(
        {'cards': []}, list(pool), anchor_event='life-loss-drain', strength_data={}, candidate_cards=pool
    )
    record = records['gain']
    assert record.strength_relative.engine_participation == 0
    assert record.strength_agnostic.value_density == 0


# --------------------------------------------------------------------------- #
# #164 — the injected lake root must be threaded into `load_card_meta`.
# `strength` / `marginal_participation` built `meta_by_oid` via
# `corpus.load_card_meta()` with NO root, so a caller injecting a custom-root
# lake got meta from the DEFAULT location (a wrong lake, or a DuckDB IO error
# when the default lake is absent). The scope must use `lake.root`.
# --------------------------------------------------------------------------- #


def test_marginal_participation_threads_lake_root_to_load_card_meta(deck, monkeypatch) -> None:
    """`marginal_participation` reads meta from the INJECTED lake's root, not the default (#164).

    Spies `corpus.load_card_meta` (capturing its `root`) and short-circuits `_candidate_card`
    before the engine election. The captured root must equal the injected lake's root. RED on
    the old no-root call (captured root is None → the default lake).
    """
    import importlib

    from pipeline.transforms.strategy import corpus

    strength_mod = importlib.import_module('pipeline.transforms.comparison.strength')

    custom_root = Path('/custom/injected/lake')

    class _RootedLake:
        oid2slugs: ClassVar[dict[str, set[str]]] = {}
        oid2type: ClassVar[dict[str, str]] = {}
        root: ClassVar[Path] = custom_root

    captured: dict = {}

    def _spy_meta(root=None):
        captured['root'] = root
        return {}

    monkeypatch.setattr(corpus, 'load_card_meta', _spy_meta)

    class _Stop(Exception):
        pass

    def _spy_candidate(oid, *, card, lake, meta_by_oid=None):
        raise _Stop

    monkeypatch.setattr(strength_mod, '_candidate_card', _spy_candidate)

    with pytest.raises(_Stop):
        strength_mod.marginal_participation(
            deck, 'absent-oid', candidate_card=None, lake=_RootedLake(), assets=object(), store=object()
        )

    assert captured.get('root') == custom_root, 'load_card_meta must be called with the injected lake root (#164)'


def test_strength_threads_lake_root_to_load_card_meta(deck, monkeypatch) -> None:
    """`strength` reads meta from the INJECTED lake's root, not the default (#164).

    A candidate absent from `candidate_cards` forces the lake branch; the spy captures the
    `root` passed to `load_card_meta`. RED on the old no-root call.
    """
    import importlib

    from pipeline.transforms.strategy import corpus

    strength_mod = importlib.import_module('pipeline.transforms.comparison.strength')

    custom_root = Path('/custom/injected/lake')

    class _RootedLake:
        oid2slugs: ClassVar[dict[str, set[str]]] = {'x-oid': set()}
        oid2type: ClassVar[dict[str, str]] = {'x-oid': ''}
        root: ClassVar[Path] = custom_root

    captured: dict = {}

    def _spy_meta(root=None):
        captured['root'] = root
        return {}

    monkeypatch.setattr(corpus, 'load_card_meta', _spy_meta)

    strength_mod.strength(deck, ['x-oid'], strength_data={}, lake=_RootedLake())
    assert captured.get('root') == custom_root, 'load_card_meta must be called with the injected lake root (#164)'
