"""Tests for Phase-4b serving (the ``recommend()`` composition + MCP schema).

The default suite is OFFLINE: every test injects a fixture ``SearchClient`` over a
small synthetic card set and a fixture ``EnrichFn`` over a static facts map, so no
lake and no network are touched (local-first rule). Anchor enumeration still runs
the real strategy engine over the committed golden decks (the ``load_deck``
fixture), so the composed generate→judge chain is the real one. A single real-lake
end-to-end test is marked ``integration`` and deselected by the default suite.
"""

from __future__ import annotations

import pytest

from pipeline.transforms.recommend.contracts import (
    Candidate,
    CardRef,
    FactSnapshot,
    RecommendationResult,
    StrategyGraphMembership,
)
from pipeline.transforms.recommend.serve import (
    RecommendData,
    RecommendDeps,
    RecommendQuery,
    _combo_oids,
    _event_scope,
    _recommend_core,
    recommend,
    recommendation_schema,
)
from pipeline.transforms.strategy.engine_hydration import make_fixture_search_client

from .conftest import LAKE_AVAILABLE

WORLD_RECLAIMER = 'owned__world-reclaimer'


def _sgm(kind: str, ref: str) -> StrategyGraphMembership:
    return StrategyGraphMembership(
        proposed_membership_ref=f't:{ref}',
        target_kind=kind,  # type: ignore[arg-type]
        target_ref=ref,
        direction='producer' if kind in ('event_side', 'engine_slot') else None,
        fact_snapshot=FactSnapshot(matched_attributes=[ref], path=['candidate']),
    )


def _cand_with_anchors(oracle_id: str, *anchors: StrategyGraphMembership) -> Candidate:
    return Candidate(card=CardRef(oracle_id=oracle_id, name=oracle_id), anchors=list(anchors))


def _result_with(*candidates: Candidate) -> RecommendationResult:
    return RecommendationResult(
        deck_id='d', target_ref='d', ordering='degraded_structural', candidates=list(candidates)
    )


def _card(oracle_id: str, name: str, otags: list[str], ci: list[str]) -> dict:
    """A synthetic retrieval row for the fixture search client."""
    return {
        'oracle_id': oracle_id,
        'name': name,
        'otags': otags,
        'type_line': 'Sorcery',
        'oracle_text': '',
        'mana_cost': '',
        'color_identity': ci,
    }


def _enricher(mapping: dict[str, dict]):
    """A fixture ``EnrichFn`` over a static ``oracle_id -> facts`` map (offline)."""

    def enrich(oracle_ids: list[str]) -> dict[str, dict]:
        return {oid: mapping[oid] for oid in oracle_ids if oid in mapping}

    return enrich


def _accepted_id(result: RecommendationResult, oracle_id: str):
    hits = [c for c in result.candidates if c.card.oracle_id == oracle_id]
    return hits[0] if hits else None


def _rejected_id(result: RecommendationResult, oracle_id: str):
    hits = [c for c in result.rejected if c.card.oracle_id == oracle_id]
    return hits[0] if hits else None


# --------------------------------------------------------------------------- #
# Composition — generate → judge in one call.
# --------------------------------------------------------------------------- #


def test_recommend_composes_generate_into_judge(load_deck) -> None:
    # A clean structural fit and a banned fit, both retrieved offline; judgment
    # accepts the one and routes the other to `rejected` — the composed result.
    deck = load_deck(WORLD_RECLAIMER)  # B/G/R
    cards = [
        _card('oid-ok', 'Fixture Recursion', ['recursion-land'], ['B']),
        _card('oid-banned', 'Banned Recursion', ['recursion-land'], ['B']),
    ]
    enrich = _enricher(
        {
            'oid-ok': {'color_identity': ['B'], 'legalities': {'commander': 'legal'}},
            'oid-banned': {'color_identity': ['B'], 'legalities': {'commander': 'banned'}},
        }
    )
    result = recommend(deck, search_client=make_fixture_search_client(cards), enrich=enrich, rank=False)

    assert isinstance(result, RecommendationResult)
    assert result.ordering == 'degraded_structural'

    accepted = _accepted_id(result, 'oid-ok')
    assert accepted is not None
    assert accepted.rationale is not None
    assert accepted.rationale.verdict in ('consider', 'marginal')  # degraded, never `strong`
    assert accepted.anchors  # survivors keep their anchors

    # The banned card is routed to `rejected`, never surfaced as a candidate.
    assert _accepted_id(result, 'oid-banned') is None
    rejected = _rejected_id(result, 'oid-banned')
    assert rejected is not None
    assert rejected.rationale is not None
    assert rejected.rationale.verdict == 'pass'
    assert 'legality' in rejected.rationale.context_flags


def test_recommend_default_target_ref_is_deck(load_deck) -> None:
    # With no `target`, the result is scoped to the whole deck (target_ref = deck id).
    deck = load_deck(WORLD_RECLAIMER)
    cards = [_card('oid-ok', 'Fixture Recursion', ['recursion-land'], ['B'])]
    enrich = _enricher({'oid-ok': {'color_identity': ['B'], 'legalities': {'commander': 'legal'}}})
    result = recommend(deck, search_client=make_fixture_search_client(cards), enrich=enrich, rank=False)
    assert result.target_ref == (deck.get('uuid') or deck.get('name'))


# --------------------------------------------------------------------------- #
# Wrapper ⇄ core — the flat recommend() packs into the three kinded objects with
# no drift (every packable field forwarded, nothing dropped or mis-defaulted).
# --------------------------------------------------------------------------- #


def test_flat_wrapper_packs_into_core_identically(load_deck) -> None:
    # The flat recommend() is pure repackaging: a non-trivial call exercising every
    # packable Query/Deps/Data field must serialize byte-identically to calling
    # _recommend_core with the same values grouped by kind. A dropped or mis-defaulted
    # field in the wrapper (e.g. forgetting include_augment or rank) diverges here.
    from pipeline.transforms.comparison.contracts import StrengthAgnostic, StrengthRecord, StrengthRelative

    deck = load_deck(WORLD_RECLAIMER)
    cards = [
        _card('oid-ok', 'Fixture Recursion', ['recursion-land'], ['B']),
        _card('oid-piece', 'Combo Piece', ['recursion-land'], ['B']),
    ]
    enrich = _enricher(
        {
            'oid-ok': {'color_identity': ['B'], 'legalities': {'commander': 'legal'}},
            'oid-piece': {'color_identity': ['B'], 'legalities': {'commander': 'legal'}},
        }
    )
    records = {
        'oid-ok': StrengthRecord(
            strength_relative=StrengthRelative(engine_participation=1.0),
            strength_agnostic=StrengthAgnostic(edhrec_rank=100),
        ),
        'oid-piece': StrengthRecord(
            strength_relative=StrengthRelative(engine_participation=2.0),
            strength_agnostic=StrengthAgnostic(edhrec_rank=10, game_changer=True),
        ),
    }

    def strength_fn(_deck, oids, **_kw):
        return {oid: records[oid] for oid in oids if oid in records}

    search_client = make_fixture_search_client(cards)
    combos = [{'variant_id': 'v1', 'oids': ['oid-piece'], 'norm_names': ['combo piece'], 'names': ['Combo Piece']}]

    # Values spanning all three kinds, all non-default where it matters.
    kwargs = {
        'target': None,
        'include_augment': True,
        'search_client': search_client,
        'enrich': enrich,
        'does_not_want': ['nothing-here'],
        'budget': 5.0,
        'inventory_lookup': lambda oid: oid == 'oid-ok',
        'chase_lookup': lambda _oid: False,
        'combos': combos,
        'rank': True,
        'strength_fn': strength_fn,
    }

    via_wrapper = recommend(deck, **kwargs)
    via_core = _recommend_core(
        deck,
        RecommendQuery(
            target=kwargs['target'],
            include_augment=kwargs['include_augment'],
            does_not_want=kwargs['does_not_want'],
            budget=kwargs['budget'],
            rank=kwargs['rank'],
        ),
        RecommendDeps(
            search_client=kwargs['search_client'],
            enrich=kwargs['enrich'],
            inventory_lookup=kwargs['inventory_lookup'],
            chase_lookup=kwargs['chase_lookup'],
            strength_fn=kwargs['strength_fn'],
        ),
        RecommendData(combos=kwargs['combos']),
    )
    assert via_wrapper.model_dump_json() == via_core.model_dump_json()
    # And the call did real work (not a degenerate empty result that would mask drift).
    assert via_wrapper.ordering == 'strength_model'
    assert via_wrapper.candidates


# --------------------------------------------------------------------------- #
# Target scope — fewer / narrower anchors than the bare-deck call.
# --------------------------------------------------------------------------- #


def test_target_scopes_to_fewer_anchors(load_deck) -> None:
    deck = load_deck(WORLD_RECLAIMER)
    # `recursion-land` fills BOTH a `card_attribute` node anchor (ref recursion-land)
    # and the land event's producer side (ref land-enters-battlefield), so the bare
    # call carries several anchors on the one candidate.
    cards = [_card('oid-multi', 'Multi Anchor', ['recursion-land'], ['B'])]
    enrich = _enricher({'oid-multi': {'color_identity': ['B'], 'legalities': {'commander': 'legal'}}})

    bare = recommend(deck, search_client=make_fixture_search_client(cards), enrich=enrich, rank=False)
    bare_cand = _accepted_id(bare, 'oid-multi')
    assert bare_cand is not None
    assert len(bare_cand.anchors) >= 2

    # Scoping to the land-event ref keeps only the anchors AT that instance; the
    # `recursion-land` card_attribute anchor (a different instance) is dropped.
    scoped = recommend(
        deck,
        target='land-enters-battlefield',
        search_client=make_fixture_search_client(cards),
        enrich=enrich,
        rank=False,
    )
    assert scoped.target_ref == 'land-enters-battlefield'
    scoped_cand = _accepted_id(scoped, 'oid-multi')
    assert scoped_cand is not None
    assert 0 < len(scoped_cand.anchors) < len(bare_cand.anchors)
    assert all(a.target_ref == 'land-enters-battlefield' for a in scoped_cand.anchors)
    assert any('scoped to target' in n for n in scoped.notes)


def test_target_with_no_matching_anchor_drops_candidate(load_deck) -> None:
    # A target no enumerated anchor matches yields an empty candidate set (the card
    # fits the deck but not the requested instance) — scoping, not a crash.
    deck = load_deck(WORLD_RECLAIMER)
    cards = [_card('oid-multi', 'Multi Anchor', ['recursion-land'], ['B'])]
    enrich = _enricher({'oid-multi': {'color_identity': ['B'], 'legalities': {'commander': 'legal'}}})
    result = recommend(
        deck,
        target='a-strategy-this-card-does-not-touch',
        search_client=make_fixture_search_client(cards),
        enrich=enrich,
        rank=False,
    )
    assert _accepted_id(result, 'oid-multi') is None
    assert result.candidates == []


# --------------------------------------------------------------------------- #
# Passthrough seams — membership tags, does-not-want, the inert-budget caveat.
# --------------------------------------------------------------------------- #


def test_does_not_want_rejects_through_recommend(load_deck) -> None:
    deck = load_deck(WORLD_RECLAIMER)
    cards = [_card('oid-ok', 'Fixture Recursion', ['recursion-land'], ['B'])]
    enrich = _enricher({'oid-ok': {'color_identity': ['B'], 'legalities': {'commander': 'legal'}}})
    result = recommend(
        deck,
        search_client=make_fixture_search_client(cards),
        enrich=enrich,
        does_not_want=['recursion-land'],  # matches the anchor's attribute
        rank=False,
    )
    assert _accepted_id(result, 'oid-ok') is None
    rejected = _rejected_id(result, 'oid-ok')
    assert rejected is not None
    assert 'does-not-want' in (rejected.rationale.context_flags if rejected.rationale else {})


def test_target_scope_does_not_bypass_does_not_want(load_deck) -> None:
    # The `recursion-land` card fills BOTH the recursion-land attribute anchor AND the
    # land-event producer anchor. does_not_want=['recursion-land'] matches via the
    # former. Scoping to a DIFFERENT anchor (land-enters-battlefield) must NOT let the
    # card through: judgment sees the FULL anchor set (so does-not-want still fires),
    # and the scope only narrows the display afterwards (#119 M5). Before the fix,
    # scoping ran first and hid the recursion-land anchor, wrongly accepting the card.
    deck = load_deck(WORLD_RECLAIMER)
    cards = [_card('oid-multi', 'Multi Anchor', ['recursion-land'], ['B'])]
    enrich = _enricher({'oid-multi': {'color_identity': ['B'], 'legalities': {'commander': 'legal'}}})
    result = recommend(
        deck,
        target='land-enters-battlefield',
        search_client=make_fixture_search_client(cards),
        enrich=enrich,
        does_not_want=['recursion-land'],
        rank=False,
    )
    assert _accepted_id(result, 'oid-multi') is None  # NOT accepted despite the target scope
    rejected = _rejected_id(result, 'oid-multi')
    assert rejected is not None  # still rejected for does-not-want, scoped into the rejected view
    assert 'does-not-want' in (rejected.rationale.context_flags if rejected.rationale else {})


def test_membership_tags_pass_through(load_deck) -> None:
    deck = load_deck(WORLD_RECLAIMER)
    cards = [_card('oid-ok', 'Fixture Recursion', ['recursion-land'], ['B'])]
    enrich = _enricher({'oid-ok': {'color_identity': ['B'], 'legalities': {'commander': 'legal'}}})
    result = recommend(
        deck,
        search_client=make_fixture_search_client(cards),
        enrich=enrich,
        inventory_lookup=lambda oid: oid == 'oid-ok',
        chase_lookup=lambda _oid: False,
        rank=False,
    )
    cand = _accepted_id(result, 'oid-ok')
    assert cand is not None
    assert cand.membership_tags == ['inventory']


def test_budget_without_price_source_notes_inert(load_deck) -> None:
    deck = load_deck(WORLD_RECLAIMER)
    cards = [_card('oid-ok', 'Fixture Recursion', ['recursion-land'], ['B'])]
    enrich = _enricher({'oid-ok': {'color_identity': ['B'], 'legalities': {'commander': 'legal'}}})
    result = recommend(deck, search_client=make_fixture_search_client(cards), enrich=enrich, budget=5.0, rank=False)
    # A budget with no price_lookup cannot filter; the result says so rather than
    # silently ignoring the ceiling, and no card is budget-rejected.
    assert any('budget' in n and 'inactive' in n for n in result.notes)
    assert _accepted_id(result, 'oid-ok') is not None


def test_ranking_flows_through_recommend(load_deck) -> None:
    # Phase 5: with rank=True (default) and an injected scorer, recommend() orders the
    # survivors strongest-first, embeds each StrengthRecord, and flips ordering to
    # strength_model — offline, via the fixture strength_fn (no lake / cache).
    from pipeline.transforms.comparison.contracts import StrengthAgnostic, StrengthRecord, StrengthRelative

    deck = load_deck(WORLD_RECLAIMER)
    cards = [
        _card('oid-weak', 'Weak Fit', ['recursion-land'], ['B']),
        _card('oid-strong', 'Strong Fit', ['recursion-land'], ['B']),
    ]
    enrich = _enricher(
        {
            'oid-weak': {'color_identity': ['B'], 'legalities': {'commander': 'legal'}},
            'oid-strong': {'color_identity': ['B'], 'legalities': {'commander': 'legal'}},
        }
    )
    records = {
        'oid-weak': StrengthRecord(
            strength_relative=StrengthRelative(engine_participation=0.0),
            strength_agnostic=StrengthAgnostic(edhrec_rank=None),
        ),
        'oid-strong': StrengthRecord(
            strength_relative=StrengthRelative(engine_participation=2.0),
            strength_agnostic=StrengthAgnostic(edhrec_rank=25, game_changer=True),
        ),
    }

    def _strength_fn(_deck, oids, **_kw):
        return {oid: records[oid] for oid in oids if oid in records}

    result = recommend(deck, search_client=make_fixture_search_client(cards), enrich=enrich, strength_fn=_strength_fn)

    assert result.ordering == 'strength_model'
    ids = [c.card.oracle_id for c in result.candidates]
    assert ids[0] == 'oid-strong'  # ranked ahead of the weaker fit
    strong = _accepted_id(result, 'oid-strong')
    assert strong is not None and strong.rationale is not None
    assert strong.rationale.strength is not None  # embedded StrengthRecord
    assert strong.rationale.verdict == 'strong'  # plan-serving + game_changer


def test_ranking_receives_retrieved_card_dicts_not_bare_ids(load_deck) -> None:
    # P1: generation's retrieved card dicts (full oracle_text / keywords / cmc) are
    # handed to the scorer as `candidate_cards`, so it scores the SAME card generation
    # saw — not a lossy re-resolve by oracle_id that drops rules text and zeroes fit.
    deck = load_deck(WORLD_RECLAIMER)
    rich = {
        'oracle_id': 'oid-monarch',
        'name': 'Throne Thing',
        'otags': ['recursion-land'],  # on the land-producer demand → retrieved + matched
        'type_line': 'Artifact',
        'oracle_text': 'You become the monarch.',
        'keywords': ['Flying'],
        'mana_cost': '{3}',
        'cmc': 3.0,
        'color_identity': ['B'],
    }
    enrich = _enricher({'oid-monarch': {'color_identity': ['B'], 'legalities': {'commander': 'legal'}}})
    captured: dict[str, dict] = {}

    def fn(_deck, oids, *, candidate_cards=None, **_kw):
        captured.update(candidate_cards or {})
        return {}

    recommend(deck, search_client=make_fixture_search_client([rich]), enrich=enrich, strength_fn=fn)

    assert 'oid-monarch' in captured  # the scorer got the card, not just the id
    got = captured['oid-monarch']
    assert got['oracle_text'] == 'You become the monarch.'  # rules text preserved (the fit input)
    assert got['keywords'] == ['Flying']
    assert got['cmc'] == 3.0  # real MV denominator for value-density, no refetch


def test_event_scope_from_retained_anchor_kinds() -> None:
    # P3: event-ness is decided by the RETAINED anchor kinds, not catalog membership.
    event_only = _result_with(_cand_with_anchors('a', _sgm('event_side', 'ramp')))
    assert _event_scope(event_only, 'ramp') == ('ramp', False)  # event-kind at ref → scoped

    attr_only = _result_with(_cand_with_anchors('b', _sgm('card_attribute', 'lifegain')))
    assert _event_scope(attr_only, 'lifegain') == (None, False)  # non-event → whole-card

    strat_only = _result_with(_cand_with_anchors('c', _sgm('strategy', 'aggro')))
    assert _event_scope(strat_only, 'aggro') == (None, False)

    # The `lifegain` collision: the SAME ref is both an event-side and a CardAttribute
    # anchor → event wins, flagged ambiguous (caller gets a note).
    collision = _result_with(
        _cand_with_anchors('d', _sgm('event_side', 'lifegain'), _sgm('card_attribute', 'lifegain'))
    )
    assert _event_scope(collision, 'lifegain') == ('lifegain', True)

    assert _event_scope(event_only, None) == (None, False)  # bare call → whole-card


def test_combo_oids_unions_both_key_shapes() -> None:
    # P4: combo-piece ids are harvested from either `oids` or `card_oracle_ids`.
    combos = [{'oids': ['a', 'b']}, {'card_oracle_ids': ['c']}, {'variant_id': 'x'}]
    assert _combo_oids(combos) == {'a', 'b', 'c'}
    assert _combo_oids(None) == set()


def test_combos_promote_combo_pieces_through_recommend(load_deck) -> None:
    # P4 end-to-end: `recommend()` already has `combos`, so a combo-piece candidate is
    # promoted via derived `combo_oracle_ids` without the caller re-passing them.
    deck = load_deck(WORLD_RECLAIMER)
    cards = [_card('oid-piece', 'Combo Piece', ['recursion-land'], ['B'])]
    enrich = _enricher({'oid-piece': {'color_identity': ['B'], 'legalities': {'commander': 'legal'}}})
    captured: dict[str, set] = {}

    def fn(_deck, oids, *, combo_oracle_ids=None, **_kw):
        captured['combo'] = combo_oracle_ids or set()
        return {}

    # A realistic combo dict (generation's combo matcher needs oids + norm_names); the
    # serve-side harvester reads `oids` to derive combo_oracle_ids.
    combos = [{'variant_id': 'v1', 'oids': ['oid-piece'], 'norm_names': ['combo piece'], 'names': ['Combo Piece']}]
    recommend(
        deck,
        search_client=make_fixture_search_client(cards),
        enrich=enrich,
        combos=combos,
        strength_fn=fn,
    )
    assert 'oid-piece' in captured['combo']  # derived from `combos`, not re-passed


def test_resolved_assets_forwarded_to_scorer(load_deck) -> None:
    # P2: the SAME assets object anchor enumeration used is forwarded to the scorer, so
    # generation and scoring read one catalog (no split-brain / injected-catalog crash).
    from pipeline.transforms.strategy.assets import load_assets

    deck = load_deck(WORLD_RECLAIMER)
    cards = [_card('oid-ok', 'Fixture Recursion', ['recursion-land'], ['B'])]
    enrich = _enricher({'oid-ok': {'color_identity': ['B'], 'legalities': {'commander': 'legal'}}})
    assets = load_assets()
    captured: dict[str, object] = {}

    def fn(_deck, oids, *, assets=None, **_kw):
        captured['assets'] = assets
        return {}

    recommend(deck, search_client=make_fixture_search_client(cards), enrich=enrich, assets=assets, strength_fn=fn)
    assert captured['assets'] is assets  # the resolved object threaded through, not a default reload


def _anchor_event_recorder():
    """A strength_fn that records the ``anchor_event`` it was scoped with (and scores nothing)."""
    seen: dict[str, str | None] = {}

    def fn(_deck, oids, *, anchor_event=None, **_kw):
        seen['anchor_event'] = anchor_event
        return {}

    return fn, seen


def test_event_target_scopes_strength_to_the_event(load_deck) -> None:
    # An EVENT-shaped target (in the event catalog) is threaded into the scorer as
    # anchor_event, so the strength reading is scoped to that role (#119 S1 fix) — not the
    # whole-card reading a bare call gives.
    deck = load_deck(WORLD_RECLAIMER)
    cards = [_card('oid-ok', 'Fixture Recursion', ['recursion-land'], ['B'])]
    enrich = _enricher({'oid-ok': {'color_identity': ['B'], 'legalities': {'commander': 'legal'}}})
    fn, seen = _anchor_event_recorder()
    recommend(
        deck,
        target='land-enters-battlefield',  # a real event in the catalog
        search_client=make_fixture_search_client(cards),
        enrich=enrich,
        strength_fn=fn,
    )
    assert seen['anchor_event'] == 'land-enters-battlefield'


def test_card_attribute_target_does_not_scope_strength(load_deck) -> None:
    # A CardAttribute target is NOT an event, so there is no scorer scope for it: the
    # strength reading stays whole-card (anchor_event=None). (The role-scoped reading for
    # strategy / attribute targets is a tracked sibling strength() ask, not wired here.)
    deck = load_deck(WORLD_RECLAIMER)
    cards = [_card('oid-ok', 'Fixture Recursion', ['recursion-land'], ['B'])]
    enrich = _enricher({'oid-ok': {'color_identity': ['B'], 'legalities': {'commander': 'legal'}}})
    fn, seen = _anchor_event_recorder()
    recommend(
        deck,
        target='recursion-land',  # a CardAttribute, not an event
        search_client=make_fixture_search_client(cards),
        enrich=enrich,
        strength_fn=fn,
    )
    assert seen['anchor_event'] is None


def test_bare_recommend_is_whole_card_strength(load_deck) -> None:
    # No target ⇒ no single role to scope to ⇒ whole-card reading (anchor_event=None).
    deck = load_deck(WORLD_RECLAIMER)
    cards = [_card('oid-ok', 'Fixture Recursion', ['recursion-land'], ['B'])]
    enrich = _enricher({'oid-ok': {'color_identity': ['B'], 'legalities': {'commander': 'legal'}}})
    fn, seen = _anchor_event_recorder()
    recommend(deck, search_client=make_fixture_search_client(cards), enrich=enrich, strength_fn=fn)
    assert seen['anchor_event'] is None


def test_budget_with_price_source_filters(load_deck) -> None:
    deck = load_deck(WORLD_RECLAIMER)
    cards = [_card('oid-pricey', 'Pricey Recursion', ['recursion-land'], ['B'])]
    enrich = _enricher({'oid-pricey': {'color_identity': ['B'], 'legalities': {'commander': 'legal'}}})
    result = recommend(
        deck,
        search_client=make_fixture_search_client(cards),
        enrich=enrich,
        budget=5.0,
        price_lookup=lambda _oid: 42.0,  # over the ceiling
        rank=False,
    )
    assert _accepted_id(result, 'oid-pricey') is None
    rejected = _rejected_id(result, 'oid-pricey')
    assert rejected is not None
    assert 'budget' in (rejected.rationale.context_flags if rejected.rationale else {})


# --------------------------------------------------------------------------- #
# MCP schema — model_json_schema() smoke.
# --------------------------------------------------------------------------- #


def test_recommendation_schema_is_valid() -> None:
    schema = recommendation_schema()
    assert schema['type'] == 'object'
    assert 'candidates' in schema['properties']
    assert 'rejected' in schema['properties']
    assert 'ordering' in schema['properties']
    # The schema is self-contained (the nested DTOs are present as $defs).
    assert 'Candidate' in schema['$defs']


# --------------------------------------------------------------------------- #
# Real-lake end-to-end — OPTIONAL, integration-only (deselected by default).
# --------------------------------------------------------------------------- #


@pytest.mark.integration
@pytest.mark.skipif(not LAKE_AVAILABLE, reason='requires a hydrated lake')
def test_real_lake_recommend_end_to_end(load_deck) -> None:
    # Against the real lake the whole composition runs INCLUDING Phase-5 ranking: a
    # non-empty judged+ranked result, every accepted candidate carries a rationale with
    # the sibling's StrengthRecord embedded, and the ordering is the strength model.
    result = recommend(load_deck(WORLD_RECLAIMER))
    assert result.ordering == 'strength_model'
    assert result.candidates
    assert all(c.rationale is not None for c in result.candidates)
    assert all(c.rationale is not None and c.rationale.strength is not None for c in result.candidates)


@pytest.mark.integration
@pytest.mark.skipif(not LAKE_AVAILABLE, reason='requires a hydrated lake')
def test_real_lake_land_producer_anchor_carries_join_facts(load_deck) -> None:
    # Phase-6 behavioral criterion: against the real lake, the payoff-rich /
    # producer-thin landfall deck surfaces at least one candidate anchored at the
    # `land-enters-battlefield` PRODUCER side, and every such anchor's neutral
    # fact_snapshot records a valid join — a non-empty directed path and the real C1
    # marginal: support rises by AT MOST one (exactly one for a non-land, zero for a
    # land, which is excluded from the side's support), connectivity by at most one
    # (one for a both-sides relay). Never the old flat `+1` that over-counted lands.
    result = recommend(load_deck(WORLD_RECLAIMER))
    producer_anchors = [
        anchor
        for candidate in result.candidates
        for anchor in candidate.anchors
        if anchor.target_ref == 'land-enters-battlefield' and anchor.direction == 'producer'
    ]
    assert producer_anchors, 'expected land-enters-battlefield producer-side anchors on the real lake'
    for anchor in producer_anchors:
        snap = anchor.fact_snapshot
        assert snap.path, 'producer anchor must carry a non-empty directed path'
        assert snap.support_before <= snap.support_after <= snap.support_before + 1
        assert snap.connectivity_before <= snap.connectivity_after <= snap.connectivity_before + 1
