"""Tests for Phase-5 strength ranking (``rank.rank_result``).

Offline + hermetic: a fixture ``strength_fn`` returns crafted
:class:`StrengthRecord`s, so ranking is exercised without a lake or the Scryfall
strength cache. The ordering + ``strong``-verdict POLICY lives in ``rank.py``; these
pin it. The scorer itself is the comparison engine's and is tested there.
"""

from __future__ import annotations

from collections.abc import Callable

from pipeline.transforms.comparison.contracts import StrengthAgnostic, StrengthRecord, StrengthRelative
from pipeline.transforms.recommend.contracts import (
    Candidate,
    CardRef,
    FactSnapshot,
    Rationale,
    RecommendationResult,
    StrategyGraphMembership,
    Verdict,
)
from pipeline.transforms.recommend.generate import _DEGRADED_ORDER_NOTE
from pipeline.transforms.recommend.judgment import _PENDING_STRENGTH
from pipeline.transforms.recommend.rank import rank_result


def _sgm(target_ref: str = 'land-enters-battlefield') -> StrategyGraphMembership:
    return StrategyGraphMembership(
        proposed_membership_ref=f't:{target_ref}',
        target_kind='event_side',
        target_ref=target_ref,
        direction='producer',
        fact_snapshot=FactSnapshot(matched_attributes=['recursion-land'], path=['candidate']),
    )


def _accepted(oracle_id: str, name: str, *, verdict: Verdict = 'marginal', n_anchors: int = 1) -> Candidate:
    refs = ['land-enters-battlefield', 'graveyard-recursion', 'ramp'][:n_anchors]
    return Candidate(
        card=CardRef(oracle_id=oracle_id, name=name),
        anchors=[_sgm(r) for r in refs],
        rationale=Rationale(
            verdict=verdict,
            confidence='low',
            prose=f'Fills 1 structural anchor(s). {_PENDING_STRENGTH}',
            context_flags={},
        ),
    )


def _result(candidates: list[Candidate]) -> RecommendationResult:
    return RecommendationResult(deck_id='d', target_ref='d', ordering='degraded_structural', candidates=candidates)


def _record(
    *, fit: float = 0.0, rank: int | None = None, gc: bool = False, combo: bool = False, vd: float = 0.0
) -> StrengthRecord:
    return StrengthRecord(
        strength_relative=StrengthRelative(engine_participation=fit),
        strength_agnostic=StrengthAgnostic(edhrec_rank=rank, game_changer=gc, combo=combo, value_density=vd),
    )


def _strength_fn(records: dict[str, StrengthRecord]) -> Callable[..., dict[str, StrengthRecord]]:
    def fn(_deck: dict, oracle_ids: list[str], **_kw: object) -> dict[str, StrengthRecord]:
        return {oid: records[oid] for oid in oracle_ids if oid in records}

    return fn


def test_rank_flips_ordering_and_embeds_record() -> None:
    result = _result([_accepted('a', 'A')])
    ranked = rank_result(result, {'cards': []}, strength_fn=_strength_fn({'a': _record(fit=1.0, rank=100)}))
    assert ranked.ordering == 'strength_model'
    assert ranked.candidates[0].rationale is not None
    assert ranked.candidates[0].rationale.strength is not None
    assert ranked.candidates[0].rationale.strength.strength_agnostic.edhrec_rank == 100


def test_rank_orders_strongest_first() -> None:
    # Generation order (weak, strong); ranking must put the stronger (higher axis-A fit
    # + a promote flag + a known rank) first.
    weak = _accepted('w', 'Weak')
    strong = _accepted('s', 'Strong')
    records = {'w': _record(fit=0.0, rank=None), 's': _record(fit=2.0, rank=50, gc=True)}
    ranked = rank_result(_result([weak, strong]), {'cards': []}, strength_fn=_strength_fn(records))
    assert [c.card.oracle_id for c in ranked.candidates] == ['s', 'w']


def test_rank_axis_a_fit_outranks_better_popularity() -> None:
    # Axis A (serves THIS plan) gates axis B: a card that fits the plan ranks above a
    # more-popular card that does not, even with a far better edhrec_rank.
    fits = _accepted('fit', 'Fits Plan')
    popular = _accepted('pop', 'Popular Misfit')
    records = {'fit': _record(fit=3.0, rank=5000), 'pop': _record(fit=0.0, rank=1)}
    ranked = rank_result(_result([popular, fits]), {'cards': []}, strength_fn=_strength_fn(records))
    assert [c.card.oracle_id for c in ranked.candidates] == ['fit', 'pop']


def test_rank_unlocks_strong_for_plan_serving_promote_card() -> None:
    c = _accepted('s', 'Strong', verdict='consider')
    ranked = rank_result(
        _result([c]), {'cards': []}, strength_fn=_strength_fn({'s': _record(fit=1.0, rank=10, gc=True)})
    )
    assert ranked.candidates[0].rationale is not None
    assert ranked.candidates[0].rationale.verdict == 'strong'


def test_rank_no_promote_flag_keeps_degraded_verdict() -> None:
    # Great rank + strong fit but NO promote flag ⇒ not `strong` (no arbitrary cutoff).
    c = _accepted('x', 'X', verdict='consider')
    ranked = rank_result(_result([c]), {'cards': []}, strength_fn=_strength_fn({'x': _record(fit=5.0, rank=1)}))
    assert ranked.candidates[0].rationale is not None
    assert ranked.candidates[0].rationale.verdict == 'consider'


def test_rank_combo_flag_also_unlocks_strong() -> None:
    c = _accepted('c', 'Combo Piece', verdict='marginal')
    ranked = rank_result(_result([c]), {'cards': []}, strength_fn=_strength_fn({'c': _record(fit=1.0, combo=True)}))
    assert ranked.candidates[0].rationale is not None
    assert ranked.candidates[0].rationale.verdict == 'strong'


def test_rank_unscored_candidate_sorts_last_with_strength_none() -> None:
    scored = _accepted('a', 'A')
    unscored = _accepted('z', 'Z')
    records = {'a': _record(fit=1.0, rank=100)}  # 'z' not scored
    ranked = rank_result(_result([unscored, scored]), {'cards': []}, strength_fn=_strength_fn(records))
    assert [c.card.oracle_id for c in ranked.candidates] == ['a', 'z']
    assert ranked.candidates[1].rationale is not None
    assert ranked.candidates[1].rationale.strength is None


def test_rank_empty_pool_relabels_ordering() -> None:
    ranked = rank_result(_result([]), {'cards': []}, strength_fn=_strength_fn({}))
    assert ranked.ordering == 'strength_model'
    assert ranked.candidates == []


# --- P8/P9: equal-fit lexicographic tiebreaks (the key is total) -----------------------


def test_equal_fit_promote_flag_breaks_tie() -> None:
    # Identical axis-A fit: the promote flag (game_changer/combo) is the next discriminator.
    plain = _accepted('p', 'Plain')
    flagged = _accepted('f', 'Flagged')
    records = {'p': _record(fit=1.0, rank=10), 'f': _record(fit=1.0, rank=9000, combo=True)}
    ranked = rank_result(_result([plain, flagged]), {'cards': []}, strength_fn=_strength_fn(records))
    assert [c.card.oracle_id for c in ranked.candidates] == ['f', 'p']


def test_equal_fit_and_promote_known_rank_beats_unknown() -> None:
    # Same fit, neither promoted: a known edhrec_rank sorts ahead of an UNKNOWN (None)
    # rank — unknown is not weak, it simply has no popularity position.
    known = _accepted('k', 'Known')
    unknown = _accepted('u', 'Unknown')
    records = {'k': _record(fit=1.0, rank=5000), 'u': _record(fit=1.0, rank=None)}
    ranked = rank_result(_result([unknown, known]), {'cards': []}, strength_fn=_strength_fn(records))
    assert [c.card.oracle_id for c in ranked.candidates] == ['k', 'u']


def test_equal_fit_promote_rank_value_density_breaks_tie() -> None:
    # Tie through fit/promote/rank: the value-density corrective decides (higher first).
    lean = _accepted('l', 'Lean')
    dense = _accepted('d', 'Dense')
    records = {'l': _record(fit=1.0, rank=100, vd=0.1), 'd': _record(fit=1.0, rank=100, vd=0.9)}
    ranked = rank_result(_result([lean, dense]), {'cards': []}, strength_fn=_strength_fn(records))
    assert [c.card.oracle_id for c in ranked.candidates] == ['d', 'l']


def test_fully_equal_records_break_tie_by_name_then_oracle_id() -> None:
    # Every strength component equal: name orders first, then oracle_id makes the key
    # TOTAL so two same-named printings never compare equal (deterministic output).
    rec = _record(fit=1.0, rank=100)
    same_name_hi = _accepted('oid-2', 'Same Name')
    same_name_lo = _accepted('oid-1', 'Same Name')
    later_name = _accepted('oid-0', 'Zzz Later')
    records = {'oid-2': rec, 'oid-1': rec, 'oid-0': rec}
    ranked = rank_result(
        _result([later_name, same_name_hi, same_name_lo]), {'cards': []}, strength_fn=_strength_fn(records)
    )
    # 'Same Name' (both) before 'Zzz Later'; within the name tie, oracle_id ascends.
    assert [c.card.oracle_id for c in ranked.candidates] == ['oid-1', 'oid-2', 'oid-0']


def test_scored_zero_fit_still_sorts_before_unscored() -> None:
    # A scored card with zero axis-A fit still carries a strength signal, so it sorts
    # ahead of an unscored card — scored-before-unscored is the leading discriminator.
    scored_zero = _accepted('s', 'Scored Zero')
    unscored = _accepted('u', 'Unscored')
    records = {'s': _record(fit=0.0, rank=None)}  # 'u' absent from the pool
    ranked = rank_result(_result([unscored, scored_zero]), {'cards': []}, strength_fn=_strength_fn(records))
    assert [c.card.oracle_id for c in ranked.candidates] == ['s', 'u']


# --- P7: idempotent re-ranking (shared disclaimer constant, no stacked clauses) --------


def test_reranking_is_idempotent_in_prose_and_order() -> None:
    result = _result([_accepted('a', 'A'), _accepted('b', 'B')])
    records = {'a': _record(fit=2.0, rank=10), 'b': _record(fit=1.0, rank=20)}
    once = rank_result(result, {'cards': []}, strength_fn=_strength_fn(records))
    twice = rank_result(once, {'cards': []}, strength_fn=_strength_fn(records))
    assert [c.card.oracle_id for c in once.candidates] == [c.card.oracle_id for c in twice.candidates]
    for c1, c2 in zip(once.candidates, twice.candidates, strict=True):
        assert c1.rationale is not None and c2.rationale is not None
        # No second strength clause stacked, and the pending disclaimer stays dropped.
        assert c1.rationale.prose == c2.rationale.prose
        assert c2.rationale.prose.count('Strength ranked') == 1
        assert _PENDING_STRENGTH not in c2.rationale.prose


# --- P6: the degraded-order note is dropped once ranking flips the ordering -------------


def test_degraded_order_note_dropped_after_ranking() -> None:
    result = _result([_accepted('a', 'A')]).model_copy(
        update={'notes': [_DEGRADED_ORDER_NOTE, 'keep this unrelated note']}
    )
    ranked = rank_result(result, {'cards': []}, strength_fn=_strength_fn({'a': _record(fit=1.0, rank=100)}))
    assert _DEGRADED_ORDER_NOTE not in ranked.notes
    assert 'keep this unrelated note' in ranked.notes
