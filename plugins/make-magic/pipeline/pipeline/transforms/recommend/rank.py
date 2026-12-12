# pyright: strict
"""Phase 5: strength ranking — flips the degraded structural order to ``strength_model``.

Generation produces the structural pool and judgment gates it (Phases 3/4); this
final phase *orders* the accepted candidates by the sibling deck-comparison effort's
``strength()`` scorer, embeds each card's typed :class:`StrengthRecord` into its
``Rationale.strength``, and unlocks the ``strong`` verdict. Ranking is OWNED by the
comparison engine — this module only CONSUMES it (one model, no fork), so there is no
scoring logic here, only the consumer's two documented policy choices:

* **ordering** — scored candidates first (an unscored card carries no strength signal),
  then axis A (does the card serve THIS plan: ``engine_participation``), then the
  asymmetric promote flags (``game_changer`` / ``combo``), then the ``edhrec_rank``
  popularity backbone (lower = stronger; UNKNOWN sorts last — unknown is *not* weak, but
  a rank-blind card has no popularity position), then the value-density corrective, then
  name and ``oracle_id`` for a stable, total tiebreak. This is the design's "gate/weight
  axis B by axis A", expressed as a deterministic lexicographic key — no single aggregate
  power scalar (the three proxies can disagree, design §9).
* **``strong`` verdict** — reserved for a card that BOTH serves the plan
  (``engine_participation > 0``) AND carries an asymmetric promote flag
  (``game_changer`` or ``combo``). No arbitrary ``edhrec_rank`` cutoff decides power —
  the flags are the only non-popularity high-power signal the record carries. A card
  without that pairing keeps its degraded structural verdict (``consider`` / ``marginal``
  by anchor breadth). Conservative on purpose; widen only with evidence.

The scorer is injected (``strength_fn``) so the offline suite ranks a fixture pool
without a lake or the Scryfall cache; the default path uses the real ``strength()``.
"""

from __future__ import annotations

from typing import Any, Protocol

from pipeline.transforms.comparison.contracts import StrengthRecord
from pipeline.transforms.recommend.contracts import Candidate, Rationale, RecommendationResult, Verdict
from pipeline.transforms.recommend.notes import DEGRADED_ORDER_NOTE, PENDING_STRENGTH


class StrengthFn(Protocol):
    """The recommend → comparison scorer seam (I3).

    Typing the call shape (not an erased ``Callable[..., …]``) makes an arg/kwarg mismatch
    between this consumer and the comparison engine's ``strength()`` visible to the type
    checker — the one boundary where a refactor silently breaks. The default is the real
    ``strength()``; tests inject a fixture. ``deck`` and ``oracle_ids`` are positional (the
    scorer names its first parameter ``deck_or_dump``, so they are positional-only here);
    the rest are keyword, matching ``strength()``'s keyword surface.
    """

    def __call__(
        self,
        deck: dict[str, Any],
        oracle_ids: list[str],
        /,
        *,
        anchor_event: str | None = ...,
        strength_data: dict[str, Any] | None = ...,
        candidate_cards: dict[str, dict[str, Any]] | None = ...,
        combo_oracle_ids: set[str] | None = ...,
        assets: object = ...,
    ) -> dict[str, StrengthRecord]: ...


#: Sentence stems this phase appends to a candidate's prose once strength is wired.
#: Stripping them (together with the shared :data:`PENDING_STRENGTH` disclaimer)
#: before re-appending keeps re-ranking idempotent — a second ``rank_result`` pass
#: rebuilds the same prose instead of stacking a second strength clause.
_STRENGTH_PROSE_STEMS = (' Strength ranked', ' Strength: not scored')


def _default_strength_fn() -> StrengthFn:
    """The real comparison-engine scorer (imported lazily to keep import light)."""
    from pipeline.transforms.comparison import strength

    return strength


def _sort_key(
    record: StrengthRecord | None, name: str, oracle_id: str
) -> tuple[int, float, int, tuple[bool, int], float, str, str]:
    """Deterministic strength order (ascending sort ⇒ strongest first).

    The key is total: no two distinct candidates ever tie, because ``oracle_id`` (the
    durable card identity) is the final component after ``name``. Components, in order:

    #. **scored before unscored** — a card the scorer returned no record for carries no
       strength signal, so it sorts after *every* scored candidate (not merely last
       within a zero-axis-A bucket). Unscored ≠ weak, but it has nothing to rank by.
    #. **axis A** (``engine_participation``, higher first) — does the card serve THIS plan.
    #. **promote** (``game_changer`` / ``combo``, flagged first) — the asymmetric high-power signal.
    #. **edhrec_rank** (lower first) — popularity backbone; UNKNOWN sorts last via the
       ``(rank is None, …)`` discriminator, so no magic ceiling stands in for "unknown".
    #. **value_density** (higher first) — the corrective.
    #. **name**, then **oracle_id** — stable, total tiebreak.
    """
    if record is None:
        return (1, 0.0, 0, (True, 0), 0.0, name, oracle_id)
    rel, agn = record.strength_relative, record.strength_agnostic
    promote = 1 if (agn.game_changer or agn.combo) else 0
    rank = agn.edhrec_rank
    vd = agn.value_density or 0.0
    # Negate the "higher is stronger" axes so a plain ascending sort puts the strongest
    # first. ``(rank is None, rank)`` floats a known rank ahead of an unknown one and
    # then ascends within the known ranks (lower is stronger) — no sentinel ceiling.
    return (
        0,
        -rel.engine_participation,
        -promote,
        (rank is None, rank if rank is not None else 0),
        -vd,
        name,
        oracle_id,
    )


def _ranked_verdict(record: StrengthRecord | None, current: Verdict) -> Verdict:
    """Upgrade to ``strong`` only for a plan-serving card with a promote flag; else keep."""
    if record is not None:
        agn = record.strength_agnostic
        if record.strength_relative.engine_participation > 0 and (agn.game_changer or agn.combo):
            return 'strong'
    return current


def _structural_base(prose: str) -> str:
    """The candidate's structural prose, stripped of any strength clause.

    Removes the shared :data:`PENDING_STRENGTH` disclaimer and any strength sentence a
    prior pass appended, so ranking the same result twice rebuilds identical prose rather
    than stacking clauses. The pending disclaimer is imported from the shared ``notes``
    module (not re-spelled here), so the phases cannot drift out of sync.
    """
    base = prose.replace(PENDING_STRENGTH, '')
    for stem in _STRENGTH_PROSE_STEMS:
        idx = base.find(stem)
        if idx != -1:
            base = base[:idx]
    return base.rstrip()


def _reranked_rationale(rationale: Rationale | None, record: StrengthRecord | None) -> Rationale | None:
    """Embed the strength record, upgrade the verdict, and refresh the prose/confidence."""
    if rationale is None:
        return None
    verdict = _ranked_verdict(record, rationale.verdict)
    # Drop the pending-strength disclaimer now that strength IS wired; state the basis.
    base = _structural_base(rationale.prose)
    if record is None:
        prose = f'{base} Strength: not scored (card absent from the strength pool).'
        confidence = rationale.confidence
    else:
        prose = f'{base} Strength ranked (popularity + heuristics, never win-rate; basis={record.basis}).'
        confidence = record.confidence
    return rationale.model_copy(
        update={'strength': record, 'verdict': verdict, 'prose': prose, 'confidence': confidence}
    )


def rank_result(
    result: RecommendationResult,
    deck: dict[str, Any],
    *,
    strength_fn: StrengthFn | None = None,
    strength_data: dict[str, Any] | None = None,
    candidate_cards: dict[str, dict[str, Any]] | None = None,
    combo_oracle_ids: set[str] | None = None,
    anchor_event: str | None = None,
    assets: object = None,
) -> RecommendationResult:
    """Rank the accepted candidates by strength and flip ``ordering`` to ``strength_model``.

    Scores every accepted candidate through ``strength_fn`` (default: the comparison
    engine's ``strength()``), embeds each :class:`StrengthRecord` into its rationale,
    upgrades the verdict to ``strong`` where warranted, and re-orders strongest-first.
    The ``rejected`` set is left untouched (a gated-out card is not ranked). An empty
    accepted set still relabels the ordering so the contract reflects that ranking ran.
    """
    fn = strength_fn or _default_strength_fn()
    oracle_ids = [c.card.oracle_id for c in result.candidates]
    records: dict[str, StrengthRecord] = {}
    if oracle_ids:
        records = fn(
            deck,
            oracle_ids,
            anchor_event=anchor_event,
            strength_data=strength_data,
            candidate_cards=candidate_cards,
            combo_oracle_ids=combo_oracle_ids,
            assets=assets,
        )

    ranked: list[Candidate] = [
        c.model_copy(update={'rationale': _reranked_rationale(c.rationale, records.get(c.card.oracle_id))})
        for c in result.candidates
    ]
    ranked.sort(key=lambda c: _sort_key(c.rationale.strength if c.rationale else None, c.card.name, c.card.oracle_id))

    # The degraded-order disclaimer described generation's fallback order; ranking has
    # replaced it, so drop that note (idempotent) as the ordering flips to strength_model.
    notes = [n for n in result.notes if n != DEGRADED_ORDER_NOTE]
    return result.model_copy(update={'candidates': ranked, 'ordering': 'strength_model', 'notes': notes})
