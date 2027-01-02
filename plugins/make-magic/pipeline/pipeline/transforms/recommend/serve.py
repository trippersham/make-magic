"""Serving: the ``recommend()`` library entry + its MCP-ready schema (Phase 4b).

This is the one call a caller makes to get recommendations: it composes the two
prior phases — Phase 3 :func:`~pipeline.transforms.recommend.generate.generate_candidates`
(anchors → demand-set query → structurally-fitting pool) into Phase 4a
:func:`~pipeline.transforms.recommend.judgment.judge` (enrichment + hard gates +
a degraded, transparent rationale) — and returns the single typed
:class:`~pipeline.transforms.recommend.contracts.RecommendationResult` the app, the
skills, a direct agent caller, and the ``collection recommend`` CLI verb all consume.

Why a thin composing layer (not more logic)
--------------------------------------------
The two phases already own the hard parts; serving must add no new judgment. Its
only net-new behavior is the ``target`` scope — the polymorphic narrowing of a bare
whole-deck recommendation to one anchor of interest (a Strategy, an Engine/event
ref, or a CardAttribute). That is expressed as a *filter over the enumerated
anchors* on the generated pool, never as a second query or a per-strategy branch:
an anchor is in scope when its stable ``target_ref`` is the requested target, or
when the target is one of the attributes that anchor matched. Scoping runs AFTER
judgment (so a gate never misses an anchor the scope would hide) and narrows both
the accepted candidates and the gated-out :attr:`RecommendationResult.rejected` set.

Seams stay injectable
----------------------
Every I/O seam the composed phases expose is threaded straight through —
``search_client`` (retrieval), ``enrich`` (candidate enrichment), the optional
membership / price lookups — so the default path reads the OFFLINE local lake and
the unit suite injects fixtures and never touches the lake or the network
(local-first rule). The lake precondition stays loud: when it is absent on the
default path, the inherited ``collection hydrate-lake`` ``RuntimeError`` from
Phase 3/4a propagates unswallowed.
"""

from __future__ import annotations

from dataclasses import dataclass

from pipeline.transforms.recommend.anchors import DEFAULT_SATURATION, SaturationConfig
from pipeline.transforms.recommend.contracts import (
    Candidate,
    RecommendationResult,
    StrategyGraphMembership,
)
from pipeline.transforms.recommend.generate import (
    MembershipLookup,
    generate_candidates,
)
from pipeline.transforms.recommend.judgment import EnrichFn, PriceLookup, judge
from pipeline.transforms.recommend.rank import StrengthFn, rank_result
from pipeline.transforms.strategy.assets import StrategyAssets, load_assets
from pipeline.transforms.strategy.config import StrategyConfig
from pipeline.transforms.strategy.engine_hydration import SearchClient

#: Caveat appended when a budget ceiling is requested but no price source is wired.
#: The budget gate (Phase 4a) is active only when BOTH a budget and a ``price_lookup``
#: are supplied; a bare budget cannot filter anything, so the result says so rather
#: than silently ignoring the ceiling.
_BUDGET_INERT_NOTE = (
    'budget ceiling {budget:g} was requested but no price source is wired, so the budget '
    'gate is inactive; inject a price_lookup to enforce it'
)


#: The anchor kinds whose ``target_ref`` is an event name — the only targets the
#: strength scorer can scope to (its ``anchor_event`` role scope).
_EVENT_ANCHOR_KINDS = frozenset({'event_side', 'engine_slot'})


def _event_scope(result: RecommendationResult, target: str | None) -> tuple[str | None, bool]:
    """The ``anchor_event`` to scope the strength reading to, and whether it was ambiguous.

    The scorer's only role scope is ``anchor_event`` (an event name). ``target`` is
    polymorphic — a Strategy, an event ref, or a CardAttribute — and those namespaces
    overlap (e.g. ``lifegain`` is BOTH an event and a CardAttribute), so catalog
    membership can't tell which the caller meant. The RETAINED anchors do: the target
    is event-scoped iff a kept anchor is an event-kind anchor (``event_side`` /
    ``engine_slot``) AT that ref — i.e. the target is actually being used as an event
    here. A Strategy / CardAttribute target keeps only non-event anchors → whole-card
    (the documented limit, sibling ask #138). ``ambiguous`` is True when the same ref
    is BOTH an event-kind and a non-event anchor in the kept set; event wins and the
    caller is told via a result note.
    """
    if target is None:
        return None, False
    event_hit = False
    nonevent_hit = False
    for cand in result.candidates:
        for a in cand.anchors:
            if a.target_ref == target:
                if a.target_kind in _EVENT_ANCHOR_KINDS:
                    event_hit = True
                else:
                    nonevent_hit = True
    return (target if event_hit else None), (event_hit and nonevent_hit)


def _combo_oids(combos: list[dict] | None) -> set[str]:
    """The union of piece oracle_ids across ``combos`` (keys ``oids`` / ``card_oracle_ids``).

    So a combo-piece candidate is promoted (``StrengthAgnostic.combo``) from the SAME
    combo data the call already supplies to generation, instead of silently ranking
    ``combo=False`` unless the caller re-passes the ids as ``combo_oracle_ids``.
    """
    out: set[str] = set()
    for combo in combos or []:
        for oid in combo.get('oids') or combo.get('card_oracle_ids') or []:
            out.add(str(oid))
    return out


def _anchor_in_scope(anchor: StrategyGraphMembership, target: str) -> bool:
    """Whether one anchor edge is within the requested ``target`` scope.

    Polymorphic by design: ``target`` may name a Strategy, an Engine/event ref, or a
    CardAttribute, and all three are the same stable-id comparison. An anchor is in
    scope when it IS that instance (``target_ref`` equals the target — the strategy /
    event / attribute node the anchor is anchored at) OR when the target is one of
    the attributes this anchor matched (so targeting an attribute also keeps the
    directed event/engine anchors that attribute sits on). No ``AnchorKind`` branch:
    the match is on identity, not kind.
    """
    return anchor.target_ref == target or target in anchor.fact_snapshot.matched_attributes


def _scope_candidates(candidates: list[Candidate], target: str) -> list[Candidate]:
    """Keep only the anchors in scope, dropping a candidate left with none."""
    scoped: list[Candidate] = []
    for candidate in candidates:
        kept = [a for a in candidate.anchors if _anchor_in_scope(a, target)]
        if kept:
            scoped.append(candidate.model_copy(update={'anchors': kept}))
    return scoped


def _scope_to_target(result: RecommendationResult, target: str) -> RecommendationResult:
    """Narrow a JUDGED result to the anchors matching ``target`` — display scope only.

    Applied AFTER judgment (not before): judgment must see each candidate's FULL
    anchors so its gates — especially does-not-want, which reads the anchor identities
    a card would fill — decide on the whole card. Scoping before judgment let a
    ``target`` call hide the very anchor a does-not-want term matched, so a card the
    deck excludes was wrongly accepted. Here it only narrows what is shown: both the
    accepted ``candidates`` and the ``rejected`` set are scoped to the requested
    instance, order preserved. A caveat records the applied scope.
    """
    notes = [*result.notes, f'scoped to target {target!r}: only anchors at this instance are kept']
    return result.model_copy(
        update={
            'candidates': _scope_candidates(result.candidates, target),
            'rejected': _scope_candidates(result.rejected, target),
            'notes': notes,
        }
    )


@dataclass(frozen=True)
class RecommendQuery:
    """The ASK — what the caller is requesting for this deck (per-call, user-facing).

    The subject you recommend *for* — ``deck`` — is NOT a field: it stays a
    positional argument to :func:`recommend` / :func:`_recommend_core`, distinct
    from these refinements over it. The fields are the refinements: an optional
    polymorphic ``target`` scope (a Strategy / Engine-event ref / CardAttribute),
    the ``include_augment`` reach, a stated ``does_not_want`` filter, a ``budget``
    ceiling, and the ``rank`` mode flag (strength order vs. structural order). Every
    default is byte-identical to the flat :func:`recommend` signature, so packing a
    call into this object changes nothing.
    """

    target: str | None = None
    include_augment: bool = False
    does_not_want: list[str] | None = None
    budget: float | None = None
    rank: bool = True


@dataclass(frozen=True)
class RecommendDeps:
    """The SEAMS — injectable I/O / infra, stable across calls (composition + tests).

    A container of OPTIONAL seams that constructs nothing: every field defaults to
    the same sentinel the flat signature used (``None``, or the shared
    ``DEFAULT_SATURATION`` singleton), so building a default ``RecommendDeps()``
    reads no lake and loads no catalog. The one eager step — resolving ``assets``
    (``load_assets(cfg)`` when ``assets is None``) — lives in
    :func:`_recommend_core`, not here, which preserves the lazy-default contract:
    an unset seam stays ``None`` and is defaulted lazily deep in the composed
    phases. An injected seam is stored by reference (no copy), so the SAME object
    threads through generation and ranking.
    """

    search_client: SearchClient | None = None
    enrich: EnrichFn | None = None
    price_lookup: PriceLookup | None = None
    inventory_lookup: MembershipLookup | None = None
    chase_lookup: MembershipLookup | None = None
    strength_fn: StrengthFn | None = None
    assets: StrategyAssets | None = None
    cfg: StrategyConfig | None = None
    saturation: SaturationConfig = DEFAULT_SATURATION


@dataclass(frozen=True)
class RecommendData:
    """PRE-COMPUTED pass-throughs — already-retrieved cards / scores / combos (perf-only).

    Per-call optimization inputs, semantically distinct from the stable
    :class:`RecommendDeps` seams (data, not callables; they vary call-to-call).
    ``combos`` is dual-role — a genuine input to generation AND the source of the
    derived ``combo_oracle_ids`` default — so it lives here with the other data,
    while the two derived fallbacks stay in :func:`_recommend_core`
    (``candidate_cards`` → the generation card-sink when unset, ``combo_oracle_ids``
    → :func:`_combo_oids` of ``combos`` when unset). The fields hold mutable dicts
    but are never reassigned; defaults are all ``None``, matching the flat signature.
    """

    strength_data: dict | None = None
    candidate_cards: dict[str, dict] | None = None
    combos: list[dict] | None = None
    combo_oracle_ids: set[str] | None = None


def _recommend_core(
    deck: dict,
    query: RecommendQuery,
    deps: RecommendDeps,
    data: RecommendData,
) -> RecommendationResult:
    """Compose Phase 3 generation into Phase 4a judgment and Phase 5 ranking.

    The behavior-preserving core behind the flat :func:`recommend` wrapper: it reads
    the ask from ``query``, the seams from ``deps``, and the pre-computed
    pass-throughs from ``data``, then runs the same composed sequence —
    resolve-assets-once → generate → judge → scope → rank → budget-note — that the
    flat signature always ran. See :func:`recommend` for the full parameter contract;
    this function only regroups those parameters by kind, nothing else.
    """
    # Resolve the strategy assets ONCE and thread the same object through generation and
    # ranking, so anchor enumeration and the strength scorer read one catalog. Passing
    # the caller's own ``assets`` to generation but letting the scorer load the default
    # split the two apart (and could crash the scorer on an injected-catalog event).
    resolved_assets = deps.assets if deps.assets is not None else load_assets(deps.cfg)

    # Capture the card dicts generation retrieved so ranking scores the SAME cards
    # (full oracle_text / keywords / cmc), rather than re-resolving them by oracle_id —
    # a lossy refetch that drops rules text and zeroes attribute fit. An explicitly
    # injected ``candidate_cards`` (tests) still wins over this captured sink.
    retrieved_cards: dict[str, dict] = {}
    pool = generate_candidates(
        deck,
        search_client=deps.search_client,
        include_augment=query.include_augment,
        target_ref=query.target,
        inventory_lookup=deps.inventory_lookup,
        chase_lookup=deps.chase_lookup,
        combos=data.combos,
        assets=resolved_assets,
        cfg=deps.cfg,
        saturation=deps.saturation,
        card_sink=retrieved_cards,
    )

    # Judge the FULL pool first (every candidate's whole anchor set), THEN scope the
    # display — so `target` narrows what is shown without hiding an anchor a gate
    # (does-not-want) needed to see.
    judged = judge(
        pool,
        deck,
        enrich=deps.enrich,
        does_not_want=query.does_not_want,
        budget=query.budget,
        price_lookup=deps.price_lookup,
    )
    if query.target is not None:
        judged = _scope_to_target(judged, query.target)

    # Phase 5: rank the accepted survivors by the comparison engine's strength()
    # (axis-A fit gating axis-B power), embed each StrengthRecord, unlock `strong`, and
    # flip `ordering` to `strength_model`. `rank=False` returns the raw structural pool
    # (`degraded_structural`) for a caller that wants generation's order untouched. An
    # EVENT-shaped target scopes the strength reading to that role (axis-A fit +
    # value-density against the event's producer family); a Strategy / CardAttribute
    # target has no scorer scope and reads whole-card (bare call is whole-card too).
    if query.rank:
        anchor_event, ambiguous = _event_scope(judged, query.target)
        if ambiguous:
            judged = judged.model_copy(
                update={
                    'notes': [
                        *judged.notes,
                        f'target {query.target!r} names both an event and a non-event instance; '
                        'scored against the event role — pass the non-event target alone to avoid this',
                    ]
                }
            )
        judged = rank_result(
            judged,
            deck,
            strength_fn=deps.strength_fn,
            strength_data=data.strength_data,
            candidate_cards=data.candidate_cards if data.candidate_cards is not None else retrieved_cards,
            combo_oracle_ids=data.combo_oracle_ids if data.combo_oracle_ids is not None else _combo_oids(data.combos),
            anchor_event=anchor_event,
            assets=resolved_assets,
        )

    if query.budget is not None and deps.price_lookup is None:
        judged = judged.model_copy(update={'notes': [*judged.notes, _BUDGET_INERT_NOTE.format(budget=query.budget)]})
    return judged


def recommend(
    deck: dict,
    *,
    target: str | None = None,
    include_augment: bool = False,
    search_client: SearchClient | None = None,
    enrich: EnrichFn | None = None,
    does_not_want: list[str] | None = None,
    budget: float | None = None,
    price_lookup: PriceLookup | None = None,
    inventory_lookup: MembershipLookup | None = None,
    chase_lookup: MembershipLookup | None = None,
    combos: list[dict] | None = None,
    assets: StrategyAssets | None = None,
    cfg: StrategyConfig | None = None,
    saturation: SaturationConfig = DEFAULT_SATURATION,
    rank: bool = True,
    strength_fn: StrengthFn | None = None,
    strength_data: dict | None = None,
    candidate_cards: dict[str, dict] | None = None,
    combo_oracle_ids: set[str] | None = None,
) -> RecommendationResult:
    """Recommend cards for a deck: compose Phase 3 generation into Phase 4a judgment.

    Generates the structurally-fitting candidate pool from the deck's anchors, judges
    it (enrichment + one ordered hard-gate pass + a degraded rationale), narrows it to
    ``target`` when given, then (Phase 5, ``rank=True``) ORDERS the survivors by the
    comparison engine's ``strength()``, embedding each :class:`StrengthRecord` and
    unlocking the ``strong`` verdict. The returned :class:`RecommendationResult` carries
    the accepted ``candidates`` strongest-first (``ordering='strength_model'``), each
    with its anchors + a transparent ``rationale``, and the hard-gated ``rejected`` set
    (each naming the deciding gate; an already-in-deck card is silently excluded, not
    rejected) — the one contract the app, skills, agent callers, and the CLI consume.

    Parameters
    ----------
    target
        Optional polymorphic scope — a Strategy name, an Engine/event ref, or a
        CardAttribute name. Filters the enumerated anchors to that instance (a bare
        deck keeps all anchors) and labels the result's ``target_ref``.
    include_augment
        Also attach to ``augment`` anchors (deepen already-rich sides); off by
        default (complement holes are the structural suggestions).
    search_client, enrich
        The retrieval and enrichment seams, defaulting to the OFFLINE local lake;
        the unit suite injects fixtures. Keeping them injectable is what keeps the
        default suite off the lake and the network.
    does_not_want, budget, price_lookup
        Judgment context: a stated does-not-want filter, and the budget gate (active
        only when BOTH ``budget`` and ``price_lookup`` are supplied).
    inventory_lookup, chase_lookup
        Optional ``oracle_id -> bool`` membership stores; when injected a candidate
        is tagged ``inventory`` / ``chase`` accordingly.
    rank, strength_fn, strength_data, candidate_cards, combo_oracle_ids
        Phase-5 ranking seam. ``rank=True`` (default) orders the survivors via
        ``strength_fn`` (default: the comparison engine's ``strength()``) and flips
        ``ordering`` to ``strength_model``; ``rank=False`` keeps generation's
        ``degraded_structural`` order. ``strength_data`` / ``candidate_cards`` /
        ``combo_oracle_ids`` pass through to the scorer so the offline suite ranks a
        fixture pool without a lake or the Scryfall strength cache.

    Raises
    ------
    RuntimeError
        On the default (lake) path when the lake is absent — the loud
        ``collection hydrate-lake`` precondition failure inherited from Phase 3/4a,
        propagated unswallowed (never a silent empty pool).

    Notes
    -----
    This flat signature is the stable public surface; it is pure repackaging with no
    logic of its own. It groups the parameters by kind into :class:`RecommendQuery`
    (the ask), :class:`RecommendDeps` (the injectable seams), and
    :class:`RecommendData` (the pre-computed pass-throughs), then delegates to
    :func:`_recommend_core`. Defaults, laziness (nothing is constructed here — the
    lone eager ``load_assets`` stays in the core), and injected-object identity are
    all preserved, so behavior is byte-identical to calling the flat form directly.
    """
    return _recommend_core(
        deck,
        RecommendQuery(
            target=target,
            include_augment=include_augment,
            does_not_want=does_not_want,
            budget=budget,
            rank=rank,
        ),
        RecommendDeps(
            search_client=search_client,
            enrich=enrich,
            price_lookup=price_lookup,
            inventory_lookup=inventory_lookup,
            chase_lookup=chase_lookup,
            strength_fn=strength_fn,
            assets=assets,
            cfg=cfg,
            saturation=saturation,
        ),
        RecommendData(
            strength_data=strength_data,
            candidate_cards=candidate_cards,
            combos=combos,
            combo_oracle_ids=combo_oracle_ids,
        ),
    )


def recommendation_schema() -> dict:
    """The JSON schema of :class:`RecommendationResult` — the MCP output contract.

    A thin pass-through to Pydantic's ``model_json_schema()`` so the recommendation
    result is MCP-ready: this is the ``outputSchema`` an MCP tool advertises for the
    ``recommend`` surface (and the CLI exposes it via ``collection recommend --schema``).
    Emitted here, rather than re-encoded, so the schema can never drift from the
    contract (contracts §``model_json_schema()``).
    """
    return RecommendationResult.model_json_schema()
