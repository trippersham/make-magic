# pyright: strict
"""Resolve bridge — a deck reference → a cached :class:`DeckDump`.

This is the one lake-coupled seam of the comparison package: it turns a resolvable
deck (a ``resolve()``-shaped deck dict) into the materialized comparison artifact,
going through the shared :mod:`.cache` so a deck seen before is answered without a
re-resolve. The pure diff layers (``identity_diff`` / ``execution_diff``) read the
artifact; only this module needs to resolve decks against the lake.

The lake dependencies are injected as a small :class:`LakeContext` so the engine
work (``resolve``) and the curve's card pricing read one shared lake load, and so
tests can build a context from a pinned lake.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pipeline.transforms.comparison.cache as dump_cache
from pipeline.transforms.comparison.cache import DeckDump
from pipeline.transforms.comparison.engine_surface import NormalizedEngine, NormalizedEventEntry
from pipeline.transforms.comparison.execution_diff import deck_curve
from pipeline.transforms.comparison.semantic_record import build_record
from pipeline.transforms.strategy.engine_types import FactsEngines

#: otags that mark a card as ramp (for the early-ramp curve proxy); the engine's
#: own ramp vocabulary, not a frozen card list.
_RAMP_OTAGS = frozenset({'ramp', 'mana-rock', 'mana-dork', 'land-ramp'})


class CardContractError(ValueError):
    """A deck card handed to :func:`card_attributes` violated the card-dict contract.

    Raised in place of the raw `KeyError` / `pydantic.ValidationError` that the
    :mod:`~pipeline.contracts.canonical_card` seam would otherwise leak, so the failure
    names the offending card and field in one clean line instead of a seam-internal
    traceback. It subclasses :class:`ValueError` (not :class:`~pipeline.collection.CollectionError`)
    because a malformed card is a **programming error** — no in-tree producer emits one — so the
    CLI wrapper lets it traceback as the defect it is rather than swallowing it as clean
    user-facing input.
    """


@dataclass
class LakeContext:
    """The shared lake handles the resolve bridge threads through one deck.

    Bundles the ``corpus.Lake`` (name → otags), the card-meta map (name → cmc /
    type line), the detected-combo list, and the strategy assets so ``resolve``
    and the curve share one load. Build it once per process.
    """

    lake: Any
    meta: dict[str, dict[str, Any]]
    combos: list[dict[str, Any]]
    assets: Any

    @classmethod
    def build(cls, *, cfg: Any | None = None) -> LakeContext:
        """Load the live-lake context (``corpus.Lake`` + meta + combos + assets)."""
        from pipeline.transforms.strategy import corpus, load_assets
        from pipeline.transforms.strategy.combo import load_combos_from_lake

        return cls(
            lake=corpus.Lake(),
            meta=corpus.load_card_meta(),
            combos=load_combos_from_lake(),
            assets=load_assets(cfg),
        )

    # -- lake-backed curve callables (the lake lives behind these) ---------- #

    def cmc_of(self, name: str) -> float | None:
        """A nonland card's CMC, or None to exclude it (a land).

        Lands (type line contains ``land``) are excluded from the curve. A card
        the lake cannot price — not in meta, or no CMC — counts as a CMC-0 nonland
        (it still lands in the ``0-1`` bucket and the spell count), matching the
        spike's curve so the reported numbers reproduce exactly.
        """
        from pipeline.transforms.strategy import corpus

        m = self.meta.get(corpus.normalize_name(name)) or {}
        if 'land' in (m.get('type_line_full') or '').lower():
            return None
        return float(m.get('cmc') or 0.0)

    def is_early_ramp(self, name: str) -> bool:
        """True for a ramp-tagged nonland (the turn-two speed proxy reads it with CMC≤2)."""
        _oid, _tl, slugs = self.lake.resolve(name)
        return bool(slugs and (_RAMP_OTAGS & set(slugs)))


def engine_surface_from_facts(
    facts_engines: FactsEngines,
    *,
    augmented_isolation: dict[str, Any] | None = None,
) -> NormalizedEngine:
    """Normalize ``facts['engines']`` into the layer-② / ④ engine surface.

    Reads the structure-only engine facts: ``convergent_event_components`` (the SCC
    cycles) stay from the default resolve, while the per-event engine isolation comes
    from ``engine_units`` by default, or from ``augmented_isolation`` (an
    ``identify_engines(...).raw_isolation`` dict carrying the opt-in snapshot's injected
    edges) when the caller resolved with an authored-edge snapshot. The convergent
    components are NOT recomputed under a snapshot (injection augments the elected units /
    producers, not the event-edge SCCs), so they are always the default resolve's.

    Returns ``{convergent_event_components, ranked_units, relay_hubs, commander_loop,
    forward_chains, events}``; ``events`` maps each event to its in-deck producer /
    consumer attrs (+ mass / kind) — the stable anchor layer ④ joins cards against.
    """
    eu = augmented_isolation if augmented_isolation is not None else (facts_engines.get('engine_units') or {})
    events: dict[str, NormalizedEventEntry] = {}
    for e in eu.get('engines') or []:
        events[e['event']] = {
            'producers': sorted(e.get('producers', [])),
            'consumers': sorted(e.get('consumers', [])),
            'mass': e.get('mass'),
            'kind': e.get('kind'),
        }
    return {
        'convergent_event_components': facts_engines.get('convergent_event_components') or [],
        'ranked_units': eu.get('ranked_units') or [],
        'relay_hubs': eu.get('relay_hubs') or [],
        'commander_loop': eu.get('commander_loop'),
        'forward_chains': [list(fc) for fc in (eu.get('forward_chains') or [])],
        'events': events,
    }


def card_attributes(deck: dict[str, Any], ctx: LakeContext) -> list[dict[str, Any]]:
    """Per-card derived engine attributes, oracle_id-keyed, for layer ④'s join.

    Re-homes the spike's per-card attribute derivation onto the SAME one-named-rule the
    engine uses (``derive_full_card_attributes``, ADR 0001), so the
    comparison layer and the engine never read a card's attrs differently. Keyed by
    ``oracle_id`` (never name): a card is ``{oracle_id, name, attrs, mv, type_line,
    commander}``. Does not mutate ``deck``.

    **Input contract (enforced, #166).** Each entry in ``deck['cards']`` must be a
    well-formed card dict — at minimum a string ``name``, with every present canonical field
    the right type (``cmc`` numeric, ``power``/``toughness`` strings, the list fields lists).
    A malformed card is a **programming error** (no in-tree producer emits one — the sole
    caller :func:`build_deck_dump` is fed resolved cards via
    ``resolve_reference`` → ``corpus.attach_meta``) and is surfaced as a clean
    :class:`CardContractError` naming the offending card and field, never a raw ``KeyError``
    or ``pydantic.ValidationError`` leaking the :class:`~pipeline.contracts.canonical_card`
    seam. The one deliberately lenient rule is inherited from ``from_card_dict``: a list field
    that is missing or explicitly ``None`` (e.g. ``otags: None``) coerces to ``[]``.
    """
    from pydantic import ValidationError

    from pipeline.contracts.canonical_card import from_card_dict, to_card_dict
    from pipeline.transforms.strategy.derive_card_attributes import derive_full_card_attributes

    out: list[dict[str, Any]] = []
    for i, raw in enumerate(deck.get('cards', [])):
        # Enforce the contract deliberately: validate per card and translate the seam's raw
        # rejection into a clean, named domain error (the missing-`name` KeyError is caught
        # before `from_card_dict` ever dereferences `d['name']`).
        if not isinstance(raw, dict) or 'name' not in raw:
            raise CardContractError(
                f"card_attributes: card at index {i} is missing the required 'name' "
                f'(each deck card must be a well-formed card dict): {raw!r}'
            )
        c = cast(dict[str, Any], raw)
        try:
            card = from_card_dict(c)
        except ValidationError as exc:
            detail = '; '.join(f'{".".join(str(p) for p in e["loc"])}: {e["msg"]}' for e in exc.errors())
            raise CardContractError(
                f'card_attributes: card {c["name"]!r} is not a well-formed card dict ({detail})'
            ) from exc
        # Attr derivation stays on the engine's dict vocabulary (decision A — the engine
        # middle is columnar): lower the typed card back to a dict. The round-trip preserves
        # every field the derivation reads, so the attrs are byte-identical. `role` is deck
        # membership (not a CanonicalCard field), so it is read from the raw card.
        attrs = derive_full_card_attributes(to_card_dict(card), ctx.assets)
        out.append(
            {
                'oracle_id': card.oracle_id,
                'name': card.name,
                'attrs': sorted(attrs),
                'mv': float(card.mana_value or 0.0),
                'type_line': card.type_line or '',
                'commander': c.get('role') == 'commander',
            }
        )
    return out


def build_deck_dump(
    deck: dict[str, Any],
    rec: dict[str, Any],
    ctx: LakeContext,
    *,
    engine_report: Any | None = None,
) -> DeckDump:
    """Assemble a :class:`DeckDump` from a deck + its ``resolve()`` record. Pure-ish.

    Reads ``semantic_record.build_record`` (the shared artifact), the ``degree_axes``
    / ``power_profile`` facts, the identity gap, the lake-computed curve, the normalized
    engine surface, and the oracle_id-keyed card attributes. When ``engine_report`` is
    given (the opt-in snapshot path — an ``identify_engines(...)`` result), its injected
    edges augment the engine surface's elected units; otherwise the default resolve's
    engine facts are used verbatim. Does not mutate ``deck`` or ``rec``.
    """
    sd = build_record(deck, rec)
    curve = deck_curve(sd['pool'], cmc_of=ctx.cmc_of, is_early_ramp=ctx.is_early_ramp)
    facts = rec.get('facts', {})
    augmented = engine_report.raw_isolation if engine_report is not None else None
    engine = engine_surface_from_facts(facts.get('engines', {}), augmented_isolation=augmented)
    # Win-combo surface: a small, serializable projection of the WIN combos from the
    # resolve record (populated only when resolve() ran WITH the lake combos — ctx.combos).
    core_combos = [
        {'label': c.get('label'), 'win_kind': c.get('win_kind'), 'requires': list(c.get('requires', []))}
        for c in facts.get('core_combos', [])
        if c.get('win')
    ]
    return DeckDump(
        semantic_dump=sd,
        degree_axes=facts.get('degree_axes', {}),
        power_profile=facts.get('power_profile', {}),
        curve=curve,
        engine=engine,
        card_attributes=card_attributes(deck, ctx),
        identity_gap=rec.get('archetype_identity_gap'),
        n_win_combos=int(rec.get('n_win_combos', 0) or 0),
        core_combos=core_combos,
    )


def resolve_deck_dump(
    deck: dict[str, Any],
    ctx: LakeContext,
    *,
    edges_snapshot: Path | str | None = None,
) -> DeckDump:
    """Resolve a deck and build its :class:`DeckDump` (no cache). Runs the engine.

    ``edges_snapshot`` is the comparison-owned, **opt-in** authored-edge path: a frozen
    machine-vocab snapshot (``machine_vocab.load_frozen_snapshot``) whose edges are
    injected via ``identify_engines`` so the engine surface shows the extra edges (e.g.
    Wakanda's ``artifact-cast-mv4 → counter-placed`` cast lean). ``resolve()`` itself is
    ALWAYS the default (no snapshot) call — the snapshot only augments the read-side
    engine isolation, never the live store and never the default resolve output.
    """
    from pipeline.transforms.strategy.resolve import resolve

    rec = resolve(deck, ctx.combos, assets=ctx.assets)
    engine_report = None
    if edges_snapshot is not None:
        from pipeline.transforms.strategy.engine_report import identify_engines
        from pipeline.transforms.strategy.machine_vocab import load_frozen_snapshot

        store = load_frozen_snapshot(Path(edges_snapshot))
        engine_report = identify_engines(deck, store=store, combos=ctx.combos)
    return build_deck_dump(deck, rec, ctx, engine_report=engine_report)


def _dump_evidence(deck: dict[str, Any], ctx: LakeContext) -> dict[str, Any]:
    """Capture the live inputs to a dump without running resolve or the win walk."""
    # The curve reads the live lake independently of the deck's attached metadata.
    pool = sorted((c['name'], c.get('oracle_id')) for c in deck['cards'])
    curve = deck_curve(pool, cmc_of=ctx.cmc_of, is_early_ramp=ctx.is_early_ramp)
    combos = dump_cache.combo_evidence(pool, ctx.combos)
    cfg = ctx.assets.cfg.model_dump(mode='json')
    cfg['combo_conf'] = sorted(cfg['combo_conf'])
    # Hydration can change event membership while leaving the deck and settings intact.
    return {'curve': curve, 'combos': combos, 'config': cfg, 'events': ctx.assets.events}


def cached_deck_dump(
    deck: dict[str, Any],
    ctx: LakeContext,
    *,
    slug: str | None = None,
    store_dir: Path | str | None = None,
    edges_snapshot: Path | str | None = None,
) -> tuple[DeckDump, bool]:
    """Return ``(dump, cache_hit)`` for a deck, resolving + persisting only on a miss.

    A fresh cached dump (same deck input + :data:`~.cache.DUMP_CACHE_VERSION`) is
    returned WITHOUT a re-resolve (``cache_hit=True``). On a miss the deck is
    resolved, its dump built + persisted, and returned (``cache_hit=False``).

    The opt-in ``edges_snapshot`` path **bypasses the shared cache entirely**: it always
    resolves fresh and never reads or writes the durable dump store, so loading a snapshot
    can neither be served a non-snapshot cache hit nor pollute the default cache (keeping
    the default path byte-identical and the live store untouched). Its ``cache_hit`` is
    always ``False``.
    """
    if edges_snapshot is not None:
        return resolve_deck_dump(deck, ctx, edges_snapshot=edges_snapshot), False
    deck_slug = slug or str(deck.get('name') or 'deck')
    evidence = _dump_evidence(deck, ctx)
    key = dump_cache.dump_input_hash(deck, evidence=evidence)
    cache = dump_cache.load_cache(store_dir)
    hit = cache.fresh_dump(deck_slug, key)
    if hit is not None:
        return hit, True
    dump = resolve_deck_dump(deck, ctx)
    record = dump_cache.make_record(deck_slug, deck_slug, deck, dump, evidence=evidence)
    dump_cache.persist(record, store_dir)
    return dump, False


# --------------------------------------------------------------------------- #
# Deck-reference → resolve-input deck dict (the CLI's deck resolution).
# --------------------------------------------------------------------------- #


def deck_from_cards(
    name: str,
    entries: list[tuple[str, bool]],
    ctx: LakeContext,
    *,
    bracket: int = 3,
    bundle: str = 'owned',
    source: str = 'owned',
) -> dict[str, Any]:
    """Build a ``resolve()``-shaped deck dict from ``(card_name, is_commander)`` entries.

    Resolves each card's otags / type line through the lake and attaches the
    engine-required meta (cmc / oracle text), the same shape the gauntlet builder
    produces. Unresolved names (unreleased / spoiler cards) are recorded, not dropped.
    """
    from pipeline.transforms.strategy import corpus

    cards: list[dict[str, Any]] = []
    unresolved: list[str] = []
    for cn, is_cmd in entries:
        oid, tl, slugs = ctx.lake.resolve(cn)
        if oid is None:
            unresolved.append(cn)
            tl, slugs = '', set[str]()
        cards.append(
            {
                'name': cn,
                'type_line': tl or '',
                'otags': sorted(slugs) if slugs else [],
                'role': 'commander' if is_cmd else None,
            }
        )
    deck = {
        'name': name,
        'cards': cards,
        'bracket': bracket,
        'bundle': bundle,
        'commander_hint': None,
        'unresolved': unresolved,
        'source': source,
    }
    return corpus.attach_meta(deck, ctx.meta)


def _gauntlet_match(ref: str, ctx: LakeContext) -> dict[str, Any] | None:
    """Resolve a gauntlet/precon deck by ``.dck`` stem (or ``bundle::stem``), else None."""
    from pipeline.transforms.strategy import corpus

    want = ref.strip().lower()
    bundle_filter: str | None = None
    if '::' in want:
        bundle_filter, want = (part.strip() for part in want.split('::', 1))
    for info in corpus.gauntlet_decks():
        if bundle_filter is not None and info.get('bundle') != bundle_filter:
            continue
        stem = info['path'].stem.lower()
        if stem == want or stem.replace('_', ' ') == want:
            deck = corpus.build_deck_from_dck(info, ctx.lake)
            return corpus.attach_meta(deck, ctx.meta)
    return None


def resolve_reference(ref: str, ctx: LakeContext) -> dict[str, Any]:
    """Resolve a deck reference to a ``resolve()``-shaped deck dict.

    Tries, in order: a gauntlet/precon ``.dck`` (by stem or ``bundle::stem``), then
    the local decks store (by name, like ``factsheet``/``crispi``).

    Discriminates the store read's failure modes STRUCTURALLY — by exception type, not by
    string-matching a message (I12). ``DeckAccess.read_deck`` translates a genuine absence
    into a ``DecksError`` before this bridge ever sees a ``FileNotFoundError``, so the four
    cases are told apart like this:

    - :class:`~pipeline.decks.store.AmbiguousDeckError` (a name / ``--id`` prefix resolving
      to more than one deck) propagates unchanged — it carries the copy-paste ``--id``
      candidate list, the user's actionable remedy, and ``main()`` prints it verbatim.
    - :class:`~pipeline.decks.store.DecksError` (now = a genuine absence, a dead binding, or
      a cross-backend binding — the deck cannot be served) becomes a clean
      :class:`~pipeline.collection.CollectionError` naming the supported reference forms.
    - A known **operational** read failure (malformed hand-edited YAML, a DuckDB lock, an
      Airtable network fault) becomes a clean one-line ``CollectionError`` — not a raw
      traceback and not the misleading "not a deck" message.
    - Any other exception (a programming fault — ``KeyError`` / ``AttributeError`` / a
      ``pydantic`` ``ValidationError``) escapes as itself, so a real bug stays visible
      instead of masquerading as "not a deck". ``main()`` tracebacks it.
    """
    gauntlet = _gauntlet_match(ref, ctx)
    if gauntlet is not None:
        return gauntlet

    import duckdb
    import httpx
    import yaml

    from pipeline.collection import CollectionError, get_store
    from pipeline.decks.access import deck_access
    from pipeline.decks.store import AmbiguousDeckError, DecksError

    try:
        model = deck_access(get_store()).read_deck(ref)
    except AmbiguousDeckError:
        # Keep the store's actionable --id candidate list; flattening it to "not a deck"
        # would strip the one remedy the user can act on.
        raise
    except DecksError as exc:
        # Genuine absence / dead binding / cross-backend binding: the deck cannot be
        # served. Name the supported reference forms so the user learns a valid shape.
        raise CollectionError(
            f'compare: could not resolve deck reference {ref!r} — not a gauntlet/precon '
            'deck (by .dck stem or bundle::stem) nor a deck in the local store.'
        ) from exc
    except (yaml.YAMLError, duckdb.Error, httpx.HTTPError) as exc:
        # An operational read failure is neither a missing deck nor a bug in our code:
        # surface a one-line read failure, not a traceback and not "not a deck".
        raise CollectionError(f'compare: failed to read deck {ref!r}: {exc}') from exc
    entries: list[tuple[str, bool]] = []
    for card in model.cards:
        is_cmd = (card.role or '').lower() == 'commander'
        entries.extend((card.name, is_cmd) for _ in range(max(1, card.quantity)))
    bracket = getattr(model, 'bracket', None) or 3
    return deck_from_cards(model.name, entries, ctx, bracket=bracket, bundle='local', source='local')
