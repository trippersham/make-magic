# pyright: strict
"""Per-card strength — the two entry points the card-recommendation sibling calls.

Ranking / strength is OWNED here (the recommendation side generates candidates; this
side evaluates them — co-development-plan). Two public entry points, both returning the
shared typed contracts from :mod:`.contracts`:

* :func:`strength` — scores an EXTERNAL candidate pool for a role and returns
  ``dict[oracle_id, StrengthRecord]``. Axis B (deck-agnostic) is the backbone here:
  the ``edhrec_rank`` popularity signal (from the Scryfall cache — missing ⇒ UNKNOWN,
  never weak), the promote-only ``game_changer`` / ``combo`` flags, and the popularity-free
  ``value_density`` corrective (role-scoped to the anchor event's producer family). Axis A
  (deck-relative) carries a light structural-fit signal; the heavy engine-participation
  delta is the separate :func:`marginal_participation` call.
* :func:`marginal_participation` — the engine-participation delta of adding ONE prospective
  card. It injects the candidate's attributes by adding it to the deck and **re-electing
  through the real engine** (``identify_engines`` → ``elect_engine_units_with_relay``),
  reading the before/after isolation rather than duplicating the graph walk (design §6 /
  co-development-plan request 2). The deferred combo-certified ``combo_event_edges`` seam
  stays ``None`` (families are #90), exactly as the shipped engine passes it.

**Offline + deterministic.** Neither entry point hits the network: axis B reads the
Scryfall cache populated by :mod:`.strength_fetch` (authoring-time), and the engine reads
the lake / bundled assets. All identity joins are by **oracle_id**, never name.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from pipeline.transforms.comparison.contracts import (
    MarginalParticipation,
    StrengthAgnostic,
    StrengthRecord,
    StrengthRelative,
)
from pipeline.transforms.comparison.execution_diff import unpack_pool_entry
from pipeline.transforms.comparison.strength_fetch import StrengthData, load_cache, strength_cache_path
from pipeline.transforms.comparison.value_density import value_density

if TYPE_CHECKING:
    from pipeline.transforms.strategy.assets import StrategyAssets
    from pipeline.transforms.strategy.corpus import Lake
    from pipeline.transforms.strategy.machine_vocab import ProvisionalAttributeStore

# --------------------------------------------------------------------------- #
# Candidate / deck resolution helpers.
# --------------------------------------------------------------------------- #


def _mv(x: Any) -> float:
    """Coerce a mana value to a finite non-negative float; missing / non-finite ⇒ 0.0.

    ``float(x or 0.0)`` is NOT enough: ``NaN`` is truthy, so it escapes the ``or`` guard and
    launders downstream (``value_density`` ⇒ NaN ⇒ the ``null`` "not computed" sentinel). A
    non-numeric, ``None``, ``NaN`` or ``inf`` MV is read as missing (0), never as a real cost.
    """
    try:
        v = float(x)
    except (TypeError, ValueError):
        return 0.0
    return v if math.isfinite(v) else 0.0


def _derive_attrs(otags: list[str], assets: StrategyAssets, card: dict[str, Any] | None = None) -> set[str]:
    """otag closure → engine attribute set (the one-named derivation the engine uses)."""
    from pipeline.transforms.strategy.distill_strategies import synth_attrs_for
    from pipeline.transforms.strategy.strategy_graph import derive_card_attributes

    closure = {t.lower() for t in otags}
    attrs = set(derive_card_attributes(closure, assets))
    if card is not None:
        attrs |= set(synth_attrs_for(card, assets.synth_predicates))
    return attrs


def _candidate_card(
    oracle_id: str,
    *,
    card: dict[str, Any] | None,
    lake: Lake | None,
    meta_by_oid: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a deck-card dict for a candidate oracle_id (injected ``card`` wins).

    Lake path: attrs/type_line from the lake's oracle_id index; ``name``/``cmc`` from
    ``meta_by_oid`` (an oracle_id → card-meta map, so value-density's MV denominator is real).
    ``oracle_text``/``keywords`` are copied from ``meta`` too (#139): without them
    ``_derive_attrs(card=card)`` cannot synthesise the text-/keyword-derived attributes (e.g.
    ``monarch-maker`` from "You become the monarch."), zeroing axis-A fit on the lake path.
    """
    if card is not None:
        return {**card, 'oracle_id': oracle_id, 'role': None}
    # Reached only on the lake path, where the caller (strength / marginal_participation)
    # has already resolved a real lake — a card absent from the injected pool needs it. A
    # guard (not an assert: survives ``python -O`` and names the invariant) narrows the type.
    if lake is None:
        raise ValueError('_candidate_card lake path requires a resolved lake')
    slugs = sorted(lake.oid2slugs.get(oracle_id, set()))
    type_line = lake.oid2type.get(oracle_id, '')
    meta = (meta_by_oid or {}).get(oracle_id, {})
    return {
        'name': meta.get('name', oracle_id),
        'otags': slugs,
        'type_line': type_line or meta.get('type_line_full', ''),
        'cmc': _mv(meta.get('cmc')),
        'oracle_text': meta.get('oracle_text', ''),
        'keywords': list(meta.get('keywords', [])),
        'oracle_id': oracle_id,
        'role': None,
    }


def _as_deck(deck_or_dump: dict[str, Any], *, lake: Lake | None = None) -> dict[str, Any]:
    """Accept a deck dict (has ``cards``) or a semantic dump (has ``pool``)."""
    if 'cards' in deck_or_dump:
        return deck_or_dump
    pool = deck_or_dump.get('pool')
    if pool is None:
        raise ValueError("deck_or_dump must carry 'cards' (a deck) or 'pool' (a semantic dump)")
    if lake is None:
        from pipeline.transforms.strategy import corpus

        lake = corpus.Lake()
    cards: list[dict[str, Any]] = []
    for entry in pool:
        name, oid = unpack_pool_entry(entry)
        slugs = sorted(lake.oid2slugs.get(str(oid), set())) if oid else []
        cards.append(
            {'name': name, 'otags': slugs, 'type_line': lake.oid2type.get(str(oid), ''), 'oracle_id': oid, 'role': None}
        )
    return {'cards': cards}


def _commander_attrs_derived(deck: dict[str, Any], assets: StrategyAssets) -> set[str]:
    """Command-zone attributes DERIVED (otag closure + synth), the same engine derivation.

    Commander coupling must compare DERIVED candidate attrs against DERIVED commander attrs
    — raw otags would false-negative (``lifegain-matters`` derives to ``lifegain``, so a raw
    overlap misses a real coupling). This mirrors :func:`_derive_attrs` on each commander.
    """
    out: set[str] = set()
    for c in deck['cards']:
        if c.get('role') == 'commander':
            out |= _derive_attrs(c.get('otags', []), assets, card=c)
    return out


def _role_attrs(anchor_event: str | None, assets: StrategyAssets) -> set[str] | None:
    """The producer-and-consumer family of ``anchor_event`` — the role scope for value-density.

    ``None`` (no anchor) ⇒ a whole-card density (global). The family is the engine's own
    catalog — the event's ``produced_by`` (makers) UNION its ``triggers`` (the payoff /
    consumer otags), so the role scope is never a hand-list and is never half-blind to the
    consumer side. ``triggers`` is the schema's consumer field (ADR 0012 freezes the event
    node to ``{rule, produced_by, triggers, abbrev}``; 33/33 events carry it, and the engine
    reads it as the consumer family in ``relay.py`` / ``engine_hydration.py``). The dead
    ``consumed_by`` key this once read (#141) exists on zero events, so every event-scoped
    reading silently dropped the consumer side.

    An unknown / typo ``anchor_event`` is a loud ``ValueError`` — NOT a silent fall-back to a
    whole-card reading, which would invert the ranking (a 7-attr kitchen-sink card beats a
    focused draw card). The catalog is validated against the engine's own event set.
    """
    if anchor_event is None:
        return None
    if anchor_event not in assets.events:
        raise ValueError(
            f'unknown anchor_event {anchor_event!r}: not in the event catalog '
            '(pass None for a whole-card reading, or a valid event name)'
        )
    ev = assets.events[anchor_event]
    return set(ev.get('produced_by', [])) | set(ev.get('triggers', []))


# --------------------------------------------------------------------------- #
# Entry point 1 — strength(): score an external candidate pool for a role.
# --------------------------------------------------------------------------- #


def strength(
    deck_or_dump: dict[str, Any],
    candidate_oracle_ids: list[str],
    *,
    anchor_event: str | None = None,
    role_attrs: set[str] | None = None,
    strength_data: dict[str, StrengthData] | None = None,
    cache_path: str | None = None,
    combo_oracle_ids: set[str] | None = None,
    candidate_cards: dict[str, dict[str, Any]] | None = None,
    assets: StrategyAssets | None = None,
    lake: Lake | None = None,
    value_table: dict[str, Any] | None = None,
) -> dict[str, StrengthRecord]:
    """Rank an external candidate pool for a role; returns ``{oracle_id: StrengthRecord}``.

    Parameters
    ----------
    deck_or_dump
        The deck the candidates are evaluated *against* (for the commander coupling /
        role context of axis A). A deck dict (``cards``) or a semantic dump (``pool``).
    candidate_oracle_ids
        oracle_ids of cards NOT in the deck — the pool to rank.
    anchor_event
        The event/role to scope to (e.g. ``'draw-a-card'``). Scopes value-density to that
        event's producer family and axis-A fit to that role. ``None`` ⇒ whole-card reading.
    role_attrs
        A caller-supplied attribute family that IS the scope directly (bypassing the
        anchor-event producer derivation) — for a non-event target (a Strategy or a
        CardAttribute) that has no anchor in the 33-event catalog. The caller OWNS the
        family. Mutually exclusive with ``anchor_event`` (both ⇒ ``ValueError``). When
        given, value-density and axis-A fit scope to it, and the record's ``anchor_event``
        stays ``None`` (role_attrs carries no event name). ``None`` on both ⇒ whole-card.
    strength_data
        Pre-loaded ``{oracle_id: StrengthData}`` (edhrec_rank / game_changer / price). If
        ``None``, read from the Scryfall cache at ``cache_path`` (default XDG location).
        A candidate absent from this map is rank-blind ⇒ UNKNOWN, not weak.
    combo_oracle_ids
        oracle_ids that participate in a known combo (promote-only flag). Default empty.
    candidate_cards
        Optional ``{oracle_id: card_dict}`` to resolve candidates without a lake (tests /
        injected pools). Otherwise the lake resolves attrs/MV by oracle_id.
    """
    if anchor_event is not None and role_attrs is not None:
        raise ValueError('anchor_event and role_attrs are mutually exclusive — pass at most one scope')
    if assets is None:
        from pipeline.transforms.strategy.assets import load_assets

        assets = load_assets()
    if strength_data is None:
        strength_data = load_cache(cache_path or strength_cache_path())
    combo_oracle_ids = combo_oracle_ids or set()
    candidate_cards = candidate_cards or {}

    meta_by_oid: dict[str, dict[str, Any]] = {}
    if not all(oid in candidate_cards for oid in candidate_oracle_ids):
        from pipeline.transforms.strategy import corpus

        if lake is None:
            lake = corpus.Lake()
        # oracle_id -> card meta (name/cmc), so the lake path has a real MV denominator.
        # Thread the SAME lake's root (#164): a caller injecting lake=Lake(root=custom) must
        # read meta from that lake, not the default XDG location (a wrong lake, or a DuckDB IO
        # error when the default lake is absent).
        for m in corpus.load_card_meta(root=lake.root).values():
            moid = m.get('oracle_id')
            if moid:
                meta_by_oid.setdefault(str(moid), m)

    deck = _as_deck(deck_or_dump, lake=lake)
    # Commander coupling compares DERIVED candidate attrs against DERIVED commander attrs
    # (not raw otags): a candidate deriving to `lifegain` must couple to a commander whose
    # raw otag `lifegain-matters` also derives to `lifegain`. Raw-vs-derived here silently
    # dropped couplings through the commander's synth-only attrs (edge-roles, burn). This
    # mirrors `marginal_participation`, keeping both entry points consistent.
    cmd_attrs = _commander_attrs_derived(deck, assets)
    # The effective role scope: a caller-supplied `role_attrs` IS the scope directly (a
    # non-event Strategy/CardAttribute target); otherwise derive it from the anchor event.
    effective_role = role_attrs if role_attrs is not None else _role_attrs(anchor_event, assets)

    out: dict[str, StrengthRecord] = {}
    for oid in candidate_oracle_ids:
        card = _candidate_card(oid, card=candidate_cards.get(oid), lake=lake, meta_by_oid=meta_by_oid)
        attrs = _derive_attrs(card.get('otags', []), assets, card=card)
        mv = _mv(card.get('cmc', card.get('mv')))

        sd = strength_data.get(oid, StrengthData())
        vd = value_density(attrs, mv, role_attrs=effective_role, table=value_table)

        # Axis A — a LIGHT deck-relative structural-fit signal (the heavy engine delta is
        # marginal_participation). Non-negative: role-family overlap + commander coupling.
        fit_overlap = float(len(attrs & effective_role)) if effective_role else 0.0
        commander_coupled = bool(attrs & cmd_attrs)
        engine_participation = fit_overlap + (1.0 if commander_coupled else 0.0)

        rank_known = sd.edhrec_rank is not None
        out[oid] = StrengthRecord(
            strength_relative=StrengthRelative(
                anchor_event=anchor_event,
                engine_participation=engine_participation,
                edhrec_synergy=None,  # commander-conditioned EDHREC synergy is not available offline
            ),
            strength_agnostic=StrengthAgnostic(
                edhrec_rank=sd.edhrec_rank,
                game_changer=sd.game_changer,
                combo=oid in combo_oracle_ids,
                value_density=round(vd, 4),
            ),
            confidence='medium' if rank_known else 'low',
        )
    return out


# --------------------------------------------------------------------------- #
# Entry point 2 — marginal_participation(): engine delta of a prospective add.
# --------------------------------------------------------------------------- #


def _iso(
    deck: dict[str, Any], *, store: ProvisionalAttributeStore, combos: list[dict[str, Any]] | None
) -> dict[str, Any]:
    """Run the real engine and return its isolation dict (reused, never re-walked)."""
    from pipeline.transforms.strategy.engine_report import identify_engines

    return identify_engines(deck, store=store, combos=combos).raw_isolation


def _members_by_event(iso: dict[str, Any]) -> dict[str, set[str]]:
    return {e['event']: set(e.get('producers', [])) | set(e.get('consumers', [])) for e in iso.get('engines', [])}


def _role_mass(
    iso: dict[str, Any], cand_attrs: set[str], anchor_event: str | None, role_attrs: set[str] | None = None
) -> float:
    """Total elected mass attributable to the role.

    Three scopes, in precedence order: a caller-supplied ``role_attrs`` family (units whose
    member attrs intersect the supplied family — the #138 non-event scope), else the
    ``anchor_event`` (units for that single event), else whole-deck (units whose member
    attrs the candidate itself touches)."""
    units = iso.get('ranked_units', [])
    if role_attrs is not None:
        mem = _members_by_event(iso)
        return float(sum(u['mass'] for u in units if mem.get(u['event'], set()) & role_attrs))
    if anchor_event is not None:
        return float(sum(u['mass'] for u in units if u['event'] == anchor_event))
    mem = _members_by_event(iso)
    return float(sum(u['mass'] for u in units if mem.get(u['event'], set()) & cand_attrs))


def _closes(iso: dict[str, Any]) -> bool:
    cl = iso.get('commander_loop')
    return bool(cl and cl.get('closes'))


def _recursive_anchor(iso: dict[str, Any], anchor_event: str | None) -> bool:
    return any(
        u.get('recursive') and (anchor_event is None or u['event'] == anchor_event) for u in iso.get('ranked_units', [])
    )


def marginal_participation(
    deck_or_dump: dict[str, Any],
    candidate_oracle_id: str,
    *,
    anchor_event: str | None = None,
    role_attrs: set[str] | None = None,
    candidate_card: dict[str, Any] | None = None,
    store: ProvisionalAttributeStore | None = None,
    combos: list[dict[str, Any]] | None = None,
    lake: Lake | None = None,
    assets: StrategyAssets | None = None,
) -> MarginalParticipation:
    """Engine-participation delta of adding ``candidate_oracle_id`` to the deck.

    Injects the candidate's attributes by appending it to the deck and **re-electing
    through the real engine** (``identify_engines`` runs ``elect_engine_units_with_relay``),
    then diffs the before/after isolation. No duplicated graph walk; the deferred
    ``combo_event_edges`` event→event seam stays ``None`` (families are #90).

    ``store`` defaults to an EMPTY provisional store (the committed base engine, matching
    ``resolve()``), so the delta is deterministic and independent of any machine_vocab on
    disk. Pass ``candidate_card`` (a card dict with ``otags``) to resolve without a lake.

    ``role_attrs`` is the caller-supplied attribute-family scope for a non-event target (a
    Strategy or CardAttribute with no anchor in the 33-event catalog): the role mass then
    sums the units whose member attrs intersect the supplied family (the caller OWNS it).
    Mutually exclusive with ``anchor_event`` (both ⇒ ``ValueError``); ``anchor_event`` stays
    ``None`` on the record when role_attrs-scoped (role_attrs carries no event name).
    """
    if anchor_event is not None and role_attrs is not None:
        raise ValueError('anchor_event and role_attrs are mutually exclusive — pass at most one scope')
    if store is None:
        from pipeline.transforms.strategy.machine_vocab import empty_store

        store = empty_store()
    if candidate_card is None and lake is None:
        from pipeline.transforms.strategy import corpus

        lake = corpus.Lake()
    if assets is None:
        from pipeline.transforms.strategy.assets import load_assets

        assets = load_assets()

    deck = _as_deck(deck_or_dump, lake=lake)

    # R-B — idempotence: a card already in the deck adds nothing (Commander is singleton).
    # Re-electing with it duplicated would double-count its attrs for a bogus positive delta,
    # so short-circuit to an all-zero / all-False reading (the anchor echo is still honoured).
    deck_oids = {c.get('oracle_id') for c in deck['cards'] if c.get('oracle_id')}
    if candidate_oracle_id in deck_oids:
        return MarginalParticipation(anchor_event=anchor_event)

    # Lake path (#139 / #161): recover cmc AND oracle_text/keywords for a lake-only
    # candidate, so its text-/keyword-derived synth attrs survive into the delta — without
    # meta_by_oid the lake fallback zeroes them, understating delta_support/commander_coupled
    # (mirrors strength()'s meta_by_oid build). The ``name`` rides along too, so the lake
    # fallback in ``_candidate_card`` recovers the real name instead of the oracle_id — inert
    # on this delta path (no consumer reads it here), but now actually present (#164: the
    # SELECTed name was being dropped from the meta rec, so the "recovers name" fallback was a
    # no-op). The same ``root`` as the resolved lake is threaded so a custom-root caller reads
    # that lake's meta, not the default XDG location.
    meta_by_oid: dict[str, dict[str, Any]] = {}
    if candidate_card is None:
        from pipeline.transforms.strategy import corpus

        # lake is resolved above whenever candidate_card is None; the ``is not None`` narrows
        # for the type-checker and falls back to the default lake root if it somehow isn't.
        meta_root = lake.root if lake is not None else None
        for m in corpus.load_card_meta(root=meta_root).values():
            moid = m.get('oracle_id')
            if moid:
                meta_by_oid.setdefault(str(moid), m)
    cand = _candidate_card(candidate_oracle_id, card=candidate_card, lake=lake, meta_by_oid=meta_by_oid)
    # R-ROOT — compare DERIVED candidate attrs against DERIVED engine objects (relay hubs,
    # per-event producer/consumer families, commander attrs are ALL derived). Raw otags
    # false-negative commander coupling, under-count anchorless role mass, and can never
    # match a derived relay-hub name. This is the derivation strength() already uses.
    cand_attrs = _derive_attrs(cand.get('otags', []), assets, card=cand)
    cmd_attrs = _commander_attrs_derived(deck, assets)

    before = _iso(deck, store=store, combos=combos)
    after_deck = {**deck, 'cards': [*deck['cards'], cand]}
    after = _iso(after_deck, store=store, combos=combos)

    before_payoffs = {a for u in before.get('ranked_units', []) for a in u.get('payoff_archetypes', [])}
    after_payoffs = {a for u in after.get('ranked_units', []) for a in u.get('payoff_archetypes', [])}

    closes_loop = (_closes(after) and not _closes(before)) or (
        _recursive_anchor(after, anchor_event) and not _recursive_anchor(before, anchor_event)
    )

    return MarginalParticipation(
        anchor_event=anchor_event,
        delta_support=round(
            _role_mass(after, cand_attrs, anchor_event, role_attrs)
            - _role_mass(before, cand_attrs, anchor_event, role_attrs),
            3,
        ),
        delta_connectivity=float(len(after.get('forward_chains', [])) - len(before.get('forward_chains', []))),
        closes_loop=closes_loop,
        adds_payoff_axis=bool(after_payoffs - before_payoffs),
        becomes_relay=bool((set(after.get('relay_hubs', [])) - set(before.get('relay_hubs', []))) & cand_attrs),
        commander_coupled=bool(cand_attrs & cmd_attrs),
    )
