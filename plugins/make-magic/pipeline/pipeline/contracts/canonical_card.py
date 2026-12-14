"""`CanonicalCard` — the oracle-grained, fungible card identity (the engine seam type).

The printing-agnostic reference the strategy graph, comparison, and recommend layers reason
over, keyed by `oracle_id`. It carries Scryfall-native oracle content + the raw rolled-up
otag slugs — and deliberately NOT:

- the engine's *derived* `CardAttribute`s (version-keyed cache output — `ProvisionalAttributeStore`;
  the engine keeps deriving those from the columnar card), nor
- printing presentation (art / set / collector# → the future `ScryfallCard`, issue #163).

It is a **seam** type: an edge model per ADR-0021 (Pydantic lives only at the edges; the
engine middle stays columnar). The converters below bridge the engine/lake **card-dict
vocabulary** (`cmc`, `otags`, …) and this typed model, so consumers can migrate behind a
lossless seam while the engine's hot path keeps consuming plain dicts. Deck membership
(`role`, `quantity`) is NOT a card property — it belongs to a deck entry (a later track), so
the converters neither read nor emit it.

Design: `~/.claude/plans/trippersham/make-magic/2026-12-12-card-domain-model/design.md` (#160, T1).
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class CanonicalCard(BaseModel):
    """One oracle card's identity + content, printing-agnostic. `name`-only (no `oracle_id`)
    represents an unresolved card (e.g. a pre-release not yet in the Scryfall catalog)."""

    model_config = ConfigDict(extra='forbid')

    name: str = Field(description='Card name (Scryfall `name`). The only always-known field.')
    oracle_id: str | None = Field(
        default=None,
        description='Scryfall oracle_id — the durable, printing-independent identity. None if unresolved.',
    )
    mana_value: float | None = Field(
        default=None,
        description='Converted mana cost / mana value (the card dict carries this as `cmc`). None if unresolved.',
    )
    mana_cost: str | None = Field(default=None, description='Raw mana cost string (Scryfall `mana_cost`).')
    type_line: str | None = Field(default=None, description='Full type line (Scryfall `type_line`).')
    colors: list[str] = Field(default_factory=list, description="Colors of the card's mana cost.")
    color_identity: list[str] = Field(default_factory=list, description='Color identity (Scryfall `color_identity`).')
    produced_mana: list[str] = Field(default_factory=list, description='Mana this card can produce.')
    keywords: list[str] = Field(default_factory=list, description='Scryfall structured `keywords`.')
    oracle_text: str | None = Field(default=None, description='Oracle rules text (Scryfall `oracle_text`).')
    power: str | None = Field(default=None, description='Creature power (a string — may be `*`).')
    toughness: str | None = Field(default=None, description='Creature toughness (a string — may be `*`).')
    otags: list[str] = Field(default_factory=list, description='Raw rolled-up oracle-tag slugs.')
    otag_buckets: list[str] = Field(default_factory=list, description='Crosswalked functional buckets.')


def from_card_dict(d: dict[str, Any]) -> CanonicalCard:
    """Lift an engine/lake card dict into a `CanonicalCard`.

    Maps the dict's `cmc` key to `mana_value`; tolerates a sparse dict (absent keys fall back
    to the model's defaults). Non-canonical keys (`role`, `quantity`, …) are ignored — they
    are deck-entry concerns, not card identity.

    List-valued fields (`colors`, `color_identity`, `produced_mana`, `keywords`, `otags`,
    `otag_buckets`) apply one deliberate coercion: a missing key OR an explicit `None`
    becomes `[]` (via `d.get(k) or []`). An absent list and a null list are the same empty
    list here — the model never carries a `None` list — so a producer may leave a list field
    off or null it to mean "no entries". This is the only lenient rule; every other field is
    passed through and validated strictly (a mistyped value raises `pydantic.ValidationError`).
    """
    return CanonicalCard(
        name=d['name'],
        oracle_id=d.get('oracle_id'),
        mana_value=d.get('cmc'),
        mana_cost=d.get('mana_cost'),
        type_line=d.get('type_line'),
        colors=list(d.get('colors') or []),
        color_identity=list(d.get('color_identity') or []),
        produced_mana=list(d.get('produced_mana') or []),
        keywords=list(d.get('keywords') or []),
        oracle_text=d.get('oracle_text'),
        power=d.get('power'),
        toughness=d.get('toughness'),
        otags=list(d.get('otags') or []),
        otag_buckets=list(d.get('otag_buckets') or []),
    )


def to_card_dict(card: CanonicalCard) -> dict[str, Any]:
    """Lower a `CanonicalCard` to the engine/lake card-dict vocabulary (`mana_value` → `cmc`).

    Emits only the canonical fields — deck membership (`role`, `quantity`) is added by the
    deck layer, not here.

    Every canonical key is always present: an unset scalar lowers to an explicit `None` and an
    empty list to `[]` — keys are NOT omitted. So the lowered dict is NOT absent-equivalent:
    `d.get('cmc', 0.0)` returns `None` (the key exists), not the default. A consumer that wants
    a default for a logically-unset field MUST coerce it (`d.get('cmc') or 0.0`), the pattern
    the engine's own readers (`derive_full_card_attributes` / `CardView`) already follow. The
    `from_card_dict`→`to_card_dict` round-trip is therefore lossless on a full dict and
    key-stable (always the same 14 keys) on a sparse one.
    """
    return {
        'name': card.name,
        'oracle_id': card.oracle_id,
        'cmc': card.mana_value,
        'mana_cost': card.mana_cost,
        'type_line': card.type_line,
        'colors': list(card.colors),
        'color_identity': list(card.color_identity),
        'produced_mana': list(card.produced_mana),
        'keywords': list(card.keywords),
        'oracle_text': card.oracle_text,
        'power': card.power,
        'toughness': card.toughness,
        'otags': list(card.otags),
        'otag_buckets': list(card.otag_buckets),
    }
