"""I12 — resolve_reference error discrimination (#145), driven through the REAL ``DeckAccess``.

The contract ``resolve_reference`` must honor after the gauntlet miss, distinguished
STRUCTURALLY (by exception type), not by string-matching a message:

- **absent** reference → a clean ``CollectionError`` naming the supported reference
  forms (so ``main()`` prints a one-liner, and the user learns what a valid reference
  looks like);
- **ambiguous** name → the store's ``AmbiguousDeckError`` propagates unchanged, so the
  actionable ``--id`` candidate list survives instead of being flattened into "not a
  deck";
- **operational** failure (a malformed-YAML read, a DuckDB lock, an Airtable network
  error) → a clean ``CollectionError`` one-liner naming the read failure — NOT a raw
  traceback and NOT the misleading "not a deck" message;
- **programming fault** (a real bug, e.g. ``KeyError``) → escapes as itself, so the
  defect stays visible rather than masquerading as "not a deck".

Every case drives the **real** ``DeckAccess.read_deck`` translation — the prior stub
replaced ``DeckAccess`` itself with a double that raised ``FileNotFoundError``, which the
real ``DeckAccess`` never surfaces for an absent deck (it translates that to a
``DecksError`` inside ``_read_source_for_name``), so the stub passed over the defect.
Here a real ``DeckAccess`` runs over a real ``DecksStore`` with either a real
``LocalYamlStore`` source (absent / malformed-YAML) or a minimal source driver whose
``get_deck`` raises the injected error (so ``_read_source_for_name`` actually runs).
``main()`` already exits cleanly on ``CollectionError`` / ``DecksError`` and tracebacks
genuine bugs, so discriminating here is what reaches the user.
"""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar, NoReturn

import pytest
import yaml

import pipeline.collection as collection_mod
import pipeline.decks.access as access_mod
from pipeline.collection import CollectionError
from pipeline.collection.adapters.local_yaml import LocalYamlStore
from pipeline.contracts import Card, Deck, DeckCard
from pipeline.decks import DecksStore
from pipeline.decks.access import DeckAccess
from pipeline.decks.store import AmbiguousDeckError
from pipeline.transforms.comparison.deck_semantics import resolve_reference


class _CanonResolver:
    """A real canonicalizing resolver — never stubbed to identity (the load-bearing hazard)."""

    _CANON: ClassVar[dict[str, str]] = {
        'krenko, mob boss': 'Krenko, Mob Boss',
        'mountain': 'Mountain',
    }

    def _canonical(self, name: str) -> str:
        key = ' '.join(name.split()).casefold()
        return self._CANON.get(key, ' '.join(name.split()))

    def get_card(self, name: str) -> Card | None:
        canonical = self._canonical(name)
        return Card(name=canonical, oracle_id=f'oid-{canonical}', mana_cost='{1}{R}')


class _RaisingDriver:
    """A minimal source driver whose ``get_deck`` raises the injected error.

    Shaped like the ``CollectionStore`` surface ``DeckAccess`` touches on a first-pull
    read of a name with no local row: ``backend_name`` + ``get_deck``. It lets a test
    inject an operational error (a DuckDB lock, an Airtable network fault) or a
    programming fault at the one point ``_read_source_for_name`` reads the source, so the
    REAL translation runs over it.
    """

    backend_name = 'local'

    def __init__(self, exc: Exception) -> None:
        self._exc = exc

    def get_deck(self, name: str) -> NoReturn:  # name is part of the CollectionStore surface.
        _ = name
        raise self._exc


def _commander_deck(name: str, *, uuid: str) -> Deck:
    cards = [DeckCard(name='krenko, mob boss', quantity=1, role='commander'), DeckCard(name='mountain', quantity=10)]
    for i in range(89):
        cards.append(DeckCard(name=f'Goblin {i}', quantity=1))
    deck = Deck(name=name, format='commander', strategy='go wide', cards=cards)
    return deck.model_copy(update={'uuid': uuid})


@pytest.fixture()
def _data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the default ``DecksStore`` at a tmp data dir; no backend/key leakage."""
    from pipeline import store

    root = tmp_path / 'data'
    monkeypatch.setenv(store.ENV_DATA_DIR, str(root))
    monkeypatch.delenv('MAKE_MAGIC_BACKEND', raising=False)
    monkeypatch.delenv('AIRTABLE_API_KEY', raising=False)
    monkeypatch.setattr(
        'pipeline.transforms.comparison.deck_semantics._gauntlet_match',
        lambda ref, ctx: None,
    )
    return root


def _install_access(monkeypatch: pytest.MonkeyPatch, access: DeckAccess) -> None:
    """Route ``resolve_reference`` through the given REAL ``DeckAccess`` (no mock of it)."""
    monkeypatch.setattr(collection_mod, 'get_store', lambda: object())
    monkeypatch.setattr(access_mod, 'deck_access', lambda _store: access)


def test_absent_reference_is_a_clean_could_not_resolve(
    _data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A genuinely absent deck: real ``DeckAccess`` over an empty store → the supported-forms error.

    ``read_deck('nope')`` resolves to a fresh uuid (no row), falls to ``_pull_and_bind`` →
    ``_read_source_for_name`` → the source's ``get_deck`` raises ``FileNotFoundError``,
    which the real ``DeckAccess`` translates to ``DecksError('no deck named ...')`` — NOT
    a ``FileNotFoundError``. ``resolve_reference`` must still name the supported forms.
    """
    source = LocalYamlStore(resolver=_CanonResolver(), collection_root=tmp_path / 'collection')
    access = DeckAccess(source, decks=DecksStore())  # type: ignore[arg-type]
    _install_access(monkeypatch, access)

    with pytest.raises(CollectionError, match='could not resolve deck reference'):
        resolve_reference('nope', None)  # type: ignore[arg-type]


def test_ambiguous_name_keeps_its_actionable_message(
    _data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An ambiguous name: two live same-named rows → ``AmbiguousDeckError`` propagates, --id list intact."""
    decks = DecksStore()
    a = _commander_deck('Twins', uuid='aaaaaa' + '0' * 26)
    b = _commander_deck('Twins', uuid='bbbbbb' + '0' * 26)
    decks.put(a, deck_uuid=a.uuid, sync_status='ephemeral')
    decks.put(b, deck_uuid=b.uuid, sync_status='ephemeral')
    source = LocalYamlStore(resolver=_CanonResolver(), collection_root=tmp_path / 'collection')
    access = DeckAccess(source, decks=decks)  # type: ignore[arg-type]
    _install_access(monkeypatch, access)

    with pytest.raises(AmbiguousDeckError, match='--id') as excinfo:
        resolve_reference('Twins', None)  # type: ignore[arg-type]
    assert 'ambiguous' in str(excinfo.value)


def test_malformed_yaml_is_a_clean_read_failure_not_a_traceback(
    _data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A malformed source YAML: real ``LocalYamlStore`` raises ``yaml.YAMLError`` → clean CollectionError.

    The operational error escapes ``_read_source_for_name`` (only ``FileNotFoundError`` is
    translated there) and must become a one-line read-failure ``CollectionError`` — not a
    raw ``yaml.YAMLError`` traceback and not the misleading "not a deck" message.
    """
    source = LocalYamlStore(resolver=_CanonResolver(), collection_root=tmp_path / 'collection')
    bad = source._deck_path('broken')  # type: ignore[attr-defined]  # exact path the read targets.
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_text('name: broken\ncards: [: : :\n')  # invalid YAML -> yaml.YAMLError on safe_load.
    with pytest.raises(yaml.YAMLError):  # guard: the malformed fixture really is a YAML fault.
        yaml.safe_load(bad.read_text())

    access = DeckAccess(source, decks=DecksStore())  # type: ignore[arg-type]
    _install_access(monkeypatch, access)

    with pytest.raises(CollectionError, match='failed to read deck') as excinfo:
        resolve_reference('broken', None)  # type: ignore[arg-type]
    assert 'could not resolve deck reference' not in str(excinfo.value)  # not the "not a deck" message.


def test_duckdb_operational_error_is_a_clean_read_failure(_data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A DuckDB operational fault from the source read → a clean read-failure CollectionError."""
    import duckdb

    driver = _RaisingDriver(duckdb.IOException('database is locked'))
    access = DeckAccess(driver, decks=DecksStore())  # type: ignore[arg-type]
    _install_access(monkeypatch, access)

    with pytest.raises(CollectionError, match='failed to read deck'):
        resolve_reference('locked', None)  # type: ignore[arg-type]


def test_programming_fault_escapes_not_masked(_data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A real bug in the source read (``KeyError``) escapes as itself — never masked as 'not a deck'."""
    driver = _RaisingDriver(KeyError('internal'))
    access = DeckAccess(driver, decks=DecksStore())  # type: ignore[arg-type]
    _install_access(monkeypatch, access)

    with pytest.raises(KeyError):
        resolve_reference('boom', None)  # type: ignore[arg-type]
