"""I12 — resolve_reference error discrimination (#145 Phase 6).

Offline + hermetic: stubs the gauntlet match (not a gauntlet deck) and the local store so
the three failure modes are exercised without a lake. The contract: an **absent** reference
becomes a clean ``CollectionError`` naming the supported forms; an **ambiguous** name keeps
its actionable store message (the ``--id`` candidate list) instead of being flattened; a
**programming fault** escapes as itself (so a real bug stays visible, not masked as "not a
deck"). The CLI's ``main()`` already exits cleanly on ``CollectionError``/``DecksError`` and
tracebacks genuine bugs, so discriminating here is what reaches the user.
"""

from __future__ import annotations

import pytest

import pipeline.collection as collection_mod
import pipeline.decks.access as access_mod
from pipeline.collection import CollectionError
from pipeline.decks.store import DecksError
from pipeline.transforms.comparison.deck_semantics import resolve_reference


def _stub_store(monkeypatch: pytest.MonkeyPatch, exc: Exception) -> None:
    """Make resolve_reference's store path raise ``exc`` from ``read_deck``, with no gauntlet hit."""
    monkeypatch.setattr(
        'pipeline.transforms.comparison.deck_semantics._gauntlet_match',
        lambda ref, ctx: None,
    )
    monkeypatch.setattr(collection_mod, 'get_store', lambda: object())

    class _FakeAccess:
        def __init__(self, _store: object) -> None: ...

        def read_deck(self, _ref: str) -> object:
            raise exc

    monkeypatch.setattr(access_mod, 'deck_access', lambda _store: _FakeAccess(_store))


def test_absent_reference_is_a_clean_could_not_resolve(monkeypatch: pytest.MonkeyPatch) -> None:
    """A genuinely absent deck (store raises FileNotFoundError) → CollectionError naming the forms."""
    _stub_store(monkeypatch, FileNotFoundError('no deck yaml'))
    with pytest.raises(CollectionError, match='could not resolve deck reference'):
        resolve_reference('nope', None)  # type: ignore[arg-type]


def test_ambiguous_name_keeps_its_actionable_message(monkeypatch: pytest.MonkeyPatch) -> None:
    """An ambiguous name's DecksError (with the --id candidate list) must NOT be flattened."""
    msg = "'queza' is ambiguous (2 decks). Re-run addressing one by --id:\n  --id abc123   # draft · local"
    _stub_store(monkeypatch, DecksError(msg))
    with pytest.raises(DecksError, match='--id'):
        resolve_reference('queza', None)  # type: ignore[arg-type]


def test_programming_fault_escapes_not_masked(monkeypatch: pytest.MonkeyPatch) -> None:
    """A real bug in the store (e.g. KeyError) escapes as itself — never masked as 'not a deck'."""
    _stub_store(monkeypatch, KeyError('internal'))
    with pytest.raises(KeyError):
        resolve_reference('boom', None)  # type: ignore[arg-type]
