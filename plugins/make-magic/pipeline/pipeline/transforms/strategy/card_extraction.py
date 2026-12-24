"""Materialize one source-grounded set of Event branches per Oracle card (ADR 0021).

The caller opts into inference here. Graph reads never invoke a backend, even on
cache misses. Branches belong to the cited card, never to every card matching
a loose query for a carrier attribute.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from pipeline.transforms.strategy import machine_vocab
from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.card_rules import Extraction
from pipeline.transforms.strategy.corpus_rules import event_kinds
from pipeline.transforms.strategy.engine_synthesis import SynthBackend, _canonical_card_name
from pipeline.transforms.strategy.instruction_recovery import Envelope, recover, review
from pipeline.transforms.strategy.instruction_schema import validate_response, validator
from pipeline.transforms.strategy.instructions import CardRecord, Instructions
from pipeline.transforms.strategy.mechanic_grounding import grounding
from pipeline.transforms.strategy.token_rules import definitions

_ARCHIVE_RULES = {'treasure', 'food', 'gold', 'powerstone', 'vibranium', 'fabricate', 'populate', 'copy'}
_PROMPT = Path(__file__).parent / 'prompts' / 'extract_card_branches.md'

# Bounded actions missing from the curated adjacency. These are local to the
# qualified graph until there is a native producer/trigger catalog for them.
_ORIGINAL_EVENTS = frozenset(
    {
        'became-tapped',
        'damage-dealt',
        'ability-granted',
        'ability-activated',
        'permanent-enters-battlefield',
        'scry',
        'extra-combat',
        'type-granted',
        'card-exiled',
        'counter-modified',
        'search-library',
    }
)


EXTRA_EVENTS = _ORIGINAL_EVENTS.union(event_kinds())


def card_input(card: dict[str, Any]) -> dict[str, Any]:
    """Whitelist intrinsic fields. A role, deck name or build order must never affect extraction."""
    lines: list[str] = []
    faces = card.get('card_faces') or [card]
    for face in faces:
        for line in (face.get('oracle_text') or '').splitlines():
            if line.strip():
                lines.append(line.strip() if len(faces) == 1 else f'{face["name"]} | {line.strip()}')
    return {
        'oracle_id': card.get('oracle_id'),
        'name': _canonical_card_name(card['name']),
        'type_line': card.get('type_line'),
        'keywords': sorted(card.get('keywords') or []),
        'otags': sorted(card.get('otags') or []),
        'lines': lines,
    }


def fingerprint(data: dict) -> str:
    """A changed Oracle line or intrinsic tag invalidates the author's input."""
    return sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def fresh(record: CardRecord, data: dict) -> bool:
    return (
        record.extraction_version == machine_vocab.EXTRACTION_VERSION
        and record.oracle_id == data['oracle_id']
        and record.source_name in (None, data['name'])
        and record.lines == data['lines']
        and record.fingerprint == fingerprint(data)
    )


def extraction_schema() -> dict:
    """Return an independently mutable JSON Schema for the complete live author response."""
    schema = validator(frozenset(load_assets().events) | EXTRA_EVENTS).schema
    assert isinstance(schema, dict)
    return deepcopy(schema)


def extraction_prompt(data: dict, *, replay_branches: bool = False) -> str:
    """Give the author source lines, the allowed vocabulary and no proposed pairings."""
    template = _PROMPT if replay_branches else _PROMPT.with_name('extract_instructions.md')
    rules = template.read_text(encoding='utf-8')
    extra = _ORIGINAL_EVENTS - {'damage-dealt', 'search-library'} if replay_branches else EXTRA_EVENTS
    events = sorted(set(load_assets().events) | extra)
    # The rules supply the counter kind during derivation. The author only identifies the grant.
    catalog = {
        key: row.model_dump(exclude_none=True, exclude_defaults=True, exclude={'counter_kind', 'text', 'instruction'})
        for key, row in definitions().items()
        # The archived branch author saw a fixed set of definitions.
        if not replay_branches or key in _ARCHIVE_RULES
    }
    rules += '\nAvailable definitions (CR references): ' + json.dumps(catalog, separators=(',', ':'))
    if not replay_branches:
        rules += '\nResponse JSON Schema: ' + json.dumps(extraction_schema(), separators=(',', ':'))
        rules += '\nScoped rule facts: ' + json.dumps(grounding(data), ensure_ascii=False, separators=(',', ':'))
    return f'{rules}\nAllowed Events: {", ".join(events)}\nCard data:\n{json.dumps(data, ensure_ascii=False)}'


def _admit_response(data: dict, answer: Extraction | Envelope, path: Path) -> Extraction | Instructions:
    """Recover independent evidence only at ingestion. Stored records must already be accountable."""
    lines = data['lines']
    events = set(load_assets().events) | EXTRA_EVENTS
    if isinstance(answer, Extraction):
        raw = answer
        result, missing = review(raw, lines, events)
    else:
        try:
            document = answer.model_dump()
            raw = Instructions.model_validate(document)
            result, missing = review(raw.compile(lines, source_name=data['name']), lines, events)
            validate_response(document, events)
        except ValueError:
            repaired = recover(answer, lines, events)
            if repaired is None:
                raise
            raw = repaired
            result, missing = review(raw.compile(lines, source_name=data['name']), lines, events)

    # Neither omissions nor quarantined claims may displace current evidence.
    current = path.exists() and fresh(CardRecord.model_validate_json(path.read_bytes()), data)
    if current and isinstance(raw, Instructions) and set(result.unsupported).difference(raw.unsupported, missing):
        raise ValueError('An omitted mechanical instruction cannot replace current evidence')
    rejected = raw.rejected if isinstance(raw, Instructions) else []
    if (missing or rejected) and (
        not result.supported_branches(lines, independent_effects=isinstance(raw, Instructions)) or current
    ):
        if rejected:
            raise ValueError(f'Rejected instructions: {rejected[0].reason}')
        raise ValueError(f'Oracle lines unaccounted for: {missing}')
    if isinstance(raw, Instructions):
        return raw.model_copy(update={'unsupported': [*raw.unsupported, *missing]})
    return result


def _materialize(
    data: dict, path: Path, backend: SynthBackend, model_id: str, force: bool, replay_branches: bool
) -> CardRecord:
    if path.exists() and (not force or replay_branches):
        record = CardRecord.model_validate_json(path.read_bytes())
        if replay_branches and not record.replayed_branches:
            raise ValueError('Use an isolated store for archived branches')
        if not force and fresh(record, data) and record.replayed_branches == replay_branches:
            record.extraction.validate_source(data['lines'], set(load_assets().events) | EXTRA_EVENTS)
            return record

    lines = data['lines']
    result: Extraction | Instructions
    if not lines:
        result = Extraction(branches=[], unsupported=[])
        author = 'native'
    else:
        response = backend.synthesize(extraction_prompt(data, replay_branches=replay_branches))
        extracted = (
            Extraction.model_validate_json(response) if replay_branches else Envelope.model_validate_json(response)
        )
        result = _admit_response(data, extracted, path)
        author = model_id

    record = CardRecord(
        oracle_id=data['oracle_id'],
        source_name=data['name'],
        fingerprint=fingerprint(data),
        lines=lines,
        model_id=author,
        extraction_version=machine_vocab.EXTRACTION_VERSION,
        extraction=result,
        replayed_branches=replay_branches,
    )
    # Publish all branches together, including removal of obsolete branches. A
    # rejected correction cannot discard the last complete record.
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        staged = Path(tmp.name)
        try:
            tmp.write(record.model_dump_json(by_alias=True).encode())
            tmp.close()
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)
    return record


def materialize_card_edges(
    cards: Iterable[dict[str, Any]],
    *,
    backend: SynthBackend,
    model_id: str,
    store_dir: Path | str | None = None,
    force: bool = False,
    replay_branches: bool = False,
) -> dict[str, CardRecord]:
    """Extract once per distinct resolved source, including explicit no-op results.

    Pass an author implementing the same backend protocol as engine synthesis.
    Validated records are checkpointed independently. Retrying a failed batch
    reuses completed cards. A forced correction still requires valid evidence.
    replay_branches is exclusively for archived responses in a separate store.
    """
    import fcntl

    if replay_branches and store_dir is None:
        raise ValueError('Use an isolated store for archived branches')
    pending = {}
    for card in cards:
        key = card.get('oracle_id')
        if not isinstance(key, str) or not key.strip():
            raise ValueError('Extraction requires a resolved oracle_id')
        if any(face.get('oracle_text') is None for face in card.get('card_faces') or [card]):
            raise ValueError(f'{key}: missing Oracle text, resolve the card first')
        data = card_input(card)
        if key in pending and pending[key] != data:
            raise ValueError(f'{key}: inconsistent source records')
        pending[key] = data
    results = {}
    for key, data in pending.items():
        path = machine_vocab.card_record_path(store_dir, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        # The lock is per card, so unrelated deck builds do not queue behind
        # each other. Recheck freshness *inside* the lock after a competing run.
        with path.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            results[key] = _materialize(data, path, backend, model_id, force, replay_branches)
    return results
