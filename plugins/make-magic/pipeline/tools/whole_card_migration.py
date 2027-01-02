"""Offline, two-pass migration of sealed inputs. Neither pass can write to an author cache.

Run the original profile first. Independently verify its receipt and supply its
digest to the candidate. The candidate consumes only complete v34 documents,
even when the source was an older, already authenticated export.
"""

import json
import os
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from pipeline.transforms.strategy import ability_migration as migration
from pipeline.transforms.strategy import graph_builder, machine_vocab
from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.card_extraction import card_input
from pipeline.transforms.strategy.graph_builder import direct_enabled
from pipeline.transforms.strategy.structured_author import GenerationError, checked_document
from tools.whole_card_behavior import Row, _frame
from tools.whole_card_faces import reviewed_back
from tools.whole_card_inventory import archive_fingerprint, record, sealed, validate_source
from tools.whole_card_locations import failure_locations

# The historical control wheel predates the author switch.
CANONICAL = getattr(graph_builder, 'CANONICAL', False)


class Archived(BaseModel):
    """One detached source, historical disposition and original request evidence."""

    model_config = ConfigDict(strict=True, extra='forbid')
    version: Literal[28, 34]
    card: Row
    source: str
    prior: Literal['available', 'rejected', 'native', 'undelivered', 'invalid']
    # Detached versioned payload. The original delivery bytes remain in the sealed lineage.
    raw_sha256: str | None = Field(pattern=r'^[a-f0-9]{64}$')
    document: Row | None

    @model_validator(mode='after')
    def check_evidence(self):
        intrinsic = card_input(self.card)
        validate_source(intrinsic)
        if self.source != archive_fingerprint(intrinsic) or '_reviewed_back' in self.card:
            raise ValueError('Changed historical source')
        included = self.prior in ('available', 'rejected')
        if included != (self.document is not None) or included != (self.raw_sha256 is not None):
            raise ValueError('Missing or unexpected historical document')
        return self


class Archive(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid')
    version: Literal['migration-v1']
    contract: str
    rows: dict[str, Archived] = Field(min_length=1)
    faces: dict[str, dict[str, dict[str, str]]] = Field(default_factory=dict)
    questions: dict[str, str] | None = None


def _changes(before: Any, after: Any, path: str = '') -> Iterator[str]:
    """Return original locations affected by the upgrade without logging source text."""
    if isinstance(before, dict) and isinstance(after, dict):
        for key, value in before.items():
            location = path + '/' + key.replace('~', '~0').replace('/', '~1')
            if key in after:
                yield from _changes(value, after[key], location)
            else:
                yield location
    elif isinstance(before, list) and isinstance(after, list):
        for i, value in enumerate(before):
            if i < len(after):
                yield from _changes(value, after[i], f'{path}/{i}')
            else:
                yield f'{path}/{i}'
    elif type(before) is not type(after) or before != after:
        yield path


def _upgrade(raw: Row, lines: list[str]):
    terms = migration.migrate_operations(migration.migrate_requirements(raw))
    landed = migration.migrate_land(terms, lines)
    return migration.migrate_evidence(landed, lines=lines)


def _convert(source: Archived, document: Row, schema: Row) -> Row:
    """Validate the bridge at its original boundary. Keep unresolved rows in the ledger."""
    lines = card_input(source.card)['lines']
    stage = 'migration'
    try:
        if CANONICAL:
            upgraded, movement = _upgrade(document, lines)
            if _upgrade(upgraded, lines) != (upgraded, ()):
                raise RuntimeError('Non-repeatable conversion')
        else:
            upgraded = migration.migrate_targets(document) if source.version == 28 else document
            movement = ()
        stage = 'schema'
        text = checked_document(json.dumps(upgraded, allow_nan=False).encode(), schema)
        stage = 'typed'
        parsed = Extraction.model_validate_json(text)
        if parsed.model_dump(mode='json', by_alias=True, warnings='error') != upgraded:
            raise RuntimeError('Lossy wire round trip')
    except (GenerationError, ValueError) as error:
        locations = failure_locations(document, error, version=34 if CANONICAL else source.version)
        return {'status': stage, 'reason': str(error).splitlines()[0], 'document': None, 'locations': locations}
    return {
        'status': 'converted',
        'document': upgraded,
        'movement': movement,
        'changed': list(_changes(document, upgraded)),
    }


def replay_archive(root: Path, work: Path) -> Row:
    if not direct_enabled():
        raise ValueError('Archive replay requires the direct graph')
    pin = os.environ.get('MAKE_MAGIC_MIGRATION_SHA256', '')
    archive = Archive.model_validate(sealed(root, {'path': 'migration.json', 'sha256': pin}))
    current = machine_vocab.author_contract()
    bridge = {}
    control = None
    if CANONICAL:
        control = os.environ.get('MAKE_MAGIC_MIGRATION_CONTROL_SHA256', '')
        original = sealed(work, {'path': 'migration-control.json', 'sha256': control})
        if (
            original['source'] != pin
            or original['contract'] != archive.contract
            or original['rows'].keys() != archive.rows.keys()
        ):
            raise ValueError('Changed control or input coverage')
        bridge = original['rows']
    elif current != archive.contract or machine_vocab.EXTRACTION_VERSION != 34:
        raise ValueError('Expected exact v34 archive decoder')
    if not archive.faces.keys() <= archive.rows.keys() or (archive.faces and not archive.questions):
        raise ValueError('Unbound reviewed face')
    questions = sealed(root, archive.questions) if archive.questions else {}
    events = set(load_assets().events)
    schema = Extraction.model_json_schema()
    rows = {}
    counts: Counter[str] = Counter()
    for key, source in archive.rows.items():
        raw = source.document
        if CANONICAL:
            previous = bridge[key]
            if (previous['source'], previous['prior'], previous['raw_sha256']) != (
                source.source,
                source.prior,
                source.raw_sha256,
            ):
                raise ValueError('Changed source binding')
            raw = previous['document']
            if (raw is None) != (previous['status'] != 'converted') or (raw is not None and source.document is None):
                raise ValueError('Missing or unexpected control document')
        if raw is None:
            result = {'status': source.prior if source.document is None else 'blocked-control', 'document': None}
            if source.document is not None:
                result['locations'] = bridge[key]['locations']
        else:
            result = _convert(source, raw, schema)
            if result['document'] is not None:
                back = None
                if key in archive.faces:
                    back = reviewed_back(
                        root, key.split('/')[-1], source.card, questions, archive.faces[key], migration=True
                    )
                frame = _frame(source.card, result['document'], schema, events, back=back, historical=False)
                result['frame'] = frame.report()
        rows[key] = dict(result, source=source.source, prior=source.prior, raw_sha256=source.raw_sha256)
        counts[result['status']] += 1
    label = 'candidate' if CANONICAL else 'control'
    record(work / f'migration-{label}.json', {'source': pin, 'control': control, 'contract': current, 'rows': rows})
    return {'profile': label, 'rows': len(rows), 'outcomes': dict(counts), 'provider_calls': 0}
