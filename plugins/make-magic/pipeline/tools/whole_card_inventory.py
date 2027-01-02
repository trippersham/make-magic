"""Join the sealed reference panel and challenge set without promoting drafts."""

import json
import os
import re
import shutil
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

from pipeline.transforms.strategy import card_extraction, machine_vocab
from pipeline.transforms.strategy.card_extraction import fingerprint
from tools.verify_mechanics import source_rows, study_object

# Keep preflight and the ledger on the same floor for the life of the process.
_floor = os.getenv('MAKE_MAGIC_STUDY_RESERVE_MIB', '2600')
if not re.fullmatch(r'[1-9][0-9]{3,8}', _floor) or int(_floor) < 1024:
    raise ValueError('Invalid MAKE_MAGIC_STUDY_RESERVE_MIB')
RESERVE = int(_floor) * 1024**2


def archive_fingerprint(source: dict) -> str:
    """Only migration-v1 rows (v28 and v34) use this six-field author input."""
    return fingerprint({key: source[key] for key in ('oracle_id', 'name', 'type_line', 'keywords', 'otags', 'lines')})


def validate_source(card: dict) -> None:
    """Use the source validator from the installed producer, including the read-only v29 control."""
    if machine_vocab.EXTRACTION_VERSION == 29:
        from pipeline.transforms.strategy import extraction_repair

        validator = vars(extraction_repair)['_Source']
    else:
        validator = card_extraction.CardSource
    validator.model_validate(card)


def require_storage(workspace: Path, outstanding: int) -> None:
    """Budget for all outstanding writes, including other concurrent deliveries."""
    if outstanding < 0 or shutil.disk_usage(workspace).free < RESERVE + outstanding:
        raise ValueError('insufficient space after outstanding writes')


@dataclass(frozen=True)
class Panel:
    inputs: dict[str, dict[str, Any]]
    certified: tuple[str, ...]
    held: tuple[str, ...]
    overlap: tuple[str, ...]
    linked: str
    digest: str


def sealed(root: Path, pin: dict[str, str]) -> dict[str, Any]:
    raw = (root / pin['path']).read_bytes()
    if sha256(raw).hexdigest() != pin['sha256']:
        raise ValueError(f'stale digest for {pin["path"]}')
    return study_object(raw)


def inventory(root: Path) -> Panel:
    raw = (root / 'inventory.json').read_bytes()
    files = study_object(raw)
    certified = source_rows(sealed(root, files['certified']))
    supplement = source_rows(sealed(root, files['supplement']))
    overlap = tuple(key for key in supplement if key in certified)
    for key in overlap:
        if certified[key] != supplement[key]:
            raise ValueError(f'{key} source changed between cohorts')
    inputs = source_rows(certified | supplement)
    linked = sealed(root, files['linked'])
    for card in [*inputs.values(), linked]:
        try:
            validate_source(card)
        except ValueError as error:
            raise ValueError('expected only intrinsic card fields') from error
        if not card['oracle_id']:
            raise ValueError('expected only intrinsic card fields and a valid identity')
    if linked['oracle_id'] in {card['oracle_id'] for card in inputs.values()}:
        raise ValueError('linked definition cannot occupy a roster position')
    if sealed(root, files['documents']).keys() != certified.keys():
        raise ValueError('answer keys must match the certified sources')
    held = tuple(key for key in supplement if key not in certified)
    if sealed(root, files['drafts']).keys() != set(held):
        raise ValueError('draft keys must cover only the held sources')
    decisions = sealed(root, files['decisions'])
    expected = {key: 'Gold reference' if key in certified else 'Hold' for key in supplement}
    if {key: row['status'] for key, row in decisions.items()} != expected:
        raise ValueError('disposition does not match the sealed cohorts')
    return Panel(inputs, tuple(certified), held, overlap, linked['oracle_id'], sha256(raw).hexdigest())


def question_index(panel: Panel, root: Path, pin: dict[str, str], ids: tuple[str, ...]) -> dict[str, dict[str, Any]]:
    """Tie signed questions to their inputs. Exposure to a hold never certifies it."""
    document = sealed(root, pin)
    if document.get('format') != 'whole-card-questions-v2':
        raise ValueError('unsupported question format')
    subjects = document.get('subjects', {})
    if subjects.keys() != panel.inputs.keys():
        raise ValueError('question roster differs from source panel')
    citations = document['citations']
    for key, card in panel.inputs.items():
        subject = subjects[key]
        expected = 'certified' if key in panel.certified else 'held'
        if (
            subject['oracle_id'] != card['oracle_id']
            or subject['fingerprint'] != fingerprint(card)
            or subject['status'] != expected
        ):
            raise ValueError(f'{key} source or certification drift')
        for i, (ref, line) in enumerate(zip(subject['lines'], card['lines'], strict=True), 1):
            citation = citations[ref]
            if (citation['oracle_id'], citation['line'], citation['quote']) != (card['oracle_id'], i, line):
                raise ValueError(f'{ref} citation drift')
    index = {}
    cited = set()
    for question in document['questions']:
        key, uid, refs = question['key'], question['id'], question['citations']
        expected = 'reviewed' if key in panel.certified else 'pending'
        if not uid or uid in index or question['review'] != expected or not question['evidence']:
            raise ValueError(f'{uid} duplicate or changed review status')
        if (
            key not in subjects
            or not set(refs).intersection(subjects[key]['lines'])
            or not set(refs) <= citations.keys()
        ):
            raise ValueError(f'{uid} missing source citation')
        index[uid] = question
        cited.update(refs)
    if not ids or tuple(index) != ids or cited != citations.keys():
        raise ValueError('incomplete question set')
    return index


def record(path: Path, data: dict) -> None:
    """Resume an identical checkpoint. Never overwrite an earlier study."""
    raw = json.dumps(data, ensure_ascii=False, indent=2).encode() + b'\n'
    store_bytes(path, raw)


def store_bytes(path: Path, raw: bytes) -> None:
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f'{path.name} changed. Use a separate workspace')
        return
    require_storage(path.parent, len(raw))
    with path.open('xb') as stream:
        stream.write(raw)
