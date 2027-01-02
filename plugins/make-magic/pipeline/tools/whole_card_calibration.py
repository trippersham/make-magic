"""Validate a sealed replay of current production against independent mutation controls.

The private adapter supplies raw observations before, during and after each edit.
Keep the approved challenge, the archived baseline and the new proof separate.
Never execute programs named by a study or accept a verdict in place of evidence.
"""

import json
import os
import re
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveInt

from pipeline.transforms.strategy import machine_vocab as vocabulary
from tools.verify_mechanics import study_object
from tools.whole_card_grading import Label, Report, calibrate
from tools.whole_card_inventory import Panel, sealed

type Digest = Annotated[str, Field(pattern=r'^[0-9a-f]{64}$')]
type Method = Literal['reference', 'compiler', 'graph', 'migration']


class _Strict(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)


class Sample(_Strict):
    document: Digest
    reference: bool
    diagnostics: list[Label]
    locations: list[Label]
    gaps: list[PositiveInt]
    evidence: Report


class Replay(_Strict):
    id: Label
    source: Label
    path: Label
    original: Sample
    changed: Sample
    restored: Sample
    method: Method


class Capture(_Strict):
    version: Literal['candidate-controls-v2']
    production: Digest
    author: Digest
    extraction: int
    derivation: int
    controls: list[Replay]


def _bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def _contrast(row: Replay, document: dict, challenge: dict) -> None:
    before, change = row.original, row.changed
    if before.document != sha256(_bytes(document)).hexdigest() or not before.reference:
        raise ValueError(f'{row.id} requires the verified original')
    if before.diagnostics or before.locations or before.gaps or not before.evidence:
        raise ValueError(f'{row.id} original is blocked')
    if _bytes(before.model_dump()) != _bytes(row.restored.model_dump()):
        raise ValueError(f'{row.id} did not restore the original')
    if change.reference or change.document == before.document:
        raise ValueError(f'{row.id} failed to distinguish the edit')
    if len(change.diagnostics) != len(change.locations):
        raise ValueError(f'{row.id} requires attributed diagnostics')
    if change.diagnostics == ['migration']:
        # A rejected archived edit supplies no downstream answer. Only the edited
        # location can establish that this particular change was caught.
        if change.locations != [row.path] or change.evidence or change.gaps:
            raise ValueError(f'{row.id} requires a local migration failure without graph credit')
        method = 'migration'
    elif change.diagnostics:
        method = 'compiler'
    elif change.gaps or change.evidence.keys() != before.evidence.keys():
        raise ValueError(f'{row.id} lost a question')
    elif _bytes(change.evidence) != _bytes(before.evidence):
        method = 'graph'
    else:
        method = 'reference'
    if method != row.method or challenge != {
        'path': row.path,
        'document': change.document,
        'method': method,
        'diagnostics': change.diagnostics,
    }:
        raise ValueError(f'{row.id} does not match the approved challenge')


def production_digest() -> str:
    """Bind replay to installed graph code and rules, even if its wire contract stayed identical."""
    base = Path(vocabulary.__file__).resolve().parents[2]
    strategy = Path(vocabulary.__file__).resolve().parent
    sources = {p for p in base.rglob('*.py') if 'tests' not in p.relative_to(base).parts}
    for pattern in ('data/*.json', 'prompts/*.md', '*.md', '*.pb'):
        sources.update(strategy.glob(pattern))
    files = {p.relative_to(base).as_posix(): sha256(p.read_bytes()).hexdigest() for p in sources}
    return sha256(_bytes(files)).hexdigest()


def current(root: Path, study: Report, panel: Panel, case: str | None) -> Report:
    """Re-grade the actual candidate replay, including cases blocked in the baseline."""
    digest = os.getenv('MAKE_MAGIC_CONTROLS_SHA256', '')
    if not re.fullmatch('[0-9a-f]{64}', digest):
        raise ValueError('Expected reviewed candidate control pin in MAKE_MAGIC_CONTROLS_SHA256')
    path = root / 'controls' / f'{digest}.json'
    if not path.is_file():
        raise ValueError('Missing reviewed candidate control pin')
    manifest = sealed(root, {'path': str(path.relative_to(root)), 'sha256': digest})
    if manifest['production'] != production_digest():
        raise ValueError('Candidate controls require their original graph implementation')
    if sealed(root, manifest['study']) != study:
        raise ValueError('Candidate controls belong to another study')
    capture = Capture.model_validate(sealed(root, manifest['capture']))
    if capture.production != manifest['production']:
        raise ValueError('Candidate controls must match the implementation captured during measurement')
    if (capture.author, capture.extraction, capture.derivation) != (
        vocabulary.author_contract(),
        vocabulary.EXTRACTION_VERSION,
        vocabulary.DERIVATION_VERSION,
    ):
        raise ValueError('Candidate controls require their original installation')
    challenges = manifest['challenges']
    roster = study['expected'].keys()
    if (
        len(capture.controls) != len(roster)
        or {row.id for row in capture.controls} != roster
        or challenges.keys() != roster
    ):
        raise ValueError('Candidate control roster mismatch')
    # The reviewed question set can require the exact public answers on each side.
    # Keep the independently pinned control separate from the generated replay.
    contrasts = sealed(root, study['contrasts']) if 'contrasts' in study else None
    if contrasts is not None and contrasts.keys() != roster:
        raise ValueError('Incomplete contrast roster')
    inventory = study_object((root / 'inventory.json').read_bytes())
    documents = sealed(root, inventory['documents'])
    methods, expected, controls = {}, {}, []
    for row in capture.controls:
        key = row.id.partition('/')[0]
        if key not in panel.certified or panel.inputs[key]['oracle_id'] != row.source:
            raise ValueError(f'{row.id} requires its certified source')
        _contrast(row, documents[key], challenges[row.id])
        if contrasts is not None:
            observed_answers = {
                **challenges[row.id],
                'original': row.original.evidence,
                'changed': row.changed.evidence,
            }
            if _bytes(contrasts[row.id]) != _bytes(observed_answers):
                raise ValueError(f'{row.id} did not produce the reviewed contrast')
        if case is not None and case != key:
            continue
        methods[row.id] = row.method
        expected[row.id] = {'original': True, 'diagnostics': challenges[row.id]['diagnostics']}
        controls.append(
            {
                'id': row.id,
                'diagnostics': row.changed.diagnostics,
                'original': row.original.reference,
                'restored': row.original == row.restored,
                'detected': not row.changed.reference,
                'reason': row.method,
            }
        )
    if not methods:
        raise ValueError('No controls for requested case')
    result = calibrate(expected, controls)
    if contrasts is not None:
        result['verified_contrasts'] = sorted(methods)
    return {**result, 'methods': methods, 'restored': sorted(methods), 'proof': digest}
