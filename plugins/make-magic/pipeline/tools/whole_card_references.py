"""Read independent reference decisions without grading the original cohort or running a graph."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.structured_author import GenerationError, checked_document
from tools.verify_mechanics import study_object
from tools.whole_card_grading import Label
from tools.whole_card_inventory import Panel, inventory, question_index, sealed

type _Path = Annotated[list[Label | Annotated[int, Field(ge=0)]], Field(min_length=1)]


class _Record(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)


class _Decision(_Record):
    disposition: Literal['supported', 'gap', 'disputed']
    paths: list[_Path]
    proof: Label


class _Review(_Record):
    reviewer: Label
    sha256: str
    decisions: dict[Label, _Decision]


class _Ledger(_Record):
    format: Literal['reviewed-references-v1']
    inventory: str
    questions: str
    documents: dict[str, dict[str, Any]]
    reviews: dict[str, _Review]


def _resolves(document: dict, path: _Path) -> bool:
    """Walk raw JSON only. A present false or null value still has an address."""
    value: Any = document
    for part in path:
        if isinstance(part, str):
            if not isinstance(value, dict) or part not in value:
                return False
            value = value[part]
        else:
            if not isinstance(value, list) or not 0 <= part < len(value):
                return False
            value = value[part]
    return True


def _wire(raw: bytes, schema: dict) -> str:
    """Keep a bad reference visible alongside independently reviewed siblings."""
    try:
        text = checked_document(raw, schema)
        Extraction.model_validate_json(text)
    except GenerationError:
        return 'schema'
    except ValidationError:
        return 'typed'
    return 'valid'


def references(root: Path, panel: Panel, index: dict, pin: dict[str, str]) -> dict:
    """Summarize a separately authenticated review against the frozen campaign.

    The caller authenticates the pin and reviewer independence. Only a reviewer can
    connect a cited field to the source, shared rules and adverse outcome.
    """
    report, _ = _review(root, panel, pin, index)
    return report


def replay_documents(
    root: Path, panel: Panel, pin: dict[str, str], originals: dict[str, dict], linked: dict
) -> tuple[dict[str, dict], bool, set[str]]:
    """Return exact documents, whether to migrate historical wire and the IDs still held."""
    report, ledger = _review(root, panel, pin, None)
    if isinstance(ledger, _Release):
        if linked != ledger.linked.document:
            raise ValueError('changed linked definition')
        _authenticated(linked, ledger.linked.sha256)
        return ledger.documents, False, set(report['held'])
    promoted = {key: ledger.documents[key] for key in report['promoted']}
    return {**originals, **promoted}, True, set(report['held'])


def _review(root: Path, panel: Panel, pin: dict[str, str], index: dict | None) -> tuple[dict, _Ledger | _Release]:
    campaign = study_object((root / 'campaign.json').read_bytes())
    if (
        campaign.get('version') != 'campaign-v1'
        or campaign.get('inventory') != panel.digest
        or inventory(root) != panel
    ):
        raise ValueError('campaign or reference inventory changed')
    questions = campaign['questions']
    frozen = question_index(panel, root, questions, tuple(campaign['ids']))
    if index is not None and frozen != index:
        raise ValueError('reference questions changed')

    versioned = sealed(root, pin)
    ledger = (
        _Release.model_validate(versioned)
        if versioned.get('format') == 'reviewed-references-v2'
        else _Ledger.model_validate(versioned)
    )
    if ledger.inventory != panel.digest or ledger.questions != questions['sha256']:
        raise ValueError('review belongs to a different inventory or question set')
    if isinstance(ledger, _Release):
        return _assess(root, panel, pin, frozen, ledger), ledger
    expected: dict[str, set[str]] = {key: set() for key in panel.held}
    if ledger.documents.keys() != expected.keys() or ledger.reviews.keys() != expected.keys():
        raise ValueError('documents and reviews must cover exactly the held subjects')
    for uid, question in frozen.items():
        if question['key'] in expected:
            expected[question['key']].add(uid)

    schema = Extraction.model_json_schema()
    reviews = {}
    promoted, held = [], []
    for key, ids in expected.items():
        review = ledger.reviews[key]
        if not ids or review.decisions.keys() != ids:
            raise ValueError(f'{key} missing, extra or crossed decisions')
        document = ledger.documents[key]
        raw = _authenticated(document, review.sha256)
        for uid, decision in review.decisions.items():
            if any(not _resolves(document, path) for path in decision.paths):
                raise ValueError(f'{key} {uid} cites a missing field')
            if decision.disposition == 'supported' and not decision.paths:
                raise ValueError(f'{key} {uid} support requires a resolving document path')

        decisions = {uid: row.disposition for uid, row in review.decisions.items()}
        wire = _wire(raw, schema)
        reviews[key] = {'reviewer': review.reviewer, 'sha256': review.sha256, 'decisions': decisions, 'wire': wire}
        if wire == 'valid' and all(status == 'supported' for status in decisions.values()):
            promoted.append(key)
        else:
            held.append(key)

    certified = [*panel.certified, *promoted]
    return {
        'inventory': panel.digest,
        'questions': ledger.questions,
        'review': pin['sha256'],
        'oracle_ids': {key: card['oracle_id'] for key, card in panel.inputs.items()},
        'original': list(panel.certified),
        'overlap': list(panel.overlap),
        'promoted': promoted,
        'certified': certified,
        'held': held,
        'reviews': reviews,
        'counts': {
            'subjects': len(panel.inputs),
            'original': len(panel.certified),
            'promoted': len(promoted),
            'certified': len(certified),
            'held': len(held),
        },
    }, ledger


class _Finding(_Record):
    status: Literal['supported', 'gap', 'disputed', 'context']
    evidence: Label
    reason: Label


class _ReviewedCard(_Record):
    source_reviewer: Label
    reviewer: Label
    oracle_id: Label
    sha256: Label
    decisions: dict[Label, _Finding]
    extras: list[Label]


class _Linked(_Record):
    oracle_id: Label
    sha256: Label
    document: dict[str, Any]
    reviewer: Label
    evidence: Label


class _Release(_Record):
    """Every subject is rechecked. A linked face never becomes a deck position."""

    format: Literal['reviewed-references-v2']
    inventory: Label
    questions: Label
    scope: dict[str, str]
    documents: dict[str, dict[str, Any]]
    reviews: dict[str, _ReviewedCard]
    linked: _Linked


class _Scope(_Record):
    audit: list[Label]
    context: list[Label]


def _assess(root: Path, panel: Panel, pin: dict[str, str], index: dict, release: _Release) -> dict:
    """A valid document may still omit facts, make an extra claim or have unresolved evidence."""
    scope = _Scope.model_validate(sealed(root, release.scope))
    if len(scope.audit) + len(scope.context) != len(index) or set(scope.audit + scope.context) != index.keys():
        raise ValueError('missing, repeated or unregistered question in scope')
    context = set(scope.context)
    expected: dict[str, set[str]] = {key: set() for key in panel.inputs}
    for uid, q in index.items():
        expected[q['key']].add(uid)
    if release.documents.keys() != expected.keys() or release.reviews.keys() != expected.keys():
        raise ValueError('requires independent review of every subject')

    schema = Extraction.model_json_schema()
    linked = release.linked
    if linked.oracle_id != panel.linked or _wire(_authenticated(linked.document, linked.sha256), schema) != 'valid':
        raise ValueError('linked definition changed or invalid')
    reviews = {}
    certified, held = [], []
    for key, ids in expected.items():
        review = release.reviews[key]
        if (
            not ids
            or ids != review.decisions.keys()
            or review.oracle_id != panel.inputs[key]['oracle_id']
            or review.source_reviewer == review.reviewer
        ):
            raise ValueError(f'{key} missing or crossed independent review')
        decisions = {uid: fact.status for uid, fact in review.decisions.items()}
        if any((status == 'context') != (uid in context) for uid, status in decisions.items()):
            raise ValueError(f'{key} cannot reclassify an obligation during review')
        wire = _wire(_authenticated(release.documents[key], review.sha256), schema)
        reviews[key] = {
            'reviewer': review.reviewer,
            'sha256': review.sha256,
            'decisions': decisions,
            'wire': wire,
            'extras': review.extras,
        }
        complete = (
            wire == 'valid'
            and not review.extras
            and bool(ids - context)
            and all(decisions[uid] == 'supported' for uid in ids - context)
        )
        (certified if complete else held).append(key)
    return {
        'format': release.format,
        'inventory': panel.digest,
        'questions': release.questions,
        'review': pin['sha256'],
        'scope': release.scope['sha256'],
        'linked': linked.sha256,
        'oracle_ids': {key: card['oracle_id'] for key, card in panel.inputs.items()},
        'certified': certified,
        'held': held,
        'reviews': reviews,
        'counts': {
            'subjects': len(expected),
            'certified': len(certified),
            'held': len(held),
            'audit': len(scope.audit),
            'context': len(context),
        },
    }


def _authenticated(document: dict, expected: str) -> bytes:
    raw = json.dumps(document, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()
    if sha256(raw).hexdigest() != expected:
        raise ValueError('reviewed document digest mismatch')
    return raw
