"""Read independent reference decisions without grading the original cohort or running a graph."""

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


def promoted_documents(root: Path, panel: Panel, pin: dict[str, str]) -> dict[str, dict[str, Any]]:
    """Use the exact reviewed payloads, never the original incomplete drafts."""
    report, ledger = _review(root, panel, pin, None)
    return {key: ledger.documents[key] for key in report['promoted']}


def _review(root: Path, panel: Panel, pin: dict[str, str], index: dict | None) -> tuple[dict, _Ledger]:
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

    ledger = _Ledger.model_validate(sealed(root, pin))
    if ledger.inventory != panel.digest or ledger.questions != questions['sha256']:
        raise ValueError('review belongs to a different inventory or question set')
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
        raw = json.dumps(document, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()
        if sha256(raw).hexdigest() != review.sha256:
            raise ValueError(f'{key} reviewed document digest mismatch')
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
