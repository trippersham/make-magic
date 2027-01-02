"""Synthetic evidence. A filtered view may never redefine the question denominator."""

import json
from copy import deepcopy
from hashlib import sha256

import pytest

from pipeline.transforms.strategy.card_extraction import fingerprint
from pipeline.transforms.strategy.tests.test_wc_inventory import evidence
from tools.whole_card_inventory import inventory, question_index


def pin(root, data):
    raw = json.dumps(data).encode()
    (root / 'questions.json').write_bytes(raw)
    return {'path': 'questions.json', 'sha256': sha256(raw).hexdigest()}


def fixture(root):
    panel = inventory(evidence(root))
    subjects = {
        key: {
            'oracle_id': data['oracle_id'],
            'fingerprint': fingerprint(data),
            'status': 'held' if key in panel.held else 'certified',
            'lines': [f'{key}.1', f'{key}.2'],
        }
        for key, data in panel.inputs.items()
    }
    citations = {
        f'{key}.{i}': {'oracle_id': data['oracle_id'], 'line': i, 'quote': quote, 'face': quote.split(' | ')[0]}
        for key, data in panel.inputs.items()
        for i, quote in enumerate(data['lines'], 1)
    }
    questions = [
        {
            'id': f'fact-{ref}',
            'key': k,
            'citations': [ref],
            'evidence': 'mechanical review',
            'review': 'reviewed' if k in panel.certified else 'pending',
        }
        for k, subj in subjects.items()
        for ref in subj['lines']
    ]
    return panel, {
        'format': 'whole-card-questions-v2',
        'subjects': subjects,
        'citations': citations,
        'questions': questions,
    }


@pytest.mark.parametrize(
    'bad',
    ['missing', 'duplicate', 'scope', 'identity', 'promotion', 'exposure', 'cherry-pick', 'crossed', 'tamper', 'old'],
)
def test_require_complete_reviewed_denominator(tmp_path, bad):
    panel, raw = fixture(tmp_path)
    original = deepcopy(raw)
    questions = raw['questions']
    ids = tuple(row['id'] for row in questions)
    assert tuple(question_index(panel, tmp_path, pin(tmp_path, raw), ids)) == ids
    match bad:
        case 'missing':
            questions.pop()
        case 'duplicate':
            questions[1] = questions[0]
        case 'scope':
            questions[-1]['review'] = 'reviewed'
        case 'identity':
            raw['subjects']['a']['oracle_id'] = 'B'
        case 'promotion':
            raw['subjects']['c']['status'] = 'certified'
        case 'exposure':
            raw['subjects']['a']['fingerprint'] = 'different'
        case 'cherry-pick':
            questions[0]['id'] = 'new'
        case 'crossed':
            questions[0]['citations'] = ['b.1']
        case 'tamper':
            raw['citations']['a.1']['quote'] = 'not printed'
        case 'old':
            raw = {'Basic': [], 'Linked': []}
    with pytest.raises(ValueError):
        question_index(panel, tmp_path, pin(tmp_path, raw), ids)
    assert tuple(question_index(panel, tmp_path, pin(tmp_path, original), ids)) == ids


def test_stable_ids_cannot_hide_edited_dependencies_or_exclusions(tmp_path):
    panel, raw = fixture(tmp_path)
    row = raw['questions'][1]
    row.update(depends=[raw['questions'][0]['id']], no='other player')
    ids = tuple(q['id'] for q in raw['questions'])
    original = pin(tmp_path, raw)
    question_index(panel, tmp_path, original, ids)
    for change in ({'depends': []}, {'no': ''}, {'key': 'b', 'citations': ['b.1']}):
        revised = deepcopy(raw)
        revised['questions'][1].update(change)
        pin(tmp_path, revised)
        with pytest.raises(ValueError, match='digest'):
            question_index(panel, tmp_path, original, ids)
