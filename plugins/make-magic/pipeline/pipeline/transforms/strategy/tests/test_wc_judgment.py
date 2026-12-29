"""A repeated wire request does not authorize reuse of the first answer's proof."""

import json
from copy import deepcopy
from hashlib import sha256

import pytest

from pipeline.transforms.strategy.tests.test_wc_grading import bench, trial
from pipeline.transforms.strategy.tests.test_wc_references import REPLY, digest, store
from tools.whole_card_grading import grade
from tools.whole_card_judgment import scorer_digest


def fixture():
    from tools import whole_card_judgment as judge

    questions = {'q1': {'key': 'one'}, 'q2': {'key': 'two'}, 'q3': {'key': 'one'}}
    plan = {
        'checks': [
            {**c, 'questions': ['q1' if c['source'] == 'one' else 'q2'], 'test': 'Observe the submitted role.'}
            for c in bench()['checks']
        ],
        'context': {'q3': 'Reminder on q1'},
    }
    book = judge.Rubric.model_validate(plan)
    book.verify(questions)
    receipts = {'one': '1' * 64, 'two': '2' * 64}
    answers = trial()
    for obs in answers['observations']:
        obs['detail'] = 'evidence for ' + obs['id']
    packet = {
        'receipts': receipts.copy(),
        'reviewer': 'observer',
        'observations': answers,
        'extras_checked': ['one', 'two'],
    }
    return judge, book, questions, receipts, packet


def test_reusing_a_proof_on_a_different_repeat_cannot_certify_a_second_delivery():
    # The underlying single-layer grader has no delivery identity.
    assert grade(bench(), trial())['complete'] == ['one', 'two']
    judge, book, _, receipts, packet = fixture()
    assert judge.score(book, 'graph', ['one', 'two'], receipts, packet)['complete'] == ['one', 'two']
    with pytest.raises(ValueError, match='receipt'):
        judge.score(book, 'graph', ['one', 'two'], dict(receipts, one='3' * 64), packet)


@pytest.mark.parametrize('bad', ['missing', 'ambiguous', 'crossed', 'repeated', 'omitted'])
def test_check_requires_an_unambiguous_reviewed_source_and_a_complete_crosswalk(bad):
    _, book, questions, *_ = fixture()
    if bad == 'missing':
        del book.context['q3']
    if bad == 'ambiguous':
        book.context['q1'] = 'retired'
    if bad == 'crossed':
        book.checks[0].questions = ['q2']
    if bad == 'repeated':
        book.checks.append(book.checks[0])
    if bad == 'omitted':
        book.checks.pop()
        book.context['q2'] = 'not scored'
    with pytest.raises(ValueError):
        book.verify(questions)


def test_extras_must_be_reviewed_and_proof_must_be_more_than_a_pass_label():
    judge, book, _, receipts, packet = fixture()
    packet['extras_checked'].remove('one')
    report = judge.score(book, 'graph', ['one', 'two'], receipts, packet)
    assert report['complete'] == ['two']
    assert report['unchecked_extras'] == ['one']
    assert judge.score(book, 'graph', ['one'], receipts, packet)['complete'] == []
    for detail in (None, 'a', ' '):
        altered = deepcopy(packet)
        altered['observations']['observations'][0]['detail'] = detail
        with pytest.raises(ValueError):
            judge.score(book, 'graph', ['one', 'two'], receipts, altered)


def test_losing_a_delivery_does_not_award_credit_or_delete_a_frozen_positive():
    judge, book, _, receipts, packet = fixture()
    receipts.pop('two')
    with pytest.raises(ValueError):
        judge.score(book, 'graph', ['one', 'two'], receipts, packet)
    packet['receipts'].pop('two')
    packet['observations']['delivered'].remove('two')
    packet['observations']['observations'].pop()
    packet['extras_checked'].remove('two')
    report = judge.score(book, 'graph', ['one', 'two'], receipts, packet)
    assert report['expected_positives'] == 2 and report['coverage'] == 0.5
    assert report['complete'] == ['one'] and report['undelivered'] == ['two']
    assert report['passed_exclusions'] == ['n']


def register_study(work, monkeypatch, invoke):
    root = work.parent
    questions = json.loads((root / 'q.json').read_text())['questions']
    campaign = (root / 'campaign.json').read_bytes()
    refs = {
        'format': 'reviewed-references-v1',
        'inventory': json.loads(campaign)['inventory'],
        'questions': json.loads(campaign)['questions']['sha256'],
        'documents': {'c': REPLY},
        'reviews': {
            'c': {
                'reviewer': 'independent',
                'sha256': digest(REPLY),
                'decisions': {
                    q['id']: {'disposition': 'supported', 'paths': [['abilities', 0]], 'proof': q['evidence']}
                    for q in questions
                    if q['key'] == 'c'
                },
            }
        },
    }
    pin = store(root, 'references.json', refs)['sha256']
    book = {
        'checks': [
            {
                'id': q['id'],
                'source': q['key'],
                'questions': [q['id']],
                'expect': 'compatible',
                'witness': q['citations'][0],
                'test': 'Resolve the selected object independently',
            }
            for q in questions
        ],
        'context': {},
    }
    spec = {
        'version': 'judgment-plan-v1',
        'campaign': sha256(campaign).hexdigest(),
        'references': pin,
        'requests': sha256((work / 'requests.json').read_bytes()).hexdigest(),
        'scorer': scorer_digest(),
        'extraction': book,
        'graph': book,
    }
    digest_pin = store(root, 'judgment-plan.json', spec)['sha256']
    monkeypatch.setenv('MAKE_MAGIC_REFERENCES_SHA256', pin)
    monkeypatch.setenv('MAKE_MAGIC_RUBRIC_SHA256', digest_pin)
    assert invoke('register', '--cohort', 'development')['rubric'] == digest_pin
    return digest_pin
