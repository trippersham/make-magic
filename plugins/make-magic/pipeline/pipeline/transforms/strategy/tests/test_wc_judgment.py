"""A repeated wire request does not authorize reuse of the first answer's proof."""

import json
from copy import deepcopy
from hashlib import sha256

import pytest

from pipeline.transforms.strategy.tests.test_wc_grading import bench, trial
from pipeline.transforms.strategy.tests.test_wc_references import digest, store
from pipeline.transforms.strategy.tests.test_wc_release import REPLY
from tools.whole_card_grading import check_probes
from tools.whole_card_judgment import scorer_digest


def fixture():
    from tools import whole_card_judgment as judge

    questions = {'q1': {'key': 'one'}, 'q2': {'key': 'two'}, 'q3': {'key': 'one'}}
    plan = {
        'checks': [
            {
                **c,
                'control': 'p' if c['id'] == 'n' else None,
                'questions': ['q1' if c['source'] == 'one' else 'q2'],
                'test': 'Observe the submitted role.',
            }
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
        'evidence': {
            o['id']: {'receipt': receipts[o['source']], 'layer': 'graph', 'location': 'probe/' + o['id']}
            for o in answers['observations']
        },
        'extras_checked': ['one', 'two'],
    }
    return judge, book, questions, receipts, packet


def test_reusing_a_proof_on_a_different_repeat_cannot_certify_a_second_delivery():
    # The underlying single-layer grader has no delivery identity.
    assert check_probes(bench(), trial())['intact'] == ['one', 'two']
    judge, book, _, receipts, packet = fixture()
    report = judge.score(book, 'graph', ['one', 'two'], receipts, packet)
    assert report['complete'] == ['one']
    assert report['audit']['without_controls'] == ['q2']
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
    assert report['complete'] == []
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
    packet['evidence'].pop('r')
    packet['extras_checked'].remove('two')
    report = judge.score(book, 'graph', ['one', 'two'], receipts, packet)
    assert report['expected_positives'] == 2 and report['passed'] == ['p']
    assert report['complete'] == ['one'] and report['undelivered'] == ['two']
    assert report['passed_exclusions'] == ['n']


def register_study(work, monkeypatch, invoke):
    root = work.parent
    questions = json.loads((root / 'q.json').read_text())['questions']
    campaign = (root / 'campaign.json').read_bytes()
    from tools.whole_card_inventory import inventory

    panel = inventory(root)
    refs = {
        'format': 'reviewed-references-v2',
        'inventory': json.loads(campaign)['inventory'],
        'questions': json.loads(campaign)['questions']['sha256'],
        'scope': store(root, 'scope.json', {'context': [], 'audit': [q['id'] for q in questions]}),
        'linked': {
            'oracle_id': panel.linked,
            'document': REPLY,
            'sha256': digest(REPLY),
            'reviewer': 'independent',
            'evidence': 'The linked definition also draws two cards.',
        },
        'documents': dict.fromkeys(panel.inputs, REPLY),
        'reviews': {
            key: {
                'oracle_id': card['oracle_id'],
                'source_reviewer': 'first',
                'reviewer': 'independent',
                'sha256': digest(REPLY),
                'extras': [],
                'decisions': {
                    q['id']: {'status': 'supported', 'evidence': q['evidence'], 'reason': 'Reviewed declared subject'}
                    for q in questions
                    if q['key'] == key
                },
            }
            for key, card in panel.inputs.items()
        },
    }
    pin = store(root, 'references.json', refs)['sha256']
    checks = []
    for q in questions:
        uid = q['id']
        positive = {
            'id': uid + '/yes',
            'source': q['key'],
            'questions': [uid],
            'expect': 'compatible',
            'calibration': {'expected': True, 'original': True, 'changed': False, 'restored': True},
            'witness': q['citations'][0],
            'test': 'Resolve the selected object independently',
        }
        checks.append(positive)
        checks.append(
            dict(
                positive,
                id=uid + '/other',
                expect='incompatible',
                calibration={'expected': False, 'original': False, 'changed': True, 'restored': False},
                witness=positive['witness'] + '/other',
                control=uid + '/yes',
                test='Reject a different object.',
            )
        )
    book = {
        'checks': checks,
        'audit': {q['id']: {'source': q['key'], 'test': q['evidence']} for q in questions},
        'context': {},
    }
    spec = {
        'version': 'judgment-plan-v2',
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


def test_unproven_positive_cannot_launder_exclusions_or_hide_a_false_positive():
    judge, book, _, receipts, packet = fixture()
    yes, no, _ = packet['observations']['observations']
    for failure in ('unknown', 'missing', 'invalid', 'incompatible'):
        yes['status'] = failure
        result = judge.score(book, 'graph', ['one'], receipts, packet)
        assert result['passed_exclusions'] == []
        assert 'n' in result['blocked']
    no['status'] = 'compatible'
    assert judge.score(book, 'graph', ['one'], receipts, packet)['false_positives'] == ['n']


@pytest.mark.parametrize('bad', ['duplicate', 'foreign', 'extra', 'placeholder', 'repeat'])
def test_verify_full_review_before_filtering_to_cohort(bad):
    judge, book, questions, receipts, packet = fixture()
    actual = packet['observations']
    if bad == 'duplicate':
        book.checks.append(book.checks[0].model_copy(update={'id': 'clone', 'witness': 'fresh'}))
    if bad == 'foreign':
        actual['observations'].append(dict(actual['observations'][0], source='foreign', id='fresh'))
    if bad == 'extra':
        actual['extras'].append({'id': 'other', 'source': 'foreign', 'status': 'fabricated', 'proof': 'x'})
    if bad == 'placeholder':
        actual['observations'][0]['detail'] = '?'
    if bad == 'repeat':
        packet['receipts']['one'] = receipts['one'] = '7' * 64
    with pytest.raises(ValueError):
        book.verify(questions)
        judge.score(book, 'graph', ['one'], receipts, packet)


def test_authored_obligations_need_supported_suppliers_independent_of_probe_counts():
    judge, original, questions, receipts, packet = fixture()
    packet['observations']['layer'] = 'extraction'
    for item in packet['evidence'].values():
        item['layer'] = 'extraction'
    q = dict(questions, q4={'key': 'one', 'depends': ['q3']})
    checks = {
        'q3': {'source': 'one', 'test': 'Grant is conditional'},
        'q4': {'source': 'one', 'test': 'Condition does not target', 'depends': ['q3']},
    }
    book = judge.Rubric.model_validate(dict(original.model_dump(), context={}, audit=checks))
    book.verify(q)
    packet['findings'] = {key: {'status': 'supported', 'detail': 'Inspect printed clause ' + key} for key in checks}
    for key in checks:
        packet['evidence'][key] = {'receipt': receipts['one'], 'layer': 'extraction', 'location': 'consumer/' + key}

    def result():
        return judge.score(book, 'extraction', ['one', 'two'], receipts, packet)

    assert result()['complete'] == ['one', 'two']
    packet['findings']['q3']['status'] = 'unresolved'
    value = result()
    assert value['complete'] == ['two'] and value['passed'] == ['p', 'r']
    assert value['audit']['dependent'] == ['q4']
    assert value['audit']['unresolved'] == ['q3']
    assert value['blocked'] == [] and value['passed_exclusions'] == ['n']
    del book.audit['q4'].depends[:]
    with pytest.raises(ValueError, match='depend'):
        book.verify(q)


def test_unpaired_deliveries_cannot_earn_case_gains():
    judge, book, _, receipts, packet = fixture()
    after = judge.score(book, 'graph', ['one', 'two'], receipts, packet)
    packet['receipts'] = {}
    packet['evidence'] = {}
    packet['extras_checked'] = []
    packet['observations'].update(delivered=[], observations=[])
    before = judge.score(book, 'graph', ['one', 'two'], {}, packet)
    changes = judge.compare(before, after)
    assert changes['gained'] == changes['restored_exclusions'] == []
    assert changes['new_deliveries'] == ['one', 'two']
    assert changes['paired_sources'] == []


def test_duplicate_with_a_different_label_is_rejected_by_the_crosswalk():
    _judge, book, questions, _, _ = fixture()
    book.checks.append(book.checks[0].model_copy(update={'id': 'clone', 'witness': 'fresh'}))
    with pytest.raises(ValueError, match='repeated'):
        book.verify(questions)


def test_same_witness_cannot_simultaneously_prove_either_polarity():
    judge, book, _, receipts, packet = fixture()
    packet['evidence']['n'] = packet['evidence']['p']
    with pytest.raises(ValueError, match='distinct'):
        judge.score(book, 'graph', ['one', 'two'], receipts, packet)


def test_additional_observations_need_unique_evidence():
    judge, book, _, receipts, packet = fixture()
    for uid in ('first', 'second'):
        packet['observations']['extras'].append(
            {'id': uid, 'source': 'one', 'status': 'fabricated', 'proof': 'unexpected ' + uid}
        )
        packet['evidence'][uid] = {'location': 'extra/0', 'receipt': receipts['one'], 'layer': 'graph'}
    with pytest.raises(ValueError, match='distinct'):
        judge.score(book, 'graph', ['one'], receipts, packet)
    packet['evidence']['second']['location'] = 'extra/1'
    assert judge.score(book, 'graph', ['one'], receipts, packet)['false_positives'] == ['first', 'second']


def test_source_obligation_requires_a_real_observation():
    judge, original, questions, receipts, packet = fixture()
    book = judge.Rubric.model_validate(
        {
            **original.model_dump(),
            'context': {},
            'audit': {'q3': {'source': 'one', 'test': 'Independently verify tap.'}},
        }
    )
    book.verify(questions)
    packet['findings'] = {'q3': {'status': 'supported', 'detail': '?'}}
    packet['evidence']['q3'] = {'location': 'probe/details/3', 'receipt': receipts['one'], 'layer': 'graph'}
    for detail in ['?', 'supported', 'q3']:
        packet['findings']['q3']['detail'] = detail
        with pytest.raises(ValueError, match='explain'):
            judge.score(book, 'graph', ['one'], receipts, packet)
    packet['findings']['q3']['detail'] = 'The activated payment supplies one self-tap.'
    scored = judge.score(book, 'graph', ['one'], receipts, packet)
    assert scored['audit']['untested'] == ['q3'] and scored['complete'] == []
    assert scored['audit']['without_controls'] == ['q3']


def record_execution(work, judgments):
    """Supply the independently measured fixture, with a separate record for each arm and receipt."""
    arms = {}
    for arm, review in judgments['graph'].items():
        arms[arm] = {
            row['id']: {
                'receipt': review['receipts'][row['source']],
                'source': row['source'],
                'witness': row['proof'],
                'location': review['evidence'][row['id']]['location'],
                'observed': not row['id'].endswith('/other'),
            }
            for row in review['observations']['observations']
        }
    raw = json.dumps({'registration': judgments['registration'], 'arms': arms}).encode()
    pin = sha256(raw).hexdigest()
    (work / f'graph-{pin}.json').write_bytes(raw)
    judgments['execution'] = pin


@pytest.mark.parametrize(
    ('change', 'reason'),
    [
        ('partial', 'independent review'),
        ('context', 'independent scope'),
        ('exclusion', 'exclusion controls'),
        ('mutation', 'working reference'),
        ('restoration', 'working reference'),
    ],
)
def test_registration_preserves_independent_scope_and_requires_sensitive_controls(
    tmp_path, monkeypatch, change, reason
):
    from pipeline.transforms.strategy.tests.test_wc_questions import fixture as questions_fixture
    from tools.whole_card_judgment import register

    panel, questions = questions_fixture(tmp_path)
    work = tmp_path / 'work'
    work.mkdir()
    (work / 'requests.json').write_bytes(b'{}')
    index = {q['id']: q for q in questions['questions']}
    (tmp_path / 'q.json').write_text(json.dumps(questions))
    (tmp_path / 'campaign.json').write_text(json.dumps({'inventory': panel.digest, 'questions': {'sha256': '1' * 64}}))

    def exercise(*_args):
        path = tmp_path / 'judgment-plan.json'
        book = json.loads(path.read_text())
        if change == 'partial':
            book['references'] = store(tmp_path, 'references.json', {'format': 'reviewed-references-v1'})['sha256']
        elif change == 'context':
            uid = next(iter(index))
            for layer in ('graph', 'extraction'):
                rubric = book[layer]
                del rubric['audit'][uid]
                rubric['context'][uid] = 'Retire a hard example.'
                rubric['checks'] = [p for p in rubric['checks'] if uid not in p['questions']]
        elif change == 'exclusion':
            book['graph']['checks'].pop()
        else:
            key = 'changed' if change == 'mutation' else 'restored'
            book['graph']['checks'][0]['calibration'][key] = change == 'mutation'
        pin = store(tmp_path, 'judgment-plan.json', book)['sha256']
        register(tmp_path, work, index, pin=pin, references=book['references'], create=True)
        pytest.fail('Accepted an incomplete release')

    with pytest.raises(ValueError, match=reason):
        register_study(work, monkeypatch, exercise)
    assert not (work / 'scoring.json').exists()
