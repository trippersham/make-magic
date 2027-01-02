"""A verified exclusion needs a witness. No delivery and unknown are never success."""

from copy import deepcopy

import pytest

from tools.whole_card_grading import calibrate, check_probes, compare


def bench():
    return {
        'version': 'expectations-v1',
        'layer': 'graph',
        'subjects': ['one', 'two'],
        'checks': [
            {'id': 'p', 'source': 'one', 'expect': 'compatible', 'witness': 'a'},
            {'id': 'n', 'source': 'one', 'expect': 'incompatible', 'witness': 'b'},
            {'id': 'r', 'source': 'two', 'expect': 'conditional', 'witness': 'c'},
        ],
    }


def trial():
    return {
        'version': 'observations-v1',
        'layer': 'graph',
        'delivered': ['one', 'two'],
        'extras': [],
        'observations': [
            {'id': 'p', 'source': 'one', 'proof': 'a', 'status': 'compatible'},
            {'id': 'n', 'source': 'one', 'proof': 'b', 'status': 'incompatible'},
            {'id': 'r', 'source': 'two', 'proof': 'c', 'status': 'conditional'},
        ],
    }


def test_identical_compatibility_totals_do_not_hide_eligibility_inversion():
    candidate = trial()
    original = check_probes(bench(), candidate)
    assert original['intact'] == ['one', 'two']
    candidate['observations'][0]['status'] = 'incompatible'
    candidate['observations'][1]['status'] = 'compatible'
    candidate['observations'][2]['detail'] = 'independently verified alternate path'
    result = check_probes(bench(), candidate)
    assert result['intact'] == ['two']
    assert result['false_positives'] == ['n'] and result['missed'] == ['p']
    delta = compare(original, result)
    assert delta['lost'] == ['p'] and delta['broken_exclusions'] == ['n']
    assert delta['broken_cards'] == ['one'] and delta['changed_proofs'] == ['r']
    assert compare(result, original)['gained'] == ['p']


def test_never_fill_a_missing_answer_and_never_grade_unsupported_as_absence():
    answers = trial()
    answers['delivered'] = ['one']
    answers['observations'].pop()
    answers['observations'][1]['status'] = 'unsupported'
    result = check_probes(bench(), answers)
    assert result['intact'] == []
    assert result['passed'] == ['p'] and result['expected_positives'] == 2
    assert result['undelivered'] == ['two'] and result['blocked'] == ['n', 'r']
    assert result['passed_exclusions'] == []
    answers['observations'][0]['status'] = 'unknown'
    result = check_probes(bench(), answers)
    assert result['passed'] == [] and result['blocked'] == ['n', 'p', 'r']


def test_unresolved_extras_stay_distinct_from_verified_false_positives():
    candidate = trial()
    extra = {'source': 'one', 'id': 'unmapped', 'status': 'unjudged', 'proof': 'extra witness'}
    candidate['extras'] = [extra]
    result = check_probes(bench(), candidate)
    assert result['intact'] == ['two'] and result['unjudged'] == ['unmapped']
    assert result['false_positives'] == []
    extra['status'] = 'fabricated'
    result = check_probes(bench(), candidate)
    assert result['false_positives'] == ['unmapped'] and result['intact'] == ['two']


@pytest.mark.parametrize(
    'bad',
    [
        'legacy',
        'leak',
        'missing',
        'duplicate',
        'fabricated_proof',
        'swapped',
        'different_layer',
        'discarded',
        'extra',
        'repeat',
    ],
)
def test_cannot_silently_mix_sources_or_layers(bad):
    truth, observed = bench(), trial()
    match bad:
        case 'legacy':
            truth = {'Basic': {}, 'Linked': {}}
        case 'leak':
            truth = deepcopy(observed)
        case 'missing':
            observed['observations'].pop()
        case 'duplicate':
            observed['observations'].append(observed['observations'][0])
        case 'fabricated_proof':
            observed['observations'][0]['proof'] = ''
        case 'swapped':
            observed['observations'][0]['source'] = 'two'
        case 'different_layer':
            observed['layer'] = 'extraction'
        case 'discarded':
            observed['delivered'].pop()
        case 'extra':
            observed['observations'][1]['id'] = 'not-a-check'
        case 'repeat':
            observed['delivered'].append('two')
    with pytest.raises(ValueError):
        check_probes(truth, observed)


def test_historical_counts_have_no_semantic_channel():
    reports = {
        'operational': {'accepted': 0},
        'continuity': {'old_paths': 0},
        'semantic': check_probes(bench(), trial()),
    }
    reports['continuity']['old_paths'] += 10000
    assert check_probes(bench(), trial()) == reports['semantic']
    with pytest.raises(ValueError):
        check_probes(bench(), {**trial(), **reports['continuity']})


@pytest.mark.parametrize(
    'bad',
    ['mutation', 'unrestored', 'credit', 'missing', 'duplicate', 'block', 'renamed', 'unknown', 'wrong-diagnostic'],
)
def test_calibration_requires_healthy_original_detection_and_restoration(bad):
    rows = [
        {
            'id': 'a',
            'original': True,
            'restored': True,
            'detected': True,
            'reason': 'missing obligation',
            'diagnostics': [],
        },
        {
            'id': 'b',
            'original': False,
            'restored': True,
            'detected': False,
            'reason': 'unsupported',
            'diagnostics': ['gap'],
        },
    ]
    expected = {'a': {'original': True, 'diagnostics': []}, 'b': {'original': False, 'diagnostics': ['gap']}}
    assert calibrate(expected, rows) == {'detected': ['a'], 'blocked': ['b']}
    match bad:
        case 'mutation':
            rows[0]['detected'] = False
        case 'unrestored':
            rows[0]['restored'] = False
        case 'credit':
            rows[1]['detected'] = True
        case 'missing':
            rows.pop()
        case 'duplicate':
            rows.append(rows[0])
        case 'block':
            rows[0].update(original=False, detected=False)
        case 'renamed':
            rows[1]['id'] = 'c'
        case 'wrong-diagnostic':
            rows[1]['diagnostics'] = ['wrong']
        case 'unknown':
            rows[0]['original'] = None
    with pytest.raises(ValueError):
        calibrate(expected, rows)


def test_do_not_reuse_the_same_proof_for_two_claims():
    actual = trial()
    actual['observations'][1]['proof'] = 'a'
    with pytest.raises(ValueError, match='proof'):
        check_probes(bench(), actual)


def test_signed_changes_separate_new_fabrication_and_blocked_comparison():
    baseline = trial()
    baseline['observations'][0]['status'] = 'missing'
    changed = deepcopy(baseline)
    changed['extras'] = [{'source': 'one', 'id': 'invented', 'status': 'fabricated', 'proof': 'bad'}]
    changed['delivered'].remove('two')
    changed['observations'].pop()
    delta = compare(check_probes(bench(), baseline), check_probes(bench(), changed))
    assert delta['new_false_positives'] == ['invented']
    assert delta['lost'] == [] and delta['newly_blocked'] == ['r']
    assert delta['newly_undelivered'] == ['two']


def test_incompatible_negative_does_not_pass_an_absence_question():
    spec = bench()
    spec['checks'][1]['expect'] = 'absent'
    result = check_probes(spec, trial())
    assert result['failed_exclusions'] == ['n'] and result['intact'] == ['two']


def test_proof_must_come_from_the_reviewed_source_and_role():
    answers = trial()
    first, second = answers['observations'][:2]
    first['proof'], second['proof'] = second['proof'], first['proof']
    result = check_probes(bench(), answers)
    assert result['intact'] == ['two']
    assert result['crossed'] == ['n', 'p'] and 'p' not in result['passed']


def test_restored_exclusion_registered_even_when_source_already_broken():
    sample = trial()
    # The positive control is intact despite an unrelated defect on this source.
    sample['extras'] = [{'source': 'one', 'id': 'other', 'proof': 'other', 'status': 'fabricated'}]
    normal = check_probes(bench(), sample)
    assert 'one' not in normal['intact']
    sample['observations'][1]['status'] = 'compatible'
    assert compare(check_probes(bench(), sample), normal)['restored_exclusions'] == ['n']


def test_disk_replay_and_claims_moving_between_sources():
    import json

    candidate = trial()
    candidate['extras'] = [{'source': 'one', 'id': 'x', 'proof': 'foreign', 'status': 'fabricated'}]
    before = check_probes(bench(), candidate)
    disk = json.loads(json.dumps(before))
    assert compare(disk, before)['changed_proofs'] == []
    candidate['extras'][0]['source'] = 'two'
    delta = compare(disk, check_probes(bench(), candidate))
    assert delta['new_false_positives'] == ['x']


@pytest.mark.parametrize(
    'fault',
    [
        'intact',
        'passed',
        'passed_exclusions',
        'missing',
        'absent',
        'status',
        'silence',
        'proofs',
        'expected_positives',
        'expected_exclusions',
        'subjects',
    ],
)
def test_grading_control_requires_exact_inversion_and_surviving_siblings(monkeypatch, fault):
    from tools import whole_card_grading as grading

    spec = {'spec': bench(), 'lost': ['p'], 'invented': ['n']}
    trials = {name: trial() for name in ('original', 'equivalent', 'restored', 'narrowed', 'broadened')}
    trials['broadened']['observations'][1]['status'] = 'compatible'
    trials['narrowed']['observations'][0]['status'] = 'incompatible'
    grading.verify_replays(spec, trials)
    if fault in ('missing', 'absent'):
        trials['narrowed']['observations'][0]['status'] = fault
    elif fault == 'status':
        trials['broadened']['observations'][1]['status'] = 'conditional'
    else:

        def broken(spec, trial):
            result = check_probes(spec, trial)
            if fault == 'silence':
                if not trial['observations']:
                    result['intact'] = spec['subjects']
                return result
            result[fault] = ['one', 'two'] if fault == 'intact' else type(result[fault])()
            return result

        monkeypatch.setattr(grading, 'check_probes', broken)
    with pytest.raises(ValueError, match='calibration'):
        grading.verify_replays(spec, trials)


@pytest.mark.parametrize('status', ['unknown', 'missing', 'incompatible', 'unsupported', 'invalid'])
def test_a_source_with_no_evaluable_positive_cannot_supply_exclusion_evidence(status):
    answers = trial()
    answers['observations'][0]['status'] = status
    report = check_probes(bench(), answers)
    assert report['passed_exclusions'] == []
    assert report['passed'] == ['r']
    if status in ('missing', 'incompatible'):
        assert report['missed'] == ['p']
        assert report['blocked'] == ['n']
    else:
        assert report['blocked'] == ['n', 'p']
