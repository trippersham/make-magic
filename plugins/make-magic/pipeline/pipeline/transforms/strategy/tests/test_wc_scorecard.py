"""Keep partial evidence visible without inferring population accuracy from a sample."""

import json
from copy import deepcopy

import pytest

from pipeline.transforms.strategy.tests.test_wc_grading import bench, trial
from pipeline.transforms.strategy.tests.test_wc_judgment import fixture
from tools.whole_card_grading import check_probes, compare
from tools.whole_card_inventory import Panel
from tools.whole_card_judgment import Obligation, Registration, judge_campaign, score


def test_unresolved_or_undelivered_positives_remain_in_the_inventory():
    _, book, _, receipts, packet = fixture()
    actual = packet['observations']
    actual['observations'][-1]['status'] = 'unknown'
    report = score(book, 'graph', ['one', 'two'], receipts, packet)
    assert report['passed'] == ['p'] and report['blocked'] == ['r']
    counts = report['scorecard']['counts']
    assert counts['positives'] == {
        'total': 2,
        'proved': 1,
        'unresolved': 1,
        'contradicted': 0,
        'missing': 0,
        'blocked': 0,
    }
    assert counts['exclusions']['proved'] == 1
    assert counts['complete'] == 1

    packet.update(receipts={}, extras_checked=[], evidence={})
    actual.update(delivered=[], observations=[])
    empty = score(book, 'graph', ['one', 'two'], {}, packet)
    assert empty['undelivered'] == ['one', 'two']
    view = empty['scorecard']
    assert view['counts']['emitted'] == view['counts']['adjudicated'] == 0
    assert view['counts']['positives']['blocked'] == 2
    assert view['counts']['exclusions']['blocked'] == 1
    assert not view['cards']['two']['delivered']
    delta = compare(empty, report)
    assert delta['gained'] == [] and delta['scorecard']['paired']['positives'] == 0


@pytest.mark.parametrize(
    ('status', 'outcome'),
    [('missing', 'missing'), ('incompatible', 'contradicted'), ('invalid', 'blocked'), ('unsupported', 'blocked')],
)
def test_a_broken_positive_withholds_the_exclusion_without_hiding_false_claims(status, outcome):
    _, book, _, receipts, packet = fixture()
    yes, no, _ = packet['observations']['observations']
    yes['status'] = status
    report = score(book, 'graph', ['one'], receipts, packet)
    assert report['scorecard']['counts']['positives'][outcome] == 1
    card = report['scorecard']['cards']['one']
    assert card['positives'] == {'p': outcome}
    assert card['exclusions'] == {'n': 'blocked'} and not card['complete']
    assert report['withheld_exclusions'] == ['n']
    no['status'] = 'compatible'
    failed = score(book, 'graph', ['one'], receipts, packet)['scorecard']
    assert failed['counts']['exclusions']['contradicted'] == 1
    assert failed['counts']['false_positives'] == 1
    yes['status'], no['status'] = 'compatible', 'incompatible'
    assert score(book, 'graph', ['one'], receipts, packet)['scorecard']['cards']['one']['complete']


def test_emission_denominators_include_wrong_positives_and_distinguish_unjudged_extras():
    _, book, _, receipts, packet = fixture()
    actual = packet['observations']
    actual['observations'][2]['status'] = 'compatible'  # the expected result is conditional
    for uid, status in [('x', 'fabricated'), ('y', 'unjudged')]:
        actual['extras'].append({'source': 'one', 'id': uid, 'proof': uid, 'status': status})
        packet['evidence'][uid] = {'receipt': receipts['one'], 'layer': 'graph', 'location': 'extra/' + uid}
    report = score(book, 'graph', list(receipts), receipts, packet)
    assert report['false_positives'] == ['r', 'x']
    view = report['scorecard']
    assert view['counts']['positives']['proved'] == 1
    counts = view['counts']
    assert (counts['adjudicated'], counts['false_positives'], counts['unjudged'], counts['emitted']) == (3, 2, 1, 4)
    assert view['cards']['one']['extras'] == {'x': 'fabricated', 'y': 'unjudged'}
    assert counts['complete'] == 0
    actual['observations'][0]['status'] = 'missing'
    actual['extras'].pop(0)
    del packet['evidence']['x']
    only = score(book, 'graph', ['one'], receipts, packet)['scorecard']
    assert only['counts']['adjudicated'] == 0 and only['counts']['unjudged'] == 1


def test_audit_and_extra_review_gate_completion_without_inflating_probe_counts():
    _, book, index, receipts, packet = fixture()
    packet['observations']['layer'] = 'extraction'
    for item in packet['evidence'].values():
        item['layer'] = 'extraction'
    book.context.clear()
    for key, dependencies in [('q3', []), ('q4', ['q3'])]:
        book.audit[key] = Obligation(source='one', test='verify supplier', depends=dependencies)
        packet.setdefault('findings', {})[key] = {'status': 'supported', 'detail': 'verified supplier ' + key}
        packet['evidence'][key] = {'receipt': receipts['one'], 'layer': 'extraction', 'location': 'review/' + key}
    book.verify({**index, 'q4': {'key': 'one', 'depends': ['q3']}})

    def assess():
        return score(book, 'extraction', list(receipts), receipts, packet)

    healthy = assess()
    packet['findings']['q3']['status'] = 'unresolved'
    packet['extras_checked'].remove('two')
    result = assess()
    assert result['scorecard']['counts']['positives']['proved'] == 2
    view = result['scorecard']
    assert view['cards']['one']['audit'] == {'q3': 'unresolved', 'q4': 'blocked'}
    assert view['counts']['audit'] == {
        'total': 2,
        'proved': 0,
        'unresolved': 1,
        'blocked': 1,
        'untested': 0,
        'unverified': 0,
        'contradicted': 0,
        'missing': 0,
    }
    assert view['counts']['positives']['total'] == 2
    assert not view['cards']['two']['extras_checked'] and view['counts']['complete'] == 0
    assert compare(healthy, result)['scorecard']['lost_audit'] == ['q3', 'q4']
    packet['extras_checked'].append('two')
    packet['findings']['q3']['status'] = 'supported'
    assert assess() == healthy
    book.audit['q4'].test = 'verify a different supplier'
    with pytest.raises(ValueError, match='rubric'):
        compare(healthy, assess())


def test_archived_scores_cannot_enter_a_witness_comparison():
    original = check_probes(bench(), trial())
    assert original['version'] == 'probe-evidence-v1' and 'complete' not in original
    archived = json.loads(json.dumps(original))
    assert 'scorecard' not in compare(archived, original)
    archived['version'] = 'semantic-v1'
    with pytest.raises(ValueError, match='comparison'):
        compare(archived, original)


def test_campaign_reports_each_lost_witness_even_with_flat_totals_and_new_proof():
    _, rubric, _, receipts, packet = fixture()
    panel = Panel({'one': {}, 'two': {}}, ('one',), ('two',), (), 'linked', 'panel')
    pin = '0' * 64
    book = Registration(
        version='judgment-plan-v2',
        campaign=pin,
        references=pin,
        requests=pin,
        scorer=pin,
        graph=rubric,
        extraction=rubric,
    )
    ledger = {'baseline-1': receipts, 'candidate-1': {'one': '3' * 64, 'two': '4' * 64}}
    judgments = {'version': 'judgments-v2', 'registration': pin, 'graph': {}, 'extraction': {}}
    for layer in ('graph', 'extraction'):
        for name, ids in ledger.items():
            review = deepcopy(packet)
            review['receipts'] = ids
            review['observations']['layer'] = layer
            for item in review['observations']['observations']:
                review['evidence'][item['id']].update(layer=layer, receipt=ids[item['source']])
            judgments[layer][name] = review
    baseline, candidate = judgments['graph'].values()
    baseline['observations']['observations'][2]['status'] = 'missing'
    candidate['observations']['observations'][0]['status'] = 'unsupported'
    judgments['extraction']['candidate-1']['evidence']['p']['location'] = 'alternate/0'
    result = judge_campaign(panel, book, ledger, registration=pin, judgments=judgments)
    pair = 'baseline-1/candidate-1'
    graph = result['graph']['all']
    delta = graph['changes'][pair]
    assert delta['gained'] == ['r'] and delta['lost'] == []
    assert delta['scorecard']['lost_witnesses'] == ['n', 'p']
    assert delta['scorecard']['paired'] == {'cards': 2, 'positives': 2, 'exclusions': 1, 'audit': 0}
    assert delta['scorecard']['complete_both'] == []
    assert all(r['scorecard']['counts']['positives']['proved'] == 1 for r in graph['reports'].values())
    assert result['graph']['original']['reports']['candidate-1']['scorecard']['counts']['positives']['proved'] == 0
    assert result['graph']['promoted']['reports']['candidate-1']['scorecard']['counts']['positives']['proved'] == 1
    extraction = result['extraction']['all']['changes'][pair]['scorecard']
    assert extraction['changed_proofs'] == ['p'] and extraction['lost_witnesses'] == []
    assert extraction['complete_both'] == ['one', 'two']
    arms = json.loads(json.dumps(result['extraction']['all']['reports']))
    replay = compare(arms['baseline-1'], arms['candidate-1'])
    assert replay['scorecard'] == extraction
    assert arms['candidate-1']['registration'] == pin
    with pytest.raises(ValueError, match='comparison'):
        compare(arms['baseline-1'], arms['candidate-1'] | {'registration': 'a' * 64})


def test_case_subset_cannot_publish_semantic_rates_or_silent_coverage():
    _, book, _, receipts, packet = fixture()
    packet['observations']['observations'][-1]['status'] = 'unknown'
    report = score(book, 'graph', list(receipts), receipts, packet)
    for section in (report, report['scorecard']):
        assert {'precision', 'recall', 'coverage', 'precision_lower_bound'}.isdisjoint(section)
    assert report['passed'] == ['p']
    assert report['blocked'] == ['r']
    assert report['scorecard']['cards']['two']['positives'] == {'r': 'unresolved'}


def test_supported_review_without_an_executed_question_stays_open():
    _, book, index, receipts, packet = fixture()
    book.context.clear()
    book.audit['q3'] = Obligation(source='one', test='Remove the untap payment and restore it.')
    book.verify(index)
    packet['findings'] = {'q3': {'status': 'supported', 'detail': 'Review reports the price as correct.'}}
    packet['evidence']['q3'] = {'receipt': receipts['one'], 'layer': 'graph', 'location': 'review/q3'}
    report = score(book, 'graph', list(receipts), receipts, packet)
    assert 'one' not in report['complete']
    assert report['audit']['untested'] == ['q3']
    assert report['scorecard']['cards']['one']['audit'] == {'q3': 'untested'}
    assert report['passed'] == ['p', 'r'] and report['passed_exclusions'] == ['n']


def test_one_registered_control_cannot_certify_an_unrelated_claim_or_a_failed_probe():
    judge, book, index, receipts, packet = fixture()
    book.audit['q1'] = Obligation(source='one', test='Prove bounded eligibility and the exclusion.')
    book.verify(index)
    packet['findings'] = {'q1': {'status': 'supported', 'detail': 'Both roles were reviewed.'}}
    packet['evidence']['q1'] = {'receipt': receipts['one'], 'layer': 'graph', 'location': 'review/q1'}

    runs = {}
    for case, value in zip(book.checks[:2], [True, False], strict=True):
        case.calibration = judge.Calibration(expected=value, original=value, changed=not value, restored=value)
        runs[case.id] = judge.Exercise(
            source='one', witness=case.witness, receipt=receipts['one'], location='probe/' + case.id, observed=value
        )

    def check():
        return score(book, 'graph', ['one'], receipts, packet, exercises=runs)

    result = check()
    assert result['audit']['supported'] == ['q1']
    assert result['complete'] == ['one']
    yes, no, _ = packet['observations']['observations']
    for row in [yes, no]:
        before = row['status']
        row['status'] = 'unknown'
        failed = check()
        assert not failed['audit']['supported'] and failed['audit']['dependent'] == ['q1']
        assert not failed['complete']
        assert compare(result, failed)['scorecard']['lost_audit'] == ['q1']
        row['status'] = before
        assert check() == result
    for bad in [1, None, False]:
        runs['p'].observed = bad
        assert check()['audit']['unverified'] == ['q1']
    runs['p'].observed = True
    for field, value in [('receipt', '7' * 64), ('source', 'two'), ('location', 'probe/n'), ('witness', 'b')]:
        original = runs['p']
        runs['p'] = original.model_copy(update={field: value})
        with pytest.raises(ValueError, match='Graph replay changed'):
            check()
        runs['p'] = original
    assert check() == result
    # A positive alone cannot attest to an exclusion.
    del runs['n']
    book.checks.remove(book.checks[1])
    packet['observations']['observations'].remove(no)
    del packet['evidence']['n']
    assert check()['audit']['untested'] == ['q1']
    with pytest.raises(ValueError, match='Untested'):
        judge.require_dispositions({'graph': {'all': {'reports': {'arm': check()}, 'changes': {}}}}, {})


def test_positive_only_source_never_passes_graph_clearance():
    judge, book, _, receipts, packet = fixture()
    report = score(book, 'graph', ['two'], receipts, packet)
    assert not report['complete'] and report['audit']['without_controls'] == ['q2']
    with pytest.raises(ValueError, match='Untested'):
        judge.require_dispositions({'graph': {'all': {'reports': {'arm': report}, 'changes': {}}}}, {})


def test_a_manual_finding_requires_replay_of_the_same_receipt_and_both_controls():
    judge, book, index, receipts, packet = fixture()
    book.audit['q1'] = Obligation(source='one', test='Verify eligibility and the wrong owner.')
    book.verify(index)
    packet['findings'] = {'q1': {'status': 'supported', 'detail': 'Reviewed the eligible recipient.'}}
    packet['evidence']['q1'] = {'receipt': receipts['one'], 'layer': 'graph', 'location': 'review/q1'}
    manual = score(book, 'graph', ['one'], receipts, packet)
    assert not manual['complete'] and not manual['audit']['supported']
    assert manual['audit']['unverified'] == ['q1']
    assert manual['unverified_probes'] == ['n', 'p']
    with pytest.raises(ValueError, match='Incomplete'):
        judge.require_dispositions({'graph': {'all': {'reports': {'arm': manual}, 'changes': {}}}}, {})


def test_unknown_pressure_results_cannot_clear_the_next_cohort():
    judge, book, _, receipts, packet = fixture()
    for row in packet['observations']['observations']:
        row['status'] = 'unknown'
    report = score(book, 'graph', ['one'], receipts, packet)
    assert not report['proofs']
    with pytest.raises(ValueError, match='Incomplete'):
        judge.require_dispositions({'graph': {'all': {'reports': {'arm': report}, 'changes': {}}}}, {})
