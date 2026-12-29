"""Exercise the reviewed scorecard without reinterpreting archived semantic-v1 grades."""

import json
from copy import deepcopy

import pytest

from pipeline.transforms.strategy.tests.test_wc_grading import bench, trial
from pipeline.transforms.strategy.tests.test_wc_judgment import fixture
from tools.whole_card_grading import compare, grade
from tools.whole_card_inventory import Panel
from tools.whole_card_judgment import Obligation, Registration, judge_campaign, score


def test_unresolved_or_undelivered_positives_stay_in_recall():
    _, book, _, receipts, packet = fixture()
    actual = packet['observations']
    actual['observations'][-1]['status'] = 'unknown'
    report = score(book, 'graph', ['one', 'two'], receipts, packet)
    assert report['recall'] == 1
    assert report['scorecard']['recall'] == 0.5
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
    assert empty['recall'] is None
    view = empty['scorecard']
    assert view['recall'] == 0
    assert view['precision'] is None and view['precision_lower_bound'] is None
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
    assert failed['precision'] == 0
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
    assert report['precision'] == 1 / 3
    view = report['scorecard']
    assert view['precision_lower_bound'] == 1 / 4
    assert view['precision'] == 1 / 3 and view['recall'] == 0.5
    counts = view['counts']
    assert (counts['adjudicated'], counts['false_positives'], counts['unjudged'], counts['emitted']) == (3, 2, 1, 4)
    assert view['cards']['one']['extras'] == {'x': 'fabricated', 'y': 'unjudged'}
    assert counts['complete'] == 0
    actual['observations'][0]['status'] = 'missing'
    actual['extras'].pop(0)
    del packet['evidence']['x']
    only = score(book, 'graph', ['one'], receipts, packet)['scorecard']
    assert only['precision'] is None and only['precision_lower_bound'] == 0


def test_audit_and_extra_review_gate_completion_without_inflating_probe_counts():
    _, book, index, receipts, packet = fixture()
    book.context.clear()
    for key, dependencies in [('q3', []), ('q4', ['q3'])]:
        book.audit[key] = Obligation(source='one', test='verify supplier', depends=dependencies)
        packet.setdefault('findings', {})[key] = {'status': 'supported', 'detail': 'verified supplier ' + key}
        packet['evidence'][key] = {'receipt': receipts['one'], 'layer': 'graph', 'location': 'review/' + key}
    book.verify({**index, 'q4': {'key': 'one', 'depends': ['q3']}})

    def assess():
        return score(book, 'graph', list(receipts), receipts, packet)

    healthy = assess()
    packet['findings']['q3']['status'] = 'unresolved'
    packet['extras_checked'].remove('two')
    result = assess()
    assert result['scorecard']['recall'] == 1
    view = result['scorecard']
    assert view['cards']['one']['audit'] == {'q3': 'unresolved', 'q4': 'blocked'}
    assert view['counts']['audit'] == {
        'total': 2,
        'proved': 0,
        'unresolved': 1,
        'blocked': 1,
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


def test_archived_grade_stays_readable_and_does_not_claim_a_review():
    original = grade(bench(), trial())
    assert original['version'] == 'semantic-v1' and 'scorecard' not in original
    archived = json.loads(json.dumps(original))
    assert 'scorecard' not in compare(archived, original)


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
    assert all(r['scorecard']['recall'] == 0.5 for r in graph['reports'].values())
    assert result['graph']['original']['reports']['candidate-1']['scorecard']['recall'] == 0
    assert result['graph']['promoted']['reports']['candidate-1']['scorecard']['recall'] == 1
    extraction = result['extraction']['all']['changes'][pair]['scorecard']
    assert extraction['changed_proofs'] == ['p'] and extraction['lost_witnesses'] == []
    assert extraction['complete_both'] == ['one', 'two']
    arms = json.loads(json.dumps(result['extraction']['all']['reports']))
    replay = compare(arms['baseline-1'], arms['candidate-1'])
    assert replay['scorecard'] == extraction
