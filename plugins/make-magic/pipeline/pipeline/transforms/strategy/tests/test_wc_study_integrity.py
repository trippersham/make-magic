"""Only the reviewed sources, held decisions and complete producer contracts may take part."""

from hashlib import sha256

import pytest

from pipeline.transforms.strategy.tests.test_wc_cli import study_args
from pipeline.transforms.strategy.tests.test_wc_current import store
from tools import whole_card_requests as requests
from tools.whole_card import main
from tools.whole_card_inventory import sealed


def reviewed(folder, monkeypatch, *, prior=(34, 53)):
    work, cards, args = study_args(folder, monkeypatch)
    pair = requests.approved_pair(folder, work)
    actual = requests.freeze(cards)
    delivery = sealed(folder, pair['delivery'])
    old = requests.load_bundle(folder / 'control.json.gz', delivery['baseline']['sha256'])
    old.extraction, old.derivation = prior
    bundle = requests.packed(old)
    (folder / 'baseline.gz').write_bytes(bundle)
    delivery['baseline'] = {'path': 'baseline.gz', 'sha256': sha256(bundle).hexdigest()}
    pair['delivery'] = store(folder, 'delivery2.json', delivery)
    pins = sealed(folder, pair['control'])
    pair['control'] = store(folder, 'control2.json', dict(pins, extraction=old.extraction, derivation=old.derivation))

    def identity(b):
        return {'contract': b.contract, 'extraction': b.extraction, 'derivation': b.derivation}

    cohort = {
        'version': 'paired-v2',
        'baseline': identity(old),
        'candidate': identity(actual),
        'pressure': ['b'],
        'gold': list(cards),
        'held': {'b': ['b-fact']},
    }
    pair['cohorts'] = store(folder, 'cohorts.json', cohort)
    monkeypatch.setenv('MAKE_MAGIC_PAIRED_SHA256', store(folder, 'paired.json', pair)['sha256'])
    return work, cards, pair, args


def test_pinned_author_reads_the_approved_control_and_rejects_relabeling(tmp_path, monkeypatch):
    _work, cards, pair, _ = reviewed(tmp_path, monkeypatch)
    base, settings, _ = requests.approved_author(tmp_path, pair, cards)
    assert (base.extraction, base.derivation, settings.repeats) == (34, 53, 2)
    manifest = sealed(tmp_path, pair['cohorts'])
    for field, wrong in [('extraction', 33), ('derivation', 46), ('contract', '0' * 64)]:
        bad = manifest | {'baseline': manifest['baseline'] | {field: wrong}}
        pair['cohorts'] = store(tmp_path, 'altered.json', bad)
        with pytest.raises(ValueError, match='control'):
            requests.approved_author(tmp_path, pair, cards)


@pytest.mark.parametrize('limit', [(), ('--limit', '0'), ('--limit', '-1'), ('--limit', '5')])
def test_new_calls_require_an_explicit_bounded_limit(tmp_path, limit):
    with pytest.raises(SystemExit) as exc:
        main(
            [
                '--workspace',
                str(tmp_path),
                '--evidence',
                str(tmp_path),
                'paired',
                '--cohort',
                'pressure',
                '--live',
                *limit,
            ]
        )
    assert exc.value.code == 2


@pytest.mark.parametrize(
    'change',
    [
        {'pressure': ['b', 'b']},
        {'pressure': ['absent']},
        {'gold': ['a', 'c']},
        {'gold': ['a', 'a', 'c']},
        {'held': {'other': ['a']}},
        {'held': {'b': []}},
        {'pressure': []},
    ],
)
def test_invalid_subjects_or_hold_registration_never_expose_requests(tmp_path, monkeypatch, change):
    work, _cards, pair, args = reviewed(tmp_path, monkeypatch)
    config = sealed(tmp_path, pair['cohorts'])
    pair['cohorts'] = store(tmp_path, 'changed.json', config | change)
    monkeypatch.setenv('MAKE_MAGIC_PAIRED_SHA256', store(tmp_path, 'paired.json', pair)['sha256'])
    with pytest.raises(ValueError, match=r'cohort|held|pressure'):
        main([*args, 'prepare', '--dry-run'])
    assert not (work / 'requests.json').exists()


def test_cohort_may_register_holds_but_cannot_reclassify_or_drop_them(tmp_path, monkeypatch):
    _work, cards, pair, _args = reviewed(tmp_path, monkeypatch)
    plan = requests.cohorts(tmp_path, pair, cards)
    assert plan
    report = {
        'held': ['b'],
        'reviews': {'b': {'wire': 'valid', 'decisions': {'b-fact': 'gap', 'b-other': 'supported'}}},
    }
    plan.check_reviews(report)
    for key in ['b-other', 'b-fact']:
        report['reviews']['b']['decisions'][key] = 'disputed' if key == 'b-other' else 'supported'
        with pytest.raises(ValueError, match='held'):
            plan.check_reviews(report)


def test_filtered_dispatch_never_visits_the_next_cohort(tmp_path, monkeypatch):
    from pipeline.transforms.strategy.tests.test_wc_dispatch_resume import fresh
    from pipeline.transforms.strategy.tests.test_wc_requests import fixtures, settings
    from tools import whole_card_dispatch as dispatch
    from tools.mechanical_capture import Capture

    cards = fixtures()
    author = requests.freeze(cards)
    protocol = settings().model_copy(update={'model': 'fixture'})

    def slots():
        return requests.schedule(cards, author, author, protocol)

    monkeypatch.setattr(dispatch, 'identify_cli', lambda: {'executable': 'offline', 'version': 'fixture'})
    calls = []

    def send(_author, prompt, _schema):
        calls.append(prompt)
        return fresh(len(calls))

    monkeypatch.setattr(dispatch, 'request_receipt', send)

    def batch(limit=4):
        return dispatch._dispatch(tmp_path, protocol, slots, limit, subjects={'Second'})

    assert batch(1)['remaining'] == 3
    assert batch()['remaining'] == 0 and len(calls) == 4
    assert batch()['delivered'] == 4 and len(calls) == 4
    assert calls == [author.prompts['Second']] * 4
    data = Capture(tmp_path / 'capture.db').reconcile(slots())
    assert len(data) == 12 and all(bool(v) == (key == 'Second') for (_, key), v in data.items())
    assert dispatch._dispatch(tmp_path, protocol, slots, 4)['remaining'] == 4
    with pytest.raises(ValueError, match='cohort'):
        dispatch._dispatch(tmp_path, protocol, slots, 1, subjects={'missing'})
    assert len(calls) == 8


def test_campaign_never_dispatches_a_self_consistent_alternate_candidate(tmp_path, monkeypatch):
    work, _cards, pair, args = reviewed(tmp_path, monkeypatch)
    manifest = sealed(tmp_path, pair['cohorts'])
    manifest['candidate']['contract'] = '1' * 64
    pair['cohorts'] = store(tmp_path, 'altered.json', manifest)
    monkeypatch.setenv('MAKE_MAGIC_PAIRED_SHA256', store(tmp_path, 'paired.json', pair)['sha256'])
    with pytest.raises(ValueError, match='candidate'):
        main([*args, 'prepare', '--dry-run'])
    assert not (work / 'requests.json').exists()


def test_all_arms_and_the_probe_reserve_their_sessions(tmp_path):
    from pipeline.transforms.strategy.tests.test_wc_dispatch_resume import fresh
    from tools.mechanical_capture import Capture, CaptureError
    from tools.whole_card_dispatch import other_sessions

    def create(where):
        where.mkdir(parents=True)
        db = Capture(where / 'capture.db')
        db.create([('provider', 'smoke', b'one')], model='fixture', effort='high')
        db.capture('provider', 'smoke', b'one', lambda _: fresh(5))

    create(tmp_path / 'baseline' / 'provider')
    assert other_sessions(tmp_path, tmp_path, strict=True) == {fresh(5).session}
    create(tmp_path / 'provider')
    with pytest.raises(CaptureError, match='Duplicate'):
        other_sessions(tmp_path, tmp_path, strict=True)
    assert other_sessions(tmp_path, tmp_path / 'provider', strict=True) == {fresh(5).session}
    (tmp_path / 'baseline' / 'probe.json').write_text('{}')
    (tmp_path / 'baseline' / 'provider' / 'capture.db').unlink()
    with pytest.raises(CaptureError):
        other_sessions(tmp_path, tmp_path / 'provider', strict=True)


def test_held_questions_cannot_earn_credit_or_certify_a_card():
    from pipeline.transforms.strategy.tests.test_wc_judgment import fixture

    judge, book, _, receipts, packet = fixture()
    with pytest.raises(ValueError, match='held'):
        judge.score(book, 'graph', ['one'], receipts, packet, held={'one': ['q1']})
    for obs in packet['observations']['observations']:
        if obs['source'] == 'one':
            obs['status'] = 'unknown'
    result = judge.score(book, 'graph', ['one'], receipts, packet, held={'one': ['q1']})
    assert result['complete'] == [] and set(result['blocked']) == {'p', 'n'}
    assert result['reference_holds'] == {'one': ['q1']}


def _pressure_judgment(work, invoke, monkeypatch):
    import json

    from pipeline.transforms.strategy.tests.test_wc_judgment import record_execution

    slots = invoke('receipts', '--cohort', 'pressure')
    rubric = json.loads((work.parent / 'judgment-plan.json').read_bytes())
    pin = json.loads((work / 'scoring.json').read_bytes())['sha256']
    verdict = {'version': 'judgments-v2', 'registration': pin}
    for layer in ['extraction', 'graph']:
        verdict[layer] = {}
        for arm, receipts in slots.items():
            observed = []
            evidence = {}
            for check in rubric[layer]['checks']:
                key = check['source']
                if key not in receipts:
                    continue
                uid = check['id']
                observed.append(
                    {
                        'id': uid,
                        'source': key,
                        'proof': check['witness'],
                        'status': check['expect'],
                        'detail': 'Exercise the declared selection and a separate incompatible object.',
                    }
                )
                evidence[uid] = {'layer': layer, 'location': f'probe/{uid}', 'receipt': receipts[key]}
            findings = {}
            for uid, duty in rubric[layer]['audit'].items():
                key = duty['source']
                if key in receipts:
                    findings[uid] = {'status': 'supported', 'detail': 'Observed the signed role for ' + uid}
                    evidence[uid] = {'layer': layer, 'location': f'claim/{uid}', 'receipt': receipts[key]}
            verdict[layer][arm] = {
                'findings': findings,
                'reviewer': 'reviewer',
                'receipts': receipts,
                'extras_checked': list(receipts),
                'evidence': evidence,
                'observations': {
                    'version': 'observations-v1',
                    'layer': layer,
                    'delivered': list(receipts),
                    'extras': [],
                    'observations': observed,
                },
            }
    record_execution(work, verdict)
    monkeypatch.setenv('MAKE_MAGIC_JUDGMENTS_SHA256', store(work, 'judgments-pressure.json', verdict)['sha256'])
    report = invoke('judge', '--cohort', 'pressure')
    for layer in ('graph', 'extraction'):
        for arm in report['scores'][layer]['all']['reports'].values():
            assert list(arm['scorecard']['cards']) == ['b']
    return sha256((work / 'judged-pressure.json').read_bytes()).hexdigest()


def test_two_installations_must_pass_their_own_probes_before_pressure(tmp_path, monkeypatch, capsys):
    import json
    import sqlite3
    from contextlib import closing

    from pipeline.transforms.strategy.structured_author import CodexAuthor, Delivery
    from pipeline.transforms.strategy.tests.test_wc_capture import log
    from pipeline.transforms.strategy.tests.test_wc_judgment import register_study
    from pipeline.transforms.strategy.tests.test_wc_release import REPLY
    from tools import codex_receipt
    from tools import whole_card_dispatch as dispatch
    from tools import whole_card_trials as trials
    from tools.mechanical_capture import CaptureError
    from tools.whole_card_inventory import inventory

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    monkeypatch.delenv('MAKE_MAGIC_QUALIFIED_SHA256', raising=False)
    monkeypatch.delenv('MAKE_MAGIC_CLEARANCE_SHA256', raising=False)
    from pipeline.transforms.strategy import machine_vocab

    prior = (machine_vocab.EXTRACTION_VERSION - 1, machine_vocab.DERIVATION_VERSION - 1)
    work, cards, pair, args = reviewed(tmp_path, monkeypatch, prior=prior)
    base, protocol, card = requests.approved_author(tmp_path, pair, cards)
    plan = sealed(tmp_path, pair['cohorts'])
    plan['held'] = {}
    pair['cohorts'] = store(tmp_path, 'v2plan.json', plan)
    panel = inventory(tmp_path)
    binary = {'executable': 'offline', 'version': 'fixture'}
    for module in (codex_receipt, dispatch):
        monkeypatch.setattr(module, 'identify_cli', lambda: binary)
    monkeypatch.setattr(trials, 'production_digest', lambda: 'pinned')
    pins = {'excluded': [panel.linked, *(c['oracle_id'] for c in cards.values())], 'cli': binary}

    def historical(data):
        if data == cards:
            return base
        return requests.freeze(data).model_copy(
            update=base.model_dump(include={'contract', 'extraction', 'derivation', 'schema_text'})
        )

    for arm, source in [('baseline', dict(card, oracle_id='prior')), ('candidate', card)]:
        wheel = historical if arm == 'baseline' else requests.freeze
        probe = wheel({'smoke': source})
        wire = next(requests.schedule({'smoke': source}, probe, probe, protocol))[2]
        pins[arm] = {
            'stamp': dict(plan[arm], wheel=True, production='pinned'),
            'wire': sha256(wire).hexdigest(),
            'card': source,
        }
    pair['trials'] = store(tmp_path, 'trials.json', pins)
    monkeypatch.setenv('MAKE_MAGIC_PAIRED_SHA256', store(tmp_path, 'paired.json', pair)['sha256'])
    calls = []

    def request(self, prompt, *, schema):
        calls.append(prompt)
        raw = json.dumps(REPLY).encode()
        return Delivery(raw, log(prompt, body=raw).replace('000000000001', f'{len(calls):012d}', 1), 0)

    def invoke(*cmd):
        main([*args, *cmd])
        return json.loads(capsys.readouterr().out)

    monkeypatch.setattr(CodexAuthor, 'request', request)
    invoke('prepare', '--dry-run')
    with pytest.raises(ValueError, match='Register both'):
        register_study(work, monkeypatch, lambda *_: invoke('register', '--cohort', 'pressure'))
    assert not (work / 'scoring.json').exists()
    register_study(work, monkeypatch, invoke)
    for arm in ('baseline', 'candidate'):
        with monkeypatch.context() as m:
            if arm == 'baseline':
                for module in (dispatch, trials):
                    m.setattr(module, 'freeze', historical)
            invoke('contract', '--arm', arm, '--wheel')
            assert invoke('contract', '--arm', arm, '--provider', '--live')['retained']
    assert len(calls) == 2
    prior = work / 'baseline' / 'provider' / 'capture.db'
    original = prior.read_bytes()
    with closing(sqlite3.connect(prior)) as db, db:
        db.execute("INSERT INTO inputs VALUES('provider','another',?,0)", ('0' * 64,))
    with pytest.raises(CaptureError, match='manifest'):
        invoke('qualify')
    prior.write_bytes(original)
    qualified = invoke('qualify')['qualification']

    def batch(cohort, limit):
        return invoke('paired', '--live', '--cohort', cohort, '--limit', str(limit))

    with pytest.raises(CaptureError, match='qualification'):
        batch('pressure', 1)
    monkeypatch.setenv('MAKE_MAGIC_QUALIFIED_SHA256', qualified)
    assert batch('pressure', 1)['delivered'] == 1
    # A valid report for one early delivery still has the right rubric,
    # requests, and file digests after the three remaining slots arrive.
    partial = _pressure_judgment(work, invoke, monkeypatch)
    assert batch('pressure', 4)['remaining'] == 0
    assert len(calls) == 6
    assert invoke('reconcile', '--cohort', 'pressure')['delivered'] == 4
    with pytest.raises(CaptureError, match='pressure decision'):
        batch('gold', 1)
    clearance = {
        'proceed': True,
        'reviewer': 'independent',
        'qualification': qualified,
        'losses': [],
        'slots': dispatch.slot_history(work, ['b']),
    }
    partial_review = dict(clearance, judged=partial)
    monkeypatch.setenv('MAKE_MAGIC_CLEARANCE_SHA256', store(work, 'clearance.json', partial_review)['sha256'])
    with pytest.raises(ValueError, match='receipts'):
        batch('gold', 1)
    for path in ('judged-pressure.json', 'judgments-pressure.json'):
        (work / path).rename(work / ('early-' + path))
    clearance['judged'] = _pressure_judgment(work, invoke, monkeypatch)
    monkeypatch.setenv('MAKE_MAGIC_CLEARANCE_SHA256', store(work, 'clearance.json', clearance)['sha256'])
    assert batch('gold', 1)['delivered'] == 5
    with pytest.raises(CaptureError, match='outside'):
        batch('pressure', 1)
    with monkeypatch.context() as changed:
        changed.setattr(trials, 'production_digest', lambda: 'changed')
        with pytest.raises(ValueError, match='installed graph'):
            invoke('admissions', '--arm', 'candidate')
    assert len(calls) == 7


def test_clearance_requires_individual_dispositions_even_if_the_net_score_improves():
    from tools.whole_card_judgment import require_dispositions

    delta = {
        'scorecard': {'lost_witnesses': ['prior'], 'lost_audit': ['price']},
        'broken_exclusions': ['wrong-actor'],
        'new_false_positives': ['extra'],
        'gained': ['new1', 'new2'],
    }
    scores = {'graph': {'all': {'reports': {}, 'changes': {'baseline-1/candidate-1': delta}}}}
    dispositions = {
        f'graph/baseline-1/candidate-1/{kind}/{uid}': {
            'outcome': 'corrected-error',
            'evidence': f'independent evidence/{uid}',
        }
        for kind, uid in [
            ('lost_witnesses', 'prior'),
            ('lost_audit', 'price'),
            ('broken_exclusions', 'wrong-actor'),
            ('new_false_positives', 'extra'),
        ]
    }
    require_dispositions(scores, dispositions)
    for key in dispositions:
        with pytest.raises(ValueError, match='Unreconciled'):
            require_dispositions(scores, {k: v for k, v in dispositions.items() if k != key})
        for row in [
            {'outcome': 'regression', 'evidence': 'verified'},
            {'outcome': 'equivalent', 'evidence': ''},
            {'outcome': 'equivalent', 'evidence': ['']},
            {'outcome': 'equivalent', 'evidence': 42},
        ]:
            with pytest.raises(ValueError, match='Unresolved'):
                require_dispositions(scores, dispositions | {key: row})


@pytest.mark.parametrize('layer', ['graph', 'extraction'])
@pytest.mark.parametrize('field', ['unchecked_extras', 'unjudged'])
def test_pressure_clearance_cannot_skip_extra_emissions(layer, field):
    from tools.whole_card_judgment import require_dispositions

    report = {'unchecked_extras': [], 'unjudged': [], 'complete': []}
    arms = {'candidate-1': report.copy(), 'baseline-1': report.copy()}
    scores = {layer: {'all': {'reports': arms, 'changes': {}}}}
    require_dispositions(scores, {})
    for arm in arms.values():
        arm[field] = ['unresolved']
        with pytest.raises(ValueError, match='Incomplete review'):
            require_dispositions(scores, {})
        arm[field] = []
        require_dispositions(scores, {})
