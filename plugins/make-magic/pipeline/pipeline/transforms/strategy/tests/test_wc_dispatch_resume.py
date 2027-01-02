"""Review interrupted paired captures against real sealed SQLite history. No provider."""

import json
import sqlite3
from contextlib import closing
from dataclasses import replace
from hashlib import file_digest
from itertools import count

import pytest

from pipeline.transforms.strategy.structured_author import CodexAuthor, Delivery
from pipeline.transforms.strategy.tests.test_wc_capture import HEADER, OK, log
from pipeline.transforms.strategy.tests.test_wc_cli import study_args
from pipeline.transforms.strategy.tests.test_wc_judgment import register_study
from pipeline.transforms.strategy.tests.test_wc_release import REPLY
from pipeline.transforms.strategy.tests.test_wc_requests import fixtures, settings
from tools import codex_receipt, whole_card_contract
from tools import whole_card_dispatch as dispatch
from tools.codex_receipt import receipt_for
from tools.mechanical_capture import Capture, CaptureError, Response
from tools.whole_card import main
from tools.whole_card_requests import freeze, prepare, schedule

REVIEW = 'MAKE_MAGIC_REVIEWED_CAPTURE_SHA256'
REFUSAL = replace(OK, status='refused', raw=b'')


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    monkeypatch.delenv(REVIEW, raising=False)
    monkeypatch.setattr(dispatch, 'identify_cli', lambda: {'executable': 'offline', 'version': 'fixture'})
    cards = {'a': fixtures()['First']}
    config = settings().model_copy(update={'model': 'fixture'})
    base = freeze(cards)
    prepare(tmp_path, cards, base, config)
    replies = []

    def send(author, prompt, schema):
        assert replies, 'unexpected request'
        return replies.pop(0)

    monkeypatch.setattr(dispatch, 'request_receipt', send)

    def run(*events, limit=None):
        replies.extend(events)
        return dispatch.execute(tmp_path, cards, base, config, limit=limit)

    ledger = Capture(tmp_path / 'capture.db')
    requests = list(schedule(cards, base, base, config))
    return run, ledger, requests, replies


def fresh(n):
    return replace(OK, session=OK.session[:-1] + str(n))


def test_reviewed_refusal_resumes_only_untouched_slots(campaign, monkeypatch):
    run, ledger, requests, replies = campaign
    with pytest.raises(CaptureError, match=REVIEW):
        run(REFUSAL, fresh(2), fresh(3), fresh(4))
    before = digest(ledger.path)
    with pytest.raises(CaptureError):
        run()
    assert digest(ledger.path) == before
    assert list(ledger.reconcile(requests).values()) == [[REFUSAL], [], [], []]

    monkeypatch.setenv(REVIEW, before)
    result = run(limit=1)
    assert result['delivered'] == 1 and result['interrupted'] == 1 and result['untouched'] == 2
    with pytest.raises(CaptureError):
        run()
    assert list(ledger.reconcile(requests).values()) == [[REFUSAL], [fresh(2)], [], []]
    monkeypatch.setenv(REVIEW, digest(ledger.path))
    result = run()
    assert result == {'delivered': 3, 'tokens': 3702, 'remaining': 1, 'interrupted': 1, 'untouched': 0}
    assert not replies
    assert list(ledger.reconcile(requests).values()) == [[REFUSAL], [fresh(2)], [fresh(3)], [fresh(4)]]
    final = digest(ledger.path)
    monkeypatch.setenv(REVIEW, final)
    assert run() == result and digest(ledger.path) == final


@pytest.mark.parametrize(
    'interruption',
    [
        receipt_for(Delivery(OK.raw, log('source'), None), prompt='source'),
        receipt_for(Delivery(b'', HEADER + 'source\n', None), prompt='source'),
        receipt_for(Delivery(b'', HEADER + 'source\nERROR: interrupted', 1), prompt='source'),
    ],
)
def test_next_interruption_stops_even_during_reviewed_resume(campaign, monkeypatch, interruption):
    run, ledger, requests, replies = campaign
    with pytest.raises(CaptureError):
        run(interruption, replace(REFUSAL, session=fresh(2).session), fresh(3), fresh(4))
    monkeypatch.setenv(REVIEW, digest(ledger.path))
    with pytest.raises(CaptureError):
        run()
    assert list(map(len, ledger.reconcile(requests).values())) == [1, 1, 0, 0]
    with pytest.raises(CaptureError):
        run()
    monkeypatch.setenv(REVIEW, digest(ledger.path))
    assert run()['interrupted'] == 2
    assert not replies
    assert ledger.history('baseline-1', 'a') == [interruption]


def test_review_must_match_an_actual_interruption(campaign, monkeypatch):
    run, ledger, _, _ = campaign
    assert run(OK, limit=1)['delivered'] == 1
    before = digest(ledger.path)
    monkeypatch.setenv(REVIEW, before)
    with pytest.raises(CaptureError):
        run(fresh(2), limit=1)
    assert digest(ledger.path) == before


def test_stale_review_never_starts_a_new_campaign(campaign, monkeypatch):
    run, ledger, _, _ = campaign
    monkeypatch.setenv(REVIEW, 'a' * 64)
    with pytest.raises(CaptureError):
        run(fresh(1), limit=1)
    assert not ledger.path.exists()


@pytest.mark.parametrize(
    'failure',
    [
        Response('ambiguous', raw=b'x', timed_out=True),
        Response('ambiguous', timed_out=True),
        replace(OK, tool=True),
        replace(OK, tool=None),
        replace(OK, effort='low'),
        replace(OK, model='other'),
        replace(OK, exit_code=1),
        replace(OK, timed_out=True, exit_code=None, tokens=False),
        replace(OK, timed_out=True, exit_code=None, session='invalid'),
        replace(REFUSAL, raw=b'partial'),
        replace(REFUSAL, timed_out=True),
        replace(REFUSAL, exit_code=False),
        replace(REFUSAL, status='ambiguous', tokens=None),
        replace(REFUSAL, status='quota', exit_code=1, tokens=None),
        Response('nondelivery'),
    ],
)
def test_review_cannot_override_a_transport_failure(campaign, monkeypatch, failure):
    run, ledger, _, _ = campaign
    with pytest.raises(CaptureError):
        run(failure)
    before = digest(ledger.path)
    monkeypatch.setenv(REVIEW, before)
    with pytest.raises(CaptureError):
        run(fresh(2), limit=1)
    assert digest(ledger.path) == before
    assert ledger.history('baseline-1', 'a') == [failure]


@pytest.mark.parametrize(
    'change',
    [
        'UPDATE campaign SET paused=1',
        "UPDATE campaign SET effort='low'",
        "UPDATE attempts SET raw=x'41'",
        'UPDATE attempts SET seal=NULL',
        'UPDATE attempts SET finished=NULL, receipt=NULL, raw=NULL, seal=NULL',
        'DELETE FROM attempts',
        "UPDATE inputs SET count=1 WHERE arm='baseline-2'",
        'PRAGMA journal_mode=WAL',
    ],
)
def test_even_a_matching_review_cannot_clear_a_damaged_or_paused_history(campaign, monkeypatch, change):
    run, ledger, _, _ = campaign
    with pytest.raises(CaptureError):
        run(REFUSAL)
    with closing(sqlite3.connect(ledger.path)) as db, db:
        db.execute(change)
    before = digest(ledger.path)
    monkeypatch.setenv(REVIEW, before)
    with pytest.raises(CaptureError):
        run(fresh(2), limit=1)
    assert digest(ledger.path) == before


def test_review_does_not_release_session_or_bypass_pause(campaign, monkeypatch):
    run, ledger, _, replies = campaign
    with pytest.raises(CaptureError):
        run(REFUSAL, OK, fresh(3))
    before = digest(ledger.path)
    monkeypatch.setenv(REVIEW, before)
    pause = ledger.path.parent / 'PAUSE'
    pause.touch()
    assert run()['untouched'] == 3
    assert digest(ledger.path) == before
    pause.unlink()
    with pytest.raises(CaptureError, match='Unverified'):
        run()
    assert ledger.history('candidate-1', 'a') == [OK]
    monkeypatch.setenv(REVIEW, digest(ledger.path))
    with pytest.raises(CaptureError, match='Duplicate'):
        run()
    assert replies == [fresh(3)]


def test_cli_keeps_first_delivery_and_excludes_timeout_from_receipts(tmp_path, monkeypatch, capsys):
    """Use the real paired CLI and parser with an offline executable and wheel fixture."""
    monkeypatch.delenv(REVIEW, raising=False)
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    work, cards, args = study_args(tmp_path, monkeypatch)
    stamp = freeze(cards).model_dump(include={'contract', 'extraction', 'derivation'})
    monkeypatch.setattr(whole_card_contract, 'check_contract', lambda *, wheel: dict(stamp, wheel=wheel))
    for module in (codex_receipt, dispatch):
        monkeypatch.setattr(module, 'identify_cli', lambda: {'executable': 'offline', 'version': 'fixture'})
    calls = []

    def request(self, prompt, *, schema):
        calls.append(prompt)
        number = len(calls)
        raw = json.dumps(REPLY).encode() if number == 1 else OK.raw
        trace = log(prompt, body=raw).replace('000000000001', f'{number:012d}', 1)
        return Delivery(raw, trace, None if number == 3 else 0)

    def invoke(*stage):
        main([*args, *stage])
        return json.loads(capsys.readouterr().out)

    monkeypatch.setattr(CodexAuthor, 'request', request)
    invoke('prepare', '--dry-run')
    register_study(work, monkeypatch, invoke)
    invoke('contract', '--wheel')
    assert invoke('contract', '--provider', '--live')['retained']
    capture = ('capture', '--cohort', 'development', '--live', '--limit', '4')
    with pytest.raises(CaptureError):
        invoke(*capture)
    assert len(calls) == 3
    ledger = Capture(work / 'capture.db')
    monkeypatch.setenv(REVIEW, digest(ledger.path))
    for expected in (5, 9):
        assert invoke(*capture)['delivered'] == expected
        monkeypatch.setenv(REVIEW, digest(ledger.path))
    result = invoke(*capture)
    assert result['delivered'] == 11 and result['interrupted'] == 1 and result['untouched'] == 0
    receipts = invoke('receipts', '--cohort', 'development')
    assert set(receipts['candidate-1']) == {'b', 'c'}
    assert len({key for group in receipts.values() for key in group.values()}) == 11
    report = invoke('admissions', '--arm', 'candidate')
    assert report['counts'] == {'invalid-transport': 1, 'schema-invalid': 5}
    assert ledger.history('candidate-1', 'a') == [replace(fresh(3), timed_out=True, exit_code=None)]
    assert len(calls) == 13


def test_reviewed_empty_interruption_never_reissues_the_uncertain_request(tmp_path, campaign, monkeypatch):
    import errno
    import subprocess

    run, ledger, requests, _ = campaign
    calls = []

    def fail(command, **kwargs):
        calls.append(command[1])
        raise OSError(errno.EAGAIN, 'resource temporarily unavailable')

    with monkeypatch.context() as transport:
        transport.setattr(dispatch, 'request_receipt', codex_receipt.request_receipt)
        transport.setattr(subprocess, 'run', fail)
        with pytest.raises(CaptureError):
            run()
    assert calls == ['exec']
    with pytest.raises(CaptureError):
        run()
    monkeypatch.setenv(REVIEW, digest(ledger.path))
    result = run(fresh(2), fresh(3), fresh(4))
    assert result['delivered'] == 3 and result['interrupted'] == 1
    assert list(ledger.reconcile(requests).values()) == [[Response('ambiguous')], [fresh(2)], [fresh(3)], [fresh(4)]]
    config = settings().model_copy(update={'model': 'fixture'})
    first = dispatch.report(tmp_path, {'a': fixtures()['First']}, config, arm='baseline')['rows'][0]
    assert first['attempts'] == 1 and first['status'] == 'invalid-transport'


def offline_cli(root, monkeypatch, capsys, *, probe=None, first_session=1):
    monkeypatch.delenv(REVIEW, raising=False)
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    work, cards, args = study_args(root, monkeypatch, probe=probe)
    stamp = freeze(cards).model_dump(include={'contract', 'extraction', 'derivation'})
    monkeypatch.setattr(whole_card_contract, 'check_contract', lambda *, wheel: dict(stamp, wheel=wheel))
    for module in (codex_receipt, dispatch):
        monkeypatch.setattr(module, 'identify_cli', lambda: {'executable': 'offline', 'version': 'fixture'})
    events = []
    sessions = count(first_session)

    def request(self, prompt, *, schema):
        raw = events.pop(0)
        trace = HEADER + prompt + '\nERROR: usage limit reached' if raw is None else log(prompt, body=raw)
        return Delivery(raw or b'', trace.replace('000000000001', f'{next(sessions):012d}', 1), int(raw is None))

    def invoke(*stage):
        main([*args, *stage])
        return json.loads(capsys.readouterr().out)

    monkeypatch.setattr(CodexAuthor, 'request', request)
    invoke('prepare', '--dry-run')
    register_study(work, monkeypatch, invoke)
    invoke('contract', '--wheel')
    return work, events, invoke


@pytest.mark.parametrize('quotas', [1, 3])
def test_cli_quota_requires_explicit_bounded_resume(tmp_path, monkeypatch, capsys, quotas):
    work, events, invoke = offline_cli(tmp_path, monkeypatch, capsys)
    events.extend([json.dumps(REPLY).encode(), *([None] * quotas), OK.raw])
    invoke('contract', '--provider', '--live')
    capture = ('capture', '--cohort', 'development', '--live', '--limit', '1')
    ledger = Capture(work / 'capture.db')
    for attempt in range(quotas):
        with pytest.raises(CaptureError):
            invoke(*capture, *(['--resume-quota'] if attempt else []))
        with pytest.raises(CaptureError, match='paused'):
            invoke(*capture)
    if quotas == 3:
        with pytest.raises(CaptureError, match='limit'):
            invoke(*capture, '--resume-quota')
        assert events == [OK.raw]
    else:
        assert invoke(*capture, '--resume-quota')['delivered'] == 1
        assert not events
    assert ledger.history('baseline-1', 'a') == [
        *(replace(fresh(i + 2), status='quota', raw=b'', tokens=None, exit_code=1) for i in range(quotas)),
        *([fresh(3)] if quotas == 1 else []),
    ]


def test_legacy_admissions_reject_foreign_probe_requests(tmp_path, monkeypatch, capsys):
    from pipeline.transforms.strategy.tests.test_wc_admission import DRAW

    campaigns = []
    for i in (1, 2):
        root = tmp_path / str(i)
        root.mkdir()
        work, events, invoke = offline_cli(
            root, monkeypatch, capsys, probe=dict(DRAW, oracle_id=f'smoke-{i}'), first_session=i * 10
        )
        events.extend([json.dumps(REPLY).encode(), OK.raw])
        result = invoke('contract', '--provider', '--live')
        invoke('capture', '--cohort', 'development', '--live', '--limit', '1')
        result.pop('receipt')
        (work / 'probe.json').write_text(json.dumps(result))
        assert invoke('admissions', '--arm', 'candidate')['counts'] == {'missing': 6}
        campaigns.append((work / 'provider' / 'capture.db', invoke, digest(root / 'paired.json')))
    a, b = (entry[0] for entry in campaigns)
    before = a.read_bytes()
    a.write_bytes(b.read_bytes())
    b.write_bytes(before)
    for _, invoke, pin in campaigns:
        monkeypatch.setenv('MAKE_MAGIC_PAIRED_SHA256', pin)
        with pytest.raises(CaptureError):
            invoke('admissions', '--arm', 'candidate')


def test_probe_quota_resume_preserves_failed_session(tmp_path, monkeypatch, capsys):
    work, events, invoke = offline_cli(tmp_path, monkeypatch, capsys)
    events.extend([None, json.dumps(REPLY).encode()])
    probe = ('contract', '--provider', '--live')
    with pytest.raises(CaptureError):
        invoke(*probe)
    with pytest.raises(CaptureError, match='paused'):
        invoke(*probe)
    assert invoke(*probe, '--resume-quota')['retained']
    assert Capture(work / 'provider' / 'capture.db').sessions() == [fresh(1).session, fresh(2).session]
    assert not events


def test_quota_resume_cannot_start_a_campaign_or_skip_a_paused_slot(tmp_path, monkeypatch, capsys):
    work, events, invoke = offline_cli(tmp_path, monkeypatch, capsys)
    events.extend([json.dumps(REPLY).encode(), None, OK.raw])
    invoke('contract', '--provider', '--live')
    capture = ('capture', '--cohort', 'development', '--live', '--limit', '1')
    with pytest.raises(CaptureError):
        invoke(*capture, '--resume-quota')
    assert not (work / 'started').exists()
    with pytest.raises(CaptureError):
        invoke(*capture)
    before = digest(work / 'capture.db')
    monkeypatch.setenv(REVIEW, before)
    with pytest.raises(CaptureError):
        invoke(*capture, '--resume-quota')
    monkeypatch.delenv(REVIEW)
    (work / 'PAUSE').touch()
    assert invoke(*capture, '--resume-quota')['delivered'] == 0
    assert digest(work / 'capture.db') == before and events == [OK.raw]
    (work / 'PAUSE').unlink()
    assert invoke(*capture, '--resume-quota')['delivered'] == 1
    with pytest.raises(CaptureError):
        invoke(*capture, '--resume-quota')
    assert not events
