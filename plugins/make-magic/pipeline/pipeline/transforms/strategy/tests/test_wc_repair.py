"""Replay a paired campaign with real sealed receipts and an offline Codex transport."""

import json
import sqlite3
from contextlib import closing
from copy import deepcopy

import pytest

from pipeline.transforms.strategy.structured_author import CodexAuthor, Delivery, GenerationError
from pipeline.transforms.strategy.tests.test_extraction_repair import CLEAN, DATA, FAILED, draw, wire
from pipeline.transforms.strategy.tests.test_wc_capture import log
from tools import whole_card_dispatch as dispatch
from tools.mechanical_capture import Capture, CaptureError
from tools.whole_card_repair import propose
from tools.whole_card_requests import Protocol, freeze, prepare, schedule


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    # The offline transport needs only the fixture budget. Keep the campaign disk reserve intact.
    monkeypatch.setattr('tools.whole_card_requests.IN_FLIGHT', 1024**2)
    monkeypatch.setattr(dispatch, 'IN_FLIGHT', 1024**2)
    pin = {'executable': 'offline', 'version': 'fixture', 'sha256': '1' * 64}
    monkeypatch.setattr(dispatch, 'identify_cli', lambda: pin)
    cards = {'a': deepcopy(DATA)}
    config = Protocol(model='fixture', effort='high', timeout=90, repeats=2)
    base = freeze(cards)
    prepare(tmp_path, cards, base, config)
    calls = []

    def start(*, first=FAILED, result=CLEAN, fault='', limit=None):
        def request(self, prompt, *, schema):
            calls.append((self, prompt, schema))
            n = len(calls)
            raw = first if n == 2 else result if n > 4 else CLEAN
            problem = fault if n > 4 else ''
            if n == 2 and fault.startswith('first-'):
                problem = fault.removeprefix('first-')
            event = 'exec\n' if problem == 'tool' else ''
            session = 2 if problem == 'duplicate' else n
            trace = log(prompt, event, body=raw).replace('000000000001', f'{session:012d}', 1)
            if n == 4 and fault == 'last-timeout':
                return Delivery(raw, trace, None)
            return Delivery(raw, trace, 1 if problem == 'exit' else 0)

        monkeypatch.setattr(CodexAuthor, 'request', request)
        dispatch.execute(tmp_path, cards, base, config, limit=limit)

    return start, cards, config, calls


def test_one_isolated_proposal_replays_exact_bytes_and_preserves_first_attempts(tmp_path, campaign):
    start, cards, config, calls = campaign
    start()
    untouched = {p: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
    for _ in range(2):
        proposal = propose(tmp_path, cards, config, arm='candidate-1', key='a')
        assert proposal.raw == CLEAN
        assert proposal.before.gaps == {1, 2} and not proposal.after.gaps
        assert not proposal.lost_abilities
    assert len(calls) == 5
    author, prompt, schema = calls[-1]
    assert author == CodexAuthor(model='fixture', effort='high', timeout=90, executable='offline')
    assert prompt.startswith(calls[1][1]) and FAILED in prompt.encode()
    assert json.dumps(schema) == json.dumps(calls[1][2])
    assert all(p.read_bytes() == raw for p, raw in untouched.items())
    assert dispatch.report(tmp_path, cards, config, arm='candidate')['counts'] == {'compiler': 1, 'admitted': 1}


def test_normalization_cannot_hide_tampered_first_receipt(tmp_path, campaign):
    start, cards, config, calls = campaign
    start()
    with closing(sqlite3.connect(tmp_path / 'capture.db')) as db, db:
        db.execute("UPDATE attempts SET raw=? WHERE arm='candidate-1'", (FAILED.rstrip(),))
    with pytest.raises(CaptureError):
        propose(tmp_path, cards, config, arm='candidate-1', key='a')
    assert len(calls) == 4


@pytest.mark.parametrize(
    'arm,key', [('baseline-1', 'a'), ('candidate-3', 'a'), ('candidate-1', 'wrong'), ('candidate-2', 'a')]
)
def test_only_the_requested_candidate_failure_can_be_repaired(tmp_path, campaign, arm, key):
    start, cards, config, calls = campaign
    start()
    with pytest.raises((CaptureError, ValueError)):
        propose(tmp_path, cards, config, arm=arm, key=key)
    assert len(calls) == 4


@pytest.mark.parametrize('fault', ['first-tool', 'first-exit'])
def test_first_transport_must_be_ready(tmp_path, campaign, fault):
    start, cards, config, calls = campaign
    with pytest.raises(CaptureError):
        start(fault=fault)
    # Complete the other slots so a missing reply cannot mask a bad exit.
    base = freeze(cards)
    ledger = Capture(tmp_path / 'capture.db')

    def deliver(request):
        _, schema, prompt = request.split(b'\0', 2)
        return dispatch.request_receipt(CodexAuthor(model='fixture'), prompt.decode(), json.loads(schema))

    for slot in list(schedule(cards, base, base, config))[2:]:
        ledger.capture(*slot, deliver)
    with pytest.raises(CaptureError):
        propose(tmp_path, cards, config, arm='candidate-1', key='a')
    assert len(calls) == 4


@pytest.mark.parametrize(
    'fault', ['missing', 'pending', 'request', 'source', 'timeout', 'stamp', 'cli', 'version', 'order', 'settings']
)
def test_preflight_requires_intact_campaign(tmp_path, campaign, fault, monkeypatch):
    start, cards, config, calls = campaign
    start(limit=2 if fault == 'missing' else None)
    if fault == 'pending':
        with closing(sqlite3.connect(tmp_path / 'capture.db')) as db, db:
            db.execute("UPDATE attempts SET raw=NULL,finished=NULL,seal=NULL,receipt=NULL WHERE arm='baseline-2'")
    if fault == 'request':
        path = tmp_path / 'requests.json'
        path.write_bytes(path.read_bytes().replace(b'candidate-2', b'candidate-9'))
    if fault == 'source':
        cards['a']['keywords'].append('Other')
    if fault == 'timeout':
        config = config.model_copy(update={'timeout': 91})
    if fault == 'stamp':
        (tmp_path / 'started').unlink()
    if fault == 'cli':
        (tmp_path / 'cli.json').write_text('{}')
    if fault in ('version', 'order'):
        from tools import whole_card_repair

        altered = freeze(cards)
        if fault == 'version':
            altered.derivation += 1
        else:
            schema = json.loads(altered.schema_text)
            altered.schema_text = json.dumps(dict(reversed(schema.items())), separators=(',', ':'))
        monkeypatch.setattr(whole_card_repair, 'freeze', lambda _: altered)
    if fault == 'settings':
        config = config.model_copy(update={'timeout': 90.0})
    with pytest.raises((CaptureError, ValueError)):
        propose(tmp_path, cards, config, arm='candidate-1', key='a')
    assert len(calls) == (2 if fault == 'missing' else 4)


@pytest.mark.parametrize('fault', ['duplicate', 'exit', 'tool', 'invalid'])
def test_failed_proposal_is_sealed_and_never_retried(tmp_path, campaign, fault):
    start, cards, config, calls = campaign
    raw = b'{}' if fault == 'invalid' else CLEAN
    start(result=raw, fault=fault)
    first = (tmp_path / 'capture.db').read_bytes()
    for _ in range(2):
        with pytest.raises((CaptureError, GenerationError)):
            propose(tmp_path, cards, config, arm='candidate-1', key='a')
    assert len(calls) == 5 and (tmp_path / 'capture.db').read_bytes() == first
    (path,) = (tmp_path / 'repairs').glob('*/capture.db')
    with closing(sqlite3.connect(path)) as db, db:
        assert db.execute('SELECT raw FROM attempts').fetchall() == [(raw,)]


def test_replay_rejects_changed_proposal_even_when_equivalent(tmp_path, campaign):
    start, cards, config, calls = campaign
    start()
    propose(tmp_path, cards, config, arm='candidate-1', key='a')
    (path,) = (tmp_path / 'repairs').glob('*/capture.db')
    with closing(sqlite3.connect(path)) as db, db:
        db.execute('UPDATE attempts SET raw=?', (CLEAN.rstrip(),))
    with pytest.raises(CaptureError):
        propose(tmp_path, cards, config, arm='candidate-1', key='a')
    assert len(calls) == 5


def test_clearing_gaps_still_exposes_lost_sibling_on_replay(tmp_path, campaign):
    start, cards, config, calls = campaign
    changed = wire(draw(1), draw(2), draw(3, quantity=1))
    start(result=changed)
    for _ in range(2):
        proposal = propose(tmp_path, cards, config, arm='candidate-1', key='a')
        assert proposal.raw == changed and not proposal.after.gaps
        (lost,) = proposal.lost_abilities
        assert (lost.line, lost.quantity) == (3, 2)
    assert len(calls) == 5


def test_timeout_in_another_slot_blocks_repair_of_a_compiler_gap(tmp_path, campaign):
    start, cards, config, calls = campaign
    with pytest.raises(CaptureError):
        start(fault='last-timeout')
    assert dispatch.report(tmp_path, cards, config, arm='baseline')['counts']['invalid-transport'] == 1
    with pytest.raises(CaptureError):
        propose(tmp_path, cards, config, arm='candidate-1', key='a')
    assert len(calls) == 4
