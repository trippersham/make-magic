"""Offline first-delivery and restart checks for the paired capture driver."""

import json
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from subprocess import TimeoutExpired
from threading import Event

import pytest

from pipeline.transforms.strategy.card_extraction import card_input, extraction_prompt, extraction_schema
from tools.mechanical_capture import Capture, CaptureError, Response


@pytest.fixture
def prompt() -> bytes:
    source = card_input(
        {
            'oracle_id': 'example',
            'name': 'Front // Back',
            'type_line': 'Sorcery // Instant',
            'card_faces': [
                {'name': 'Front', 'oracle_text': 'Draw a card.'},
                {'name': 'Back', 'oracle_text': 'Draw two cards.'},
            ],
        }
    )
    return extraction_prompt(source).encode()


def unexpected(_: bytes) -> Response:
    pytest.fail('dispatched again')


def test_first_delivery_survives_restart_and_paired_replay(tmp_path: Path, prompt: bytes) -> None:
    path = tmp_path / 'paired.db'
    store = Capture(path, min_free_bytes=0)
    control = ('control', '1', prompt)
    schema = extraction_schema()
    candidate = ('candidate', '1', json.dumps({'prompt': prompt.decode(), 'schema': schema}).encode())
    store.create([control, candidate], model='model', effort='high')

    def worker(request: bytes) -> Response:
        assert json.loads(request.splitlines()[-1])['lines'] == ['Front | Draw a card.', 'Back | Draw two cards.']
        assert request == prompt
        return Response(
            'delivered', b'{"instructions":[\xff', model='model', effort='high', session='a', tool=False, tokens=17
        )

    first = store.capture(*control, worker)
    resumed = Capture(path, min_free_bytes=0)
    assert resumed.capture(*control, unexpected) == first
    assert first.raw == b'{"instructions":[\xff'
    assert first.tokens == 17
    assert resumed.history('control', '1') == [first]
    with pytest.raises(CaptureError):
        resumed.audit([control, candidate])
    refusal = Response('refused', b'', model='model', effort='high', session='b', tool=False)

    def structured(request: bytes) -> Response:
        assert json.loads(request)['schema'] == schema
        return refusal

    assert resumed.capture(*candidate, structured) == refusal
    assert resumed.capture(*candidate, unexpected) == refusal
    assert resumed.audit([control, candidate]) == {('control', '1'): first, ('candidate', '1'): refusal}


FIRST = ('control', '1', b'request')
SECOND = ('candidate', '1', b'other request')
OK = Response('delivered', b'{}', model='model', effort='high', session='first', tool=False)


@pytest.fixture
def store(tmp_path: Path) -> Capture:
    ledger = Capture(tmp_path / 'run.db', min_free_bytes=0)
    ledger.create([FIRST, SECOND], model='model', effort='high')
    return ledger


def test_duplicate_worker_cannot_dispatch_and_other_arm_can_progress(store: Capture) -> None:
    started = Event()
    release = Event()

    def waiting(_: bytes) -> Response:
        started.set()
        assert release.wait(10)
        return OK

    with ThreadPoolExecutor() as pool:
        future = pool.submit(store.capture, *FIRST, waiting)
        try:
            assert started.wait(5)
            with pytest.raises(CaptureError, match='pending'):
                Capture(store.path).capture(*FIRST, unexpected)
            other = replace(OK, session='second')
            assert store.capture(*SECOND, lambda _: other) == other
        finally:
            release.set()
        assert future.result() == OK
    assert store.capture(*FIRST, unexpected) == OK


def test_interruption_leaves_durable_claim(store: Capture) -> None:
    def interrupt(_: bytes) -> Response:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        store.capture(*FIRST, interrupt)
    reopened = Capture(store.path)
    assert reopened.history('control', '1') == [None]
    with pytest.raises(CaptureError, match='pending'):
        reopened.capture(*FIRST, unexpected)


@pytest.mark.parametrize('error', [TimeoutError, ConnectionResetError])
def test_uncertain_transport_is_never_retried(store: Capture, error: type[OSError]) -> None:
    def interrupted(_: bytes) -> Response:
        raise error('private diagnostic')

    assert store.capture(*FIRST, interrupted) == Response('ambiguous', timed_out=error is TimeoutError)
    assert Capture(store.path).capture(*FIRST, unexpected) == Response('ambiguous', timed_out=error is TimeoutError)
    assert b'private diagnostic' not in store.path.read_bytes()


def test_quota_pauses_both_arms_until_explicit_resume(store: Capture) -> None:
    quota = Response('quota')
    assert store.capture(*FIRST, lambda _: quota) == quota
    reopened = Capture(store.path, min_free_bytes=0)
    for arm, key, data in [FIRST, SECOND]:
        with pytest.raises(CaptureError, match='quota'):
            reopened.capture(arm, key, data, unexpected)
    reopened.resume()
    assert reopened.capture(*FIRST, lambda _: OK) == OK
    assert reopened.history('control', '1') == [quota, OK]


def test_low_space_prevents_dispatch_but_allows_reading(store: Capture) -> None:
    low = Capture(store.path, min_free_bytes=2**62)
    with pytest.raises(CaptureError, match='disk'):
        low.capture(*FIRST, unexpected)
    assert low.history('control', '1') == []
    store.capture(*FIRST, lambda _: OK)
    assert low.capture(*FIRST, unexpected) == OK


def test_confirmed_nondelivery_is_bounded_across_restart(store: Capture, monkeypatch: pytest.MonkeyPatch) -> None:
    missed = Response('nondelivery')
    now = time.time()
    monkeypatch.setattr(time, 'time', lambda: now)
    for delay in [12, 24, 0]:
        assert Capture(store.path, min_free_bytes=0).capture(*FIRST, lambda _: missed) == missed
        if delay:
            with pytest.raises(CaptureError, match='backoff'):
                store.capture(*FIRST, unexpected)
            now += delay
    with pytest.raises(CaptureError, match='limit'):
        store.capture(*FIRST, unexpected)
    assert store.history('control', '1') == [missed] * 3


@pytest.mark.parametrize(
    'bad',
    [
        replace(OK, status='nondelivery'),
        replace(OK, status='quota'),
        Response('nondelivery', tool=True),
        Response('nondelivery', model='wrong'),
        Response('quota', effort='wrong'),
        Response('nondelivery', timed_out=True),
        replace(OK, tool=True),
        replace(OK, tool=None),
        replace(OK, model='wrong'),
        replace(OK, effort='wrong'),
        replace(OK, session=''),
        replace(OK, raw=b''),
    ],
)
def test_bad_receipt_is_preserved_and_blocks_retry(store: Capture, bad: Response) -> None:
    for worker in (lambda _: bad, unexpected):
        with pytest.raises(CaptureError):
            store.capture(*FIRST, worker)
    assert store.history('control', '1') == [bad]
    with pytest.raises(CaptureError):
        store.audit([FIRST, SECOND])


def test_manifest_drift_and_duplicate_sessions_fail_closed(store: Capture) -> None:
    with pytest.raises(CaptureError):
        Capture(store.path.with_name('new.db')).create([FIRST, FIRST], model='model', effort='high')
    with pytest.raises(CaptureError):
        store.create([FIRST, SECOND], model='model', effort='high')
    with pytest.raises(CaptureError):
        store.capture('control', '1', SECOND[2], unexpected)
    with pytest.raises(CaptureError):
        store.capture('control', '2', FIRST[2], unexpected)
    store.capture(*FIRST, lambda _: OK)
    store.capture(*SECOND, lambda _: OK)
    with pytest.raises(CaptureError, match='session'):
        store.audit([FIRST, SECOND])
    for altered in ([FIRST], [FIRST, FIRST], [SECOND, ('control', '1', b'changed')]):
        with pytest.raises(CaptureError, match='manifest'):
            store.audit(altered)


@pytest.mark.parametrize(
    'damage',
    [
        "UPDATE attempts SET raw = x'01'",
        "UPDATE attempts SET receipt = '{}'",
        'DELETE FROM attempts',
        'UPDATE attempts SET finished = NULL',
    ],
)
def test_damaged_receipt_never_opens_a_retry(store: Capture, damage: str) -> None:
    store.capture(*FIRST, lambda _: OK)
    with sqlite3.connect(store.path) as db:
        db.execute(damage)
    with pytest.raises(CaptureError):
        store.capture(*FIRST, unexpected)
    with pytest.raises(CaptureError):
        store.audit([FIRST, SECOND])


def test_timeout_preserves_partial_stdout_and_excludes_stderr(store: Capture) -> None:
    def interrupted(_: bytes) -> Response:
        raise TimeoutExpired('worker', 1, output=b'{"partial":', stderr=b'private diagnostic')

    held = Response('ambiguous', b'{"partial":', timed_out=True)
    assert store.capture(*FIRST, interrupted) == held
    assert Capture(store.path).capture(*FIRST, unexpected) == held
    assert b'private diagnostic' not in store.path.read_bytes()
    with pytest.raises(CaptureError, match='Incomplete'):
        store.audit([FIRST, SECOND])


def test_offline_audit_of_read_only_ledger_rejects_extra_attempt(store: Capture) -> None:
    first = store.capture(*FIRST, lambda _: OK)
    second = store.capture(*SECOND, lambda _: replace(OK, session='second'))
    store.path.chmod(0o400)
    assert store.audit([FIRST, SECOND]) == {FIRST[:2]: first, SECOND[:2]: second}
    assert store.history(*FIRST[:2]) == [first]
    store.path.chmod(0o600)
    with sqlite3.connect(store.path) as db:
        db.execute("INSERT INTO attempts (arm,key,number) VALUES ('unknown','1',1)")
    with pytest.raises(CaptureError, match='orphan'):
        store.audit([FIRST, SECOND])


def test_delivery_at_timeout_keeps_bytes_and_transport_status(store: Capture) -> None:
    late = replace(OK, raw=b'{"incomplete"', timed_out=True)
    assert store.capture(*FIRST, lambda _: late) == late
    assert Capture(store.path).capture(*FIRST, unexpected) == late
    refusal = replace(OK, status='refused', session='second', raw=b'declined', exit_code=1)
    assert store.capture(*SECOND, lambda _: refusal) == refusal
    assert store.audit([FIRST, SECOND]) == {FIRST[:2]: late, SECOND[:2]: refusal}
