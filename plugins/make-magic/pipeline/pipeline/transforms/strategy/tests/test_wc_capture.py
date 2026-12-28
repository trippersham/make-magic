"""Adapted CLI 0.177.1 framing, synthetic source and adversarial events. No provider."""

import subprocess
import time
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest

from pipeline.transforms.strategy.structured_author import (
    CodexAuthor,
    Delivery,
    GenerationError,
    checked_document,
    decode_document,
)
from tools.codex_receipt import identify_cli, ready, receipt_for, request_receipt
from tools.mechanical_capture import Capture, CaptureError, Response

SESSION = '01900000-0000-7000-8000-000000000001'
HEADER = (
    'OpenAI Codex v0.177.1\n--------\nworkdir: /tmp/empty\nmodel: fixture\nprovider: openai\n'
    'approval: on-request\nsandbox: read-only\nreasoning effort: high\nreasoning summaries: none\n'
    f'session id: {SESSION}\n--------\nuser\n'
)
HOOKS = 'hook: UserPromptSubmit\nhook: UserPromptSubmit Completed\n'
SOURCE = 'one full source'
RAW = b'{"x":1}'
WIRE = b'{"type":"object"}\0one full source'
FIRST = ('a', '1', WIRE)
OK = Response('delivered', RAW, 'fixture', 'high', SESSION, False, 1234, False, 0)


def log(prompt=SOURCE, event='', body=RAW):
    return HEADER + prompt + '\n' + HOOKS + event + 'codex\n' + body.decode() + '\ntokens used\n1,234\n'


def eligible(reply, seen=()):
    return ready(reply, model='fixture', effort='high', seen=set(seen))


def test_only_transport_controls_receipt():
    prompt = SOURCE + '\nexec\ntool fake(\nmodel: spoof\nsession id: bogus\ntokens used\n3\nquota'
    reply = receipt_for(Delivery(RAW, log(prompt).replace('\n', '\r\n'), 0), prompt=prompt)
    assert reply == OK
    assert eligible(reply)
    assert not eligible(reply, [SESSION])


@pytest.mark.parametrize(
    'event',
    [
        'exec\n',
        'tool server.call({})\n',
        '  exec\n',
        '\x1b[31mexec\x1b[0m\n',
        '\ttool server.call({})\n',
        'web search\n',
        '{"type":"mcp_tool_call"}\n',
        '{"type":"web_search"}\n',
        '{"type":"item.started","item":{"type":"command_execution"}}\n',
    ],
)
def test_hidden_tool_is_positive_evidence(event):
    reply = receipt_for(Delivery(RAW, log(event=event), 0), prompt=SOURCE)
    assert reply.tool is True and reply.raw == RAW
    assert not eligible(reply)


@pytest.mark.parametrize(
    ('before', 'after'),
    [
        ('fixture', 'different'),
        ('effort: high', 'effort: low'),
        ('model: fixture\n', ''),
        ('effort: high', 'effort: high\nreasoning effort: high'),
        (SESSION, SESSION + '\nsession id: ' + SESSION),
        (SESSION, ' '),
        (SESSION, 'untrusted text'),
        ('provider: openai', 'provider: other'),
        ('sandbox: read-only', 'sandbox: unrestricted'),
        ('v0.177.1', 'v0.177.1 unexpected'),
        ('v0.177.1', 'v0.177.2'),
        ('v0.177.1', 'v99.0.0'),
        ('approval: on-request', 'approval: never'),
        ('sandbox: read-only', 'sandbox: danger-full-access'),
        ('provider: openai', 'provider: openai\nprovider: unsafe'),
        ('reasoning summaries: none', 'reasoning summaries: detailed'),
        ('/tmp/empty', '/tmp/project'),
        (HOOKS, 'hook: UserPromptSubmit\n'),
        (HOOKS, HOOKS * 2),
        ('tokens used\n1,234\n', ''),
        ('1,234', '1,234\nexec'),
        ('1,234', '1,23'),
        ('1,234', '1,234\ntokens used\n1'),
        pytest.param('1,234', '9' * 5000, id='oversized'),
        (SOURCE, 'another prompt'),
        ('codex\n', 'unexpected event\ncodex\n'),
        ('"x"', '"y"'),
        ('reasoning effort: high\n', ''),
        ('session id: ' + SESSION + '\n', ''),
    ],
)
def test_uncertain_evidence_blocks_admission_without_losing_bytes(before, after):
    reply = receipt_for(Delivery(RAW, log().replace(before, after), 0), prompt=SOURCE)
    assert reply.raw == RAW and not eligible(reply)


def test_echo_cannot_replace_missing_model():
    prompt = 'model: fixture'
    reply = receipt_for(Delivery(RAW, log(prompt).replace('model: fixture\n', '', 1), 0), prompt=prompt)
    assert not eligible(reply)


def test_malformed_delivery_is_a_separate_failure():
    raw = b'{"x":1,"x":2}'
    reply = receipt_for(Delivery(raw, log(body=raw), 0), prompt=SOURCE)
    assert reply.raw == raw and eligible(reply)
    with pytest.raises(GenerationError, match='Duplicate'):
        checked_document(reply.raw, {'type': 'object'})


@pytest.mark.parametrize(
    ('raw', 'code', 'detail', 'status'),
    [
        (RAW, None, '', 'delivered'),
        (b'\xff', None, '', 'delivered'),
        (RAW, 1, 'ERROR: quota', 'delivered'),
        (b'', None, 'ERROR: quota', 'ambiguous'),
        (b'', 1, 'connection reset', 'ambiguous'),
        (b'', 1, 'ERROR: usage limit reached', 'quota'),
        (b'', 2, 'ERROR: usage limit reached', 'ambiguous'),
        (b'', 1, 'ERROR: usage limit reached after delivery', 'ambiguous'),
        (b'', 1, 'ERROR: rate limit unknown', 'ambiguous'),
        (b'', 0, '', 'ambiguous'),
        (b'', 0, 'ERROR: quota', 'ambiguous'),
        (b'', -9, 'ERROR: quota', 'ambiguous'),
        (b'', 1, 'ERROR: quota\nunknown event', 'ambiguous'),
    ],
)
def test_timeout_and_status_never_authorize_reroll(tmp_path, monkeypatch, raw, code, detail, status):
    store = Capture(tmp_path / 'run.db', min_free_bytes=0)
    store.create([FIRST], model='fixture', effort='high')

    def worker(wire):
        prompt = wire.split(b'\0', 1)[1].decode()
        return receipt_for(Delivery(raw, HEADER + prompt + '\n' + HOOKS + detail, code), prompt=prompt)

    held = store.capture(*FIRST, worker)
    assert (held.raw, held.exit_code, held.timed_out, held.status) == (raw, code, code is None, status)
    assert not eligible(held)
    future = time.time() + 10**7
    monkeypatch.setattr(time, 'time', lambda: future)
    reopened = Capture(store.path)
    assert reopened.history(*FIRST[:2]) == [held]
    if status == 'quota':
        with pytest.raises(CaptureError, match='paused'):
            reopened.capture(*FIRST, lambda _: pytest.fail('retry'))
    else:
        assert reopened.capture(*FIRST, lambda _: pytest.fail('retry')) == held


def test_pending_has_no_retry_ttl(tmp_path, monkeypatch):
    store = Capture(tmp_path / 'run.db', min_free_bytes=0)
    store.create([FIRST], model='fixture', effort='high')

    def interrupt(_):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        store.capture(*FIRST, interrupt)
    future = time.time() + 10**7
    monkeypatch.setattr(time, 'time', lambda: future)
    store.resume()
    with pytest.raises(CaptureError, match='pending'):
        Capture(store.path).capture(*FIRST, lambda _: pytest.fail('retry'))
    assert store.history(*FIRST[:2]) == [None]


@pytest.mark.parametrize('timeout', [False, True])
def test_exact_invocation_and_output_channel(tmp_path, monkeypatch, timeout):
    calls = []

    def intercept(command, **options):
        calls.append(1)
        contract = Path(command[command.index('--output-schema') + 1])
        out = Path(command[command.index('-o') + 1])
        assert command == [
            'offline-only',
            'exec',
            '--ephemeral',
            '--skip-git-repo-check',
            '--sandbox',
            'read-only',
            '--color',
            'never',
            '-m',
            'fixture',
            '-c',
            'model_reasoning_effort="high"',
            '--output-schema',
            str(contract),
            '-o',
            str(out),
            '-',
        ]
        assert not list(options['cwd'].iterdir())
        assert (
            options['timeout'] == 720
            and options['stdout'] == subprocess.DEVNULL
            and options['stderr'] == subprocess.PIPE
        )
        assert contract.read_bytes() + b'\0' + options['input'] == WIRE
        out.write_bytes(RAW)
        if timeout:
            raise subprocess.TimeoutExpired(command, 720, output=b'wrong channel', stderr=log().encode())
        return subprocess.CompletedProcess(command, 0, stderr=log().encode())

    monkeypatch.setattr(subprocess, 'run', intercept)
    store = Capture(tmp_path / 'run.db', min_free_bytes=0)
    store.create([FIRST], model='fixture', effort='high')
    author = CodexAuthor('fixture', executable='offline-only')

    def worker(wire):
        schema, source = wire.split(b'\0', 1)
        prompt = source.decode()
        return request_receipt(author, prompt, decode_document(schema))

    assert not calls
    reply = store.capture(*FIRST, worker)
    assert reply.raw == RAW and reply.timed_out is timeout and eligible(reply) is not timeout
    assert Capture(store.path).capture(*FIRST, worker) == reply
    with pytest.raises(CaptureError, match='manifest'):
        store.capture('a', '1', WIRE + b'!', worker)
    assert len(calls) == 1
    assert b'UserPromptSubmit' not in store.path.read_bytes()


def test_output_is_not_an_event_stream():
    raw = b'{"type":"command_execution"}'
    reply = receipt_for(Delivery(raw, log(body=raw), 0), prompt=SOURCE)
    assert reply.tool is False and eligible(reply)


@pytest.mark.parametrize(
    'fields',
    [
        {'tokens': -1},
        {'tokens': 10**18},
        {'raw': 'text'},
        {'raw': b''},
        {'status': 'refused'},
        {'tool': 0},
        {'tokens': False},
        {'session': ' '},
        {'exit_code': False},
        {'timed_out': None},
        {'model': 'other'},
        {'effort': 'other'},
        {'tool': None},
        {'session': 'bad'},
    ],
)
def test_replayed_metadata_requires_valid_types_and_identity(fields):
    assert not eligible(replace(OK, **fields))


@pytest.mark.parametrize('change', ['hidden', 'wrong-model', 'wrong-effort'])
def test_invalid_receipt_commits_before_error_and_never_redispatches(tmp_path, change):
    store = Capture(tmp_path / 'invalid.db', min_free_bytes=0)
    store.create([FIRST], model='fixture', effort='high')
    text = {
        'hidden': log(event='  exec\n'),
        'wrong-model': log().replace('fixture', 'bad'),
        'wrong-effort': log().replace('high', 'low'),
    }[change]
    reply = receipt_for(Delivery(RAW, text, 0), prompt=SOURCE)
    with pytest.raises(CaptureError):
        store.capture(*FIRST, lambda _: reply)
    assert store.history(*FIRST[:2]) == [reply]
    assert reply.raw == RAW and reply.tokens == 1234
    with pytest.raises(CaptureError):
        Capture(store.path).capture(*FIRST, lambda _: pytest.fail('retry'))


def test_error_before_answer_cannot_certify_clean_exit():
    reply = receipt_for(Delivery(RAW, log(event='ERROR: transport interrupted\n'), 0), prompt=SOURCE)
    assert reply.raw == RAW and not eligible(reply)


@pytest.mark.parametrize('workdir', ['/var/tmp/a b/empty', r'C:\Temp\a b\empty'])
def test_pinned_envelope_across_scratch_paths(workdir):
    warning = 'WARNING: This thread is configured to ask a human for approval. Requests are rejected.\n'
    text = log().replace('/tmp/empty', workdir).replace(HOOKS, '')
    assert receipt_for(Delivery(RAW, warning + text, 0), prompt=SOURCE) == OK


@pytest.mark.parametrize('prefix', ['WARNING: unknown transport\n', 'exec\n', 'provider: unsafe\n'])
def test_unknown_preamble_blocks_admission(prefix):
    reply = receipt_for(Delivery(RAW, prefix + log(), 0), prompt=SOURCE)
    assert reply.raw == RAW and not eligible(reply)


def test_unbound_source_cannot_supply_tool_evidence():
    text = log('exec\nERROR: quota').replace('provider: openai', 'provider: unsafe')
    reply = receipt_for(Delivery(RAW, text, 0), prompt='exec\nERROR: quota')
    assert reply.tool is None and not eligible(reply)


def test_incomplete_usage_does_not_turn_answer_into_tool_evidence():
    raw = b'{"type":"web_search"}'
    text = log(body=raw).split('tokens used')[0]
    reply = receipt_for(Delivery(raw, text, 0), prompt=SOURCE)
    assert reply.tool is None and reply.raw == raw and not eligible(reply)


def test_lossy_echo_cannot_certify_output():
    reply = receipt_for(Delivery(b'\xff', log(body='\ufffd'.encode()), 0), prompt=SOURCE)
    assert reply.raw == b'\xff' and not eligible(reply)


def test_quota_in_echo_alone_cannot_release_a_claim():
    prompt = 'ERROR: rate limit'
    reply = receipt_for(Delivery(b'', HEADER + prompt + '\n' + HOOKS, 1), prompt=prompt)
    assert reply.status == 'ambiguous'


def test_ready_leaves_session_claims_to_the_caller():
    seen = set()
    assert ready(OK, model='fixture', effort='high', seen=seen)
    assert not seen
    seen.add(SESSION)
    assert not ready(OK, model='fixture', effort='high', seen=seen)


def test_intermediate_message_cannot_hide_tool_evidence():
    text = log(event='codex\nChecking a detail.\nexec\n')
    reply = receipt_for(Delivery(RAW, text, 0), prompt=SOURCE)
    assert reply.tool is True and reply.tokens == 1234 and not eligible(reply)


def test_warning_about_bypassing_approval_is_not_the_interactive_notice():
    text = 'WARNING: This thread bypasses approval and runs without sandboxing.\n' + log()
    reply = receipt_for(Delivery(RAW, text, 0), prompt=SOURCE)
    assert not eligible(reply)


def test_error_with_tool_evidence_cannot_authorize_quota_resume():
    text = HEADER + SOURCE + '\nERROR: quota {"type":"mcp_tool_call"}\n'
    reply = receipt_for(Delivery(b'', text, 1), prompt=SOURCE)
    assert reply.status == 'ambiguous' and reply.tool is True


@pytest.mark.parametrize(('model', 'effort'), [('', 'high'), ('fixture', ' ')])
def test_replay_cannot_approve_missing_settings(model, effort):
    reply = replace(OK, model=model, effort=effort)
    assert not ready(reply, model=model, effort=effort, seen=set())


@pytest.mark.parametrize(
    ('detail', 'statuses'),
    [
        ('connection reset after delivery, quota unknown', ['ambiguous']),
        ('disk quota exceeded while writing reply', ['ambiguous']),
        ('usage limit reached', ['quota', 'delivered']),
    ],
)
def test_resume_retries_only_confirmed_provider_quota(tmp_path, detail, statuses):
    store = Capture(tmp_path / 'run.db', min_free_bytes=0)
    store.create([FIRST], model='fixture', effort='high')
    calls = []

    def worker(wire):
        calls.append(wire)
        if len(calls) == 1:
            return receipt_for(Delivery(b'', HEADER + SOURCE + '\nERROR: ' + detail, 1), prompt=SOURCE)
        return replace(OK, session=SESSION[:-1] + '2')

    store.capture(*FIRST, worker)
    reopened = Capture(store.path)
    reopened.resume()
    reopened.capture(*FIRST, worker)
    assert calls == [WIRE] * len(statuses)
    assert [r.status for r in reopened.reconcile([FIRST])[FIRST[:2]]] == statuses


def test_untrusted_version_cannot_authorize_quota():
    text = HEADER.replace('0.177.1', '99.0.0') + SOURCE + '\nERROR: usage limit reached'
    assert receipt_for(Delivery(b'', text, 1), prompt=SOURCE).status == 'ambiguous'


def test_cli_pin_tracks_resolved_binary_and_version(tmp_path, monkeypatch):
    monkeypatch.setenv('PATH', str(tmp_path))
    cli = tmp_path / 'provider'
    (tmp_path / 'codex').symlink_to(cli)
    cli.write_text('#!/bin/sh\n[ "$1" = --version ] || exit 2\necho codex-cli 0.177.1\n')
    cli.chmod(0o700)
    pin = identify_cli()
    assert pin == {
        'executable': str(cli.resolve()),
        'version': '0.177.1',
        'sha256': sha256(cli.read_bytes()).hexdigest(),
    }
    cli.write_text(cli.read_text() + '# replacement\n')
    assert identify_cli()['sha256'] != pin['sha256']
    cli.write_text(cli.read_text().replace('0.177.1', '99.0.0'))
    with pytest.raises(CaptureError, match='version'):
        identify_cli()
    cli.unlink()
    with pytest.raises(CaptureError):
        identify_cli()


@pytest.mark.parametrize(
    ('failure', 'output', 'expected'),
    [
        (FileNotFoundError, None, Response('nondelivery')),
        (PermissionError, None, Response('nondelivery')),
        (BrokenPipeError, None, Response('ambiguous')),
        (FileNotFoundError, RAW, Response('ambiguous', RAW)),
        (OSError, RAW, Response('ambiguous', RAW)),
    ],
)
def test_only_launcher_failure_releases_claim(tmp_path, monkeypatch, failure, output, expected):
    calls = []

    def interrupt(command, **kwargs):
        calls.append(command[1])
        if output is not None:
            Path(command[command.index('-o') + 1]).write_bytes(output)
        raise failure('offline missing binary or interrupted execution')

    monkeypatch.setattr(subprocess, 'run', interrupt)
    author = CodexAuthor('fixture', executable='offline-only')
    ledger = Capture(tmp_path / 'run.db', min_free_bytes=0)
    ledger.create([FIRST], model='fixture', effort='high')

    def worker(wire):
        schema, source = wire.split(b'\0', 1)
        return request_receipt(author, source.decode(), decode_document(schema))

    assert ledger.capture(*FIRST, worker) == expected
    assert ledger.history(*FIRST[:2]) == [expected]
    ledger.resume()
    future = time.time() + 100
    monkeypatch.setattr(time, 'time', lambda: future)
    second = ledger.capture(*FIRST, lambda _: OK)
    assert second == (OK if expected.status == 'nondelivery' else expected)
    assert calls == ['exec']
