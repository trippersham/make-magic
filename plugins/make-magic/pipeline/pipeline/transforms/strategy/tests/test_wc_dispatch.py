"""No provider in these tests. Use real request generation, receipt parsing, and SQLite."""

import sqlite3
from dataclasses import replace

import pytest

from pipeline.transforms.strategy.structured_author import CodexAuthor, Delivery
from pipeline.transforms.strategy.tests.test_wc_capture import log
from pipeline.transforms.strategy.tests.test_wc_requests import fixtures, settings
from tools.mechanical_capture import CaptureError
from tools.whole_card_dispatch import execute
from tools.whole_card_requests import freeze, prepare


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(
        'tools.whole_card_dispatch.identify_cli',
        lambda: {'executable': 'offline', 'version': 'fixture', 'sha256': '1' * 64},
    )
    data = {'a': fixtures()['First']}
    config = settings().model_copy(update={'model': 'fixture'})
    baseline = freeze(data)
    calls = []

    def request(self, prompt, *, schema):
        calls.append(prompt)
        return Delivery(b'{"x":1}', log(prompt).replace('000000000001', f'{len(calls):012d}'), 0)

    monkeypatch.setattr(CodexAuthor, 'request', request)
    prepare(tmp_path, data, baseline, config)
    return data, baseline, config, calls


def test_durable_first_delivery_and_cold_replay(tmp_path, run):
    cards, base, config, calls = run
    first = execute(tmp_path, cards, base, config)
    assert first['delivered'] == 4 and first['tokens'] == 4 * 1234
    assert execute(tmp_path, cards, base, config) == first and len(calls) == 4


def test_preflight_refuses_tamper_in_later_slot_before_first_call(tmp_path, run):
    cards, base, config, calls = run
    path = tmp_path / 'requests.json'
    path.write_bytes(path.read_bytes().replace(b'candidate-2', b'other-2'))
    with pytest.raises(ValueError, match='changed'):
        execute(tmp_path, cards, base, config)
    assert not calls and not (tmp_path / 'capture.db').exists()


@pytest.mark.parametrize('failure', ['timeout', 'tool', 'wrong', 'exit', 'duplicate'])
def test_rejected_transport_is_retained_and_not_reissued(tmp_path, run, monkeypatch, failure):
    cards, base, config, calls = run
    normal = CodexAuthor.request

    def invalid(self, prompt, *, schema):
        receipt = normal(self, prompt, schema=schema)
        if failure == 'duplicate':
            return replace(receipt, diagnostics=log(prompt))
        if failure == 'exit':
            return replace(receipt, status=1)
        if failure == 'tool':
            return replace(receipt, diagnostics=log(prompt, 'exec\n'))
        if failure == 'wrong':
            return replace(receipt, diagnostics=log(prompt).replace('model: fixture', 'model: other'))
        return replace(receipt, status=None)

    monkeypatch.setattr(CodexAuthor, 'request', invalid)
    for _ in range(2):
        with pytest.raises(CaptureError):
            execute(tmp_path, cards, base, config)
    assert len(calls) == (2 if failure == 'duplicate' else 1)
    with sqlite3.connect(tmp_path / 'capture.db') as db:
        assert db.execute('SELECT raw FROM attempts').fetchall() == [(b'{"x":1}',)] * len(calls)


@pytest.mark.parametrize(
    'change',
    [
        "UPDATE campaign SET model='other'",
        "DELETE FROM inputs WHERE arm='candidate-2'",
        "UPDATE attempts SET raw=x'0102'",
        'UPDATE attempts SET raw=NULL,finished=NULL,seal=NULL,receipt=NULL',
    ],
)
def test_resume_preflights_entire_ledger_before_new_dispatch(tmp_path, run, change):
    cards, base, config, calls = run
    execute(tmp_path, cards, base, config, limit=1)
    assert len(calls) == 1
    with sqlite3.connect(tmp_path / 'capture.db') as db:
        db.execute(change)
    with pytest.raises(CaptureError):
        execute(tmp_path, cards, base, config)
    assert len(calls) == 1


def test_pause_and_resume(tmp_path, run):
    cards, base, config, calls = run
    assert execute(tmp_path, cards, base, config, limit=1)['delivered'] == 1
    (tmp_path / 'PAUSE').touch()
    assert execute(tmp_path, cards, base, config)['delivered'] == 1
    assert len(calls) == 1
    (tmp_path / 'PAUSE').unlink()
    assert execute(tmp_path, cards, base, config)['delivered'] == 4
    assert len(calls) == 4


@pytest.mark.parametrize('lost', ['started', 'capture.db'])
def test_lost_resume_file_never_opens_fresh_campaign(tmp_path, run, lost):
    data, base, config, calls = run
    execute(tmp_path, data, base, config, limit=1)
    (tmp_path / lost).unlink()
    with pytest.raises(CaptureError):
        execute(tmp_path, data, base, config)
    assert len(calls) == 1


def test_scratch_space_checked_before_request(tmp_path, run, monkeypatch):
    from tools import whole_card_dispatch as d

    data, base, config, calls = run

    def exhausted(*args):
        raise ValueError('disk full')

    monkeypatch.setattr(d, 'require_storage', exhausted)
    with pytest.raises(ValueError, match='disk full'):
        execute(tmp_path, data, base, config)
    assert not calls


def test_report_separates_provider_acceptance_and_semantics(tmp_path, run):
    from tools import whole_card_dispatch as d

    data, base, config, calls = run
    execute(tmp_path, data, base, config, limit=1)
    partial = d.report(tmp_path, data, config, arm='baseline')
    assert partial['counts'] == {'schema-invalid': 1, 'missing': 1}
    assert d.report(tmp_path, data, config, arm='candidate')['counts'] == {'missing': 2}
    assert len(calls) == 1
    execute(tmp_path, data, base, config)
    assert d.report(tmp_path, data, config, arm='candidate')['counts'] == {'schema-invalid': 2}
    assert len(calls) == 4


def test_offline_report_rejects_wrong_author(tmp_path, run, monkeypatch):
    from tools import whole_card_dispatch as d

    data, base, config, calls = run
    execute(tmp_path, data, base, config)
    monkeypatch.setattr(d, 'freeze', lambda _: base.model_copy(update={'extraction': 999}))
    with pytest.raises(ValueError, match='installation'):
        d.report(tmp_path, data, config, arm='baseline')
    assert len(calls) == 4


def test_live_contract_requires_graph_witness_and_never_retries_bad_json(tmp_path, run):
    from tools import whole_card_dispatch as d

    data, _, config, calls = run
    for _ in range(2):
        with pytest.raises(CaptureError, match='schema-invalid'):
            d.probe(tmp_path, data['a'], config)
    assert len(calls) == 1


def test_live_contract_replays_exact_witness_and_rejects_changed_input(tmp_path, run, monkeypatch):
    import json

    from pipeline.transforms.strategy.tests.test_wc_admission import DRAW
    from pipeline.transforms.strategy.tests.test_wc_release import REPLY
    from tools import whole_card_dispatch as d

    data, _, config, calls = run

    def actual(self, prompt, *, schema):
        calls.append(prompt)
        raw = json.dumps(REPLY).encode()
        return Delivery(raw, log(prompt, body=raw), 0)

    monkeypatch.setattr(CodexAuthor, 'request', actual)
    data['a'] = DRAW
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    for _ in range(2):
        assert d.probe(tmp_path, data['a'], config)['retained'] > 0
    with pytest.raises((ValueError, CaptureError)):
        d.probe(tmp_path, {**data['a'], 'name': 'Other'}, config)
    assert len(calls) == 1


@pytest.mark.parametrize('field,changed', [('native', ['a']), ('slots', []), ('sources', {})])
def test_offline_dispositions_recheck_plan(tmp_path, run, field, changed):
    import json

    from tools.whole_card_dispatch import report

    data, base, config, calls = run
    execute(tmp_path, data, base, config, limit=1)
    path = tmp_path / 'requests.json'
    path.write_text(json.dumps({**json.loads(path.read_bytes()), field: changed}))
    with pytest.raises(ValueError):
        report(tmp_path, data, config, arm='baseline')
    assert len(calls) == 1


def test_bad_transport_blocks_dispatch_but_preserves_denominator(tmp_path, run, monkeypatch):
    from tools.whole_card_dispatch import report

    data, base, config, calls = run
    normal = CodexAuthor.request

    def invalid(self, prompt, *, schema):
        return replace(normal(self, prompt, schema=schema), diagnostics=log(prompt, 'exec\n'))

    monkeypatch.setattr(CodexAuthor, 'request', invalid)
    with pytest.raises(CaptureError):
        execute(tmp_path, data, base, config)
    assert report(tmp_path, data, config, arm='baseline')['counts'] == {'invalid-transport': 1, 'missing': 1}
    assert report(tmp_path, data, config, arm='candidate')['counts'] == {'missing': 2}
    assert len(calls) == 1


def test_changed_executable_blocks_resume(tmp_path, run, monkeypatch):
    data, base, config, calls = run
    execute(tmp_path, data, base, config, limit=1)
    monkeypatch.setattr(
        'tools.whole_card_dispatch.identify_cli',
        lambda: {'executable': 'changed', 'version': 'fixture', 'sha256': '2' * 64},
    )
    with pytest.raises(ValueError, match='changed'):
        execute(tmp_path, data, base, config)
    assert len(calls) == 1
