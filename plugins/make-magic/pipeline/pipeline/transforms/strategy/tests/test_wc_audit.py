"""Use the real campaign CLI and sealed ledgers with an offline author transport."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from pipeline.transforms.strategy import direct_graph
from pipeline.transforms.strategy.structured_author import CodexAuthor, Delivery
from pipeline.transforms.strategy.tests.test_extraction_repair import draw, wire
from pipeline.transforms.strategy.tests.test_wc_capture import log
from pipeline.transforms.strategy.tests.test_wc_cli import study_args
from pipeline.transforms.strategy.tests.test_wc_judgment import record_execution, register_study
from pipeline.transforms.strategy.tests.test_wc_release import REPLY
from tools import codex_receipt, whole_card_contract, whole_card_dispatch
from tools.mechanical_capture import CaptureError
from tools.whole_card import main
from tools.whole_card_requests import freeze

DRY = ['prepare', '--dry-run']
LIVE = ['capture', '--cohort', 'development', '--live', '--limit', '4']
TRIAL = ['contract', '--provider', '--live']


@pytest.mark.parametrize('variant', ['candidate', 'relabeled', 'private', 'unapproved'])
def test_self_consistent_replacements_cannot_authorize_a_campaign(tmp_path, monkeypatch, variant):
    if variant == 'private':
        approved = tmp_path / 'approved'
        approved.mkdir()
        study_args(approved, monkeypatch)
    work, _, args = study_args(tmp_path, monkeypatch, variant=variant)
    if variant == 'unapproved':
        monkeypatch.delenv('MAKE_MAGIC_PAIRED_SHA256')

    def forbid_dispatch(*args, **kwargs):
        pytest.fail('replacement evidence reached the provider')

    monkeypatch.setattr(CodexAuthor, 'request', forbid_dispatch)
    monkeypatch.setattr(whole_card_contract, 'check_contract', forbid_dispatch)
    for stage in (DRY, TRIAL, LIVE):
        with pytest.raises(ValueError):
            main([*args, *stage])
    assert not (work / 'requests.json').exists()
    assert not (work / 'provider').exists()


def test_losing_probe_evidence_cannot_release_a_colliding_session(monkeypatch, capsys):
    with TemporaryDirectory() as tmp:
        work, inputs, args = study_args(Path(tmp), monkeypatch)
        monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
        candidate = freeze(inputs)
        stamp = candidate.model_dump(include={'contract', 'extraction', 'derivation'})
        monkeypatch.setattr(whole_card_contract, 'check_contract', lambda *, wheel: dict(stamp, wheel=wheel))
        pin = {'executable': 'offline', 'version': 'fixture'}
        for module in (codex_receipt, whole_card_dispatch):
            monkeypatch.setattr(module, 'identify_cli', lambda: pin)
        replies = [(10, json.dumps(REPLY).encode()), (1, json.dumps(REPLY).encode()), (10, wire(draw(1), draw(2)))]

        def request(self, prompt, *, schema):
            assert replies, 'unexpected dispatch'
            session, raw = replies.pop(0)
            return Delivery(raw, log(prompt, body=raw).replace('000000000001', f'{session:012d}', 1), 0)

        monkeypatch.setattr(CodexAuthor, 'request', request)

        def invoke(*stage):
            main([*args, *stage])
            return json.loads(capsys.readouterr().out)

        assert invoke(*DRY)['calls'] == 0
        invoke('contract', '--wheel')
        assert invoke(*TRIAL)['retained']
        with pytest.raises(ValueError, match='rubric'):
            invoke(*LIVE)
        assert len(replies) == 2
        register_study(work, monkeypatch, invoke)
        with pytest.raises(CaptureError, match='Unverified'):
            invoke(*LIVE)
        assert not replies

        def forbid_compile(*args, **kwargs):
            pytest.fail('probe collision reached the compiler')

        monkeypatch.setattr(direct_graph, 'compile_card', forbid_compile)
        audit = ('admissions', '--arm', 'candidate')
        original = invoke(*audit)
        assert original['counts'] == {'invalid-transport': 1, 'missing': 5}
        for name in (
            'started',
            'capture.db',
            'cli.json',
            'provider',
            'probe.json',
            'provider/capture.db',
            'provider/started',
            'provider/cli.json',
        ):
            path = work / name
            saved = path.rename(work / 'aside')
            for stage in (audit, TRIAL, LIVE):
                with pytest.raises((ValueError, CaptureError)):
                    invoke(*stage)
                assert not path.exists()
            saved.rename(path)
            assert invoke(*audit) == original


def test_judgment_binds_both_repeats_per_arm_and_refuses_reused_evidence(tmp_path, monkeypatch, capsys):
    from itertools import count

    from pipeline.transforms.strategy.tests.test_wc_current import store

    work, inputs, args = study_args(tmp_path, monkeypatch)
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    candidate = freeze(inputs)
    stamp = candidate.model_dump(include={'contract', 'extraction', 'derivation'})
    monkeypatch.setattr(whole_card_contract, 'check_contract', lambda *, wheel: dict(stamp, wheel=wheel))
    for module in (codex_receipt, whole_card_dispatch):
        monkeypatch.setattr(module, 'identify_cli', lambda: {'executable': 'offline', 'version': 'fixture'})
    sessions = count(1)

    def request(self, prompt, *, schema):
        raw = json.dumps(REPLY).encode()
        session = next(sessions)
        return Delivery(raw, log(prompt, body=raw).replace('000000000001', f'{session:012d}', 1), 0)

    monkeypatch.setattr(CodexAuthor, 'request', request)

    def invoke(*stage):
        main([*args, *stage])
        return json.loads(capsys.readouterr().out)

    invoke(*DRY)
    pin = register_study(work, monkeypatch, invoke)
    invoke('contract', '--wheel')
    invoke(*TRIAL)
    assert [invoke(*LIVE)['delivered'] for _ in range(3)] == [4, 8, 12]
    opts = ['--cohort', 'development']
    ledger = invoke('receipts', *opts)
    assert len({digest for group in ledger.values() for digest in group.values()}) == 12

    def review(layer, name):
        observations = [
            {
                'id': f'fact-{key}.{line}{suffix}',
                'source': key,
                'proof': f'{key}.{line}' + ('/other' if suffix == '/other' else ''),
                'status': 'incompatible'
                if suffix == '/other'
                else ('missing' if name == 'candidate-2' and key == 'c' and line == 2 else 'compatible'),
                'detail': f'{key} synthetic probe for {line}',
            }
            for key in inputs
            for line in (1, 2)
            for suffix in ('/yes', '/other')
        ]
        claims = {f'fact-{key}.{line}': key for key in inputs for line in (1, 2)}
        return {
            'receipts': ledger[name],
            'findings': {uid: {'status': 'supported', 'detail': 'Observed supplier for ' + uid} for uid in claims},
            'evidence': {
                uid: {'receipt': ledger[name][key], 'layer': layer, 'location': 'audit/' + uid}
                for uid, key in claims.items()
            }
            | {
                o['id']: {'receipt': ledger[name][o['source']], 'layer': layer, 'location': 'probe/' + o['id']}
                for o in observations
            },
            'reviewer': 'reviewer',
            'extras_checked': list(inputs),
            'observations': {
                'version': 'observations-v1',
                'layer': layer,
                'delivered': list(inputs),
                'extras': [],
                'observations': observations,
            },
        }

    packets = {
        'version': 'judgments-v2',
        'registration': pin,
        **{layer: {name: review(layer, name) for name in ledger} for layer in ('extraction', 'graph')},
    }

    def submit():
        record_execution(work, packets)
        verdict = store(work, 'judgments.json', packets)
        monkeypatch.setenv('MAKE_MAGIC_JUDGMENTS_SHA256', verdict['sha256'])
        return invoke('judge', *opts)

    packets['graph']['candidate-2'] = packets['graph']['candidate-1']
    with pytest.raises(ValueError, match='receipt'):
        submit()
    assert not (work / 'judged.json').exists()
    packets['graph']['candidate-2'] = review('graph', 'candidate-2')
    scored = submit()['scores']
    for group in scored.values():
        assert group['original']['reports']['candidate-2']['complete'] == ['a', 'b']
        assert group['promoted']['reports']['candidate-2']['complete'] == []
        changes = group['all']['changes']
        assert changes['baseline-2/candidate-2']['lost'] == ['fact-c.2/yes']
        assert changes['candidate-1/candidate-2']['broken_cards'] == ['c']
    assert next(sessions) == 14
    (work / 'scoring.json').unlink()
    with pytest.raises(ValueError, match='pre-delivery'):
        invoke('register', *opts)
