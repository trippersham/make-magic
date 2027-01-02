"""Candidate evidence is independent of a frozen baseline's original failures."""

import json
import os
from copy import deepcopy
from hashlib import sha256

import pytest

from pipeline.transforms.strategy import machine_vocab as mv
from pipeline.transforms.strategy.tests.test_wc_questions import fixture
from tools import whole_card_calibration as calibration
from tools.whole_card import main


def store(folder, name, data):
    raw = json.dumps(data).encode()
    (folder / name).write_bytes(raw)
    return {'path': name, 'sha256': sha256(raw).hexdigest()}


def setup_study(root, monkeypatch, change=None):
    panel, questions = fixture(root)
    expected = {'a/test': {'original': False, 'diagnostics': ['unavailable']}}
    study = store(
        root,
        'campaign.json',
        {
            'version': 'campaign-v1',
            'inventory': panel.digest,
            'ids': [q['id'] for q in questions['questions']],
            'questions': store(root, 'q.json', questions),
            'expected': expected,
        },
    )
    sample = {
        'reference': True,
        'diagnostics': [],
        'locations': [],
        'gaps': [],
        'document': sha256(b'{}').hexdigest(),
        'evidence': {'original': True, 'alternate': False},
    }
    mutation = dict(sample, reference=False, document='1' * 64, evidence={'original': True, 'alternate': True})
    item = {
        'id': 'a/test',
        'source': 'A',
        'path': '/field',
        'original': sample,
        'restored': deepcopy(sample),
        'changed': mutation,
        'method': 'graph',
    }
    challenge = {'a/test': {'path': '/field', 'document': mutation['document'], 'method': 'graph', 'diagnostics': []}}
    capture = {
        'version': 'candidate-controls-v2',
        'production': calibration.production_digest(),
        'extraction': mv.EXTRACTION_VERSION,
        'derivation': mv.DERIVATION_VERSION,
        'author': mv.author_contract(),
        'controls': [item],
    }
    if change:
        change(capture, item)
    proof = store(root, 'proof.json', capture)
    controls = root / 'controls'
    controls.mkdir()
    raw = json.dumps(
        {'study': study, 'challenges': challenge, 'capture': proof, 'production': calibration.production_digest()}
    ).encode()
    pin = sha256(raw).hexdigest()
    (controls / f'{pin}.json').write_bytes(raw)
    monkeypatch.setenv('MAKE_MAGIC_CONTROLS_SHA256', pin)
    work = root / 'work'
    work.mkdir()
    return ['--workspace', str(work), '--evidence', str(root), 'calibrate']


def test_current_replay_can_recover_a_blocked_control_without_altering_the_baseline(tmp_path, monkeypatch, capsys):
    args = setup_study(tmp_path, monkeypatch)
    for scope in (['--all'], ['--case', 'a']):
        main([*args, *scope])
        actual = json.loads(capsys.readouterr().out)
        assert actual['detected'] == actual['restored'] == ['a/test']
        assert actual['methods'] == {'a/test': 'graph'}
        assert 'precision' not in actual
    with pytest.raises(ValueError, match='case'):
        main([*args, '--case', 'c'])
    assert not (tmp_path / 'work' / 'calibration.json').exists()


@pytest.mark.parametrize(
    'change',
    [
        lambda suite, row: suite.pop('production'),
        lambda suite, row: suite.update(author='f' * 64),
        lambda suite, row: suite['controls'].append(deepcopy(row)),
        lambda suite, row: row.update(source='B'),
        lambda suite, row: row.update(path='/other'),
        lambda suite, row: row['original'].update(document='2' * 64),
        lambda suite, row: row['original'].update(gaps=[1]),
        lambda suite, row: row['changed'].update(reference=True),
        lambda suite, row: row['changed'].update(evidence=row['original']['evidence']),
        lambda suite, row: row['changed'].update(evidence={'other': False}),
        lambda suite, row: row['restored'].update(evidence={'original': False}),
        lambda suite, row: row.update(method='reference'),
    ],
)
def test_changed_evidence_cannot_get_credit(tmp_path, monkeypatch, change):
    args = setup_study(tmp_path, monkeypatch, change)
    with pytest.raises(ValueError):
        main([*args, '--all'])


def test_changed_graph_cannot_reuse_author_controls(tmp_path, monkeypatch):
    args = setup_study(tmp_path, monkeypatch)
    monkeypatch.setattr(calibration, 'production_digest', lambda: '0' * 64)
    with pytest.raises(ValueError, match='implementation'):
        main([*args, '--all'])


@pytest.mark.parametrize('pin', ['', '../not-an-id', 'f' * 64])
def test_requires_the_reviewed_control_pin(tmp_path, monkeypatch, pin):
    args = setup_study(tmp_path, monkeypatch)
    original = os.environ['MAKE_MAGIC_CONTROLS_SHA256']
    assert original != pin
    monkeypatch.setenv('MAKE_MAGIC_CONTROLS_SHA256', pin)
    with pytest.raises(ValueError, match='control pin'):
        main([*args, '--all'])


def test_unrepresentable_mutation_proves_migration_rejection_only(tmp_path, monkeypatch, capsys):
    def changed(_, item):
        item.update(method='migration')
        item['changed'].update(diagnostics=['migration'], locations=[item['path']], evidence={})

    args = setup_study(tmp_path, monkeypatch, changed)

    pin = os.environ['MAKE_MAGIC_CONTROLS_SHA256']
    packet = json.loads((tmp_path / 'controls' / f'{pin}.json').read_bytes())
    challenge = packet['challenges']['a/test']
    challenge.update(method='migration', diagnostics=['migration'])
    raw = json.dumps(packet).encode()
    pin = sha256(raw).hexdigest()
    (tmp_path / 'controls' / f'{pin}.json').write_bytes(raw)
    monkeypatch.setenv('MAKE_MAGIC_CONTROLS_SHA256', pin)
    main([*args, '--all'])
    actual = json.loads(capsys.readouterr().out)
    assert actual['methods'] == {'a/test': 'migration'}
    capture = calibration.Capture.model_validate(json.loads((tmp_path / 'proof.json').read_bytes()))
    row = capture.controls[0]
    for update in ({'locations': ['/other']}, {'evidence': {'invented': True}}, {'gaps': [1]}):
        mutant = row.model_copy(deep=True)
        mutant.changed = mutant.changed.model_copy(update=update)
        with pytest.raises(ValueError):
            calibration._contrast(mutant, {}, challenge)


def test_reissuing_manifest_cannot_rebind_old_results_to_a_different_graph(tmp_path, monkeypatch):
    args = setup_study(tmp_path, monkeypatch)
    pin = os.environ['MAKE_MAGIC_CONTROLS_SHA256']
    manifest = json.loads((tmp_path / 'controls' / f'{pin}.json').read_bytes())
    monkeypatch.setattr(calibration, 'production_digest', lambda: '3' * 64)
    manifest['production'] = calibration.production_digest()
    raw = json.dumps(manifest).encode()
    digest = sha256(raw).hexdigest()
    (tmp_path / 'controls' / f'{digest}.json').write_bytes(raw)
    monkeypatch.setenv('MAKE_MAGIC_CONTROLS_SHA256', digest)
    with pytest.raises(ValueError, match='captured'):
        main([*args, '--all'])
