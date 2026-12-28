"""The offline campaign never dispatches or adopts a changed evidence root on resume."""

import json
from hashlib import sha256

import pytest

from pipeline.transforms.strategy.tests.test_wc_questions import fixture
from tools.whole_card import main


def test_campaign_resume_binds_original_panel_and_rejects_changed_evidence(tmp_path):
    panel, questions = fixture(tmp_path)

    def pin(name, data):
        raw = json.dumps(data).encode()
        (tmp_path / name).write_bytes(raw)
        return {'path': name, 'sha256': sha256(raw).hexdigest()}

    controls = {
        'controls': [
            {
                'id': 'first',
                'original': True,
                'detected': True,
                'restored': True,
                'reason': 'evidence',
                'diagnostics': [],
            }
        ]
    }
    spec = {
        'version': 'expectations-v1',
        'layer': 'graph',
        'subjects': ['a'],
        'checks': [
            {'source': 'a', 'id': 'target', 'witness': 'receipt', 'expect': 'compatible'},
            {'source': 'a', 'id': 'decoy', 'witness': 'other', 'expect': 'incompatible'},
        ],
    }

    def replay(yes, no):
        return {
            'version': 'observations-v1',
            'layer': 'graph',
            'delivered': ['a'],
            'extras': [],
            'observations': [
                {'source': 'a', 'id': 'target', 'proof': 'receipt', 'status': yes},
                {'source': 'a', 'id': 'decoy', 'proof': 'other', 'status': no},
            ],
        }

    normal = replay('compatible', 'incompatible')
    replays = {
        'original': normal,
        'equivalent': normal,
        'restored': normal,
        'broadened': replay('compatible', 'compatible'),
        'narrowed': replay('incompatible', 'incompatible'),
    }
    trial = {**controls, 'replays': replays}
    study = {
        'probes': {'spec': spec, 'lost': ['target'], 'invented': ['decoy']},
        'version': 'campaign-v1',
        'inventory': panel.digest,
        'questions': pin('q.json', questions),
        'ids': [q['id'] for q in questions['questions']],
        'expected': {'first': {'original': True, 'diagnostics': []}},
        'baseline': pin('controls.json', trial),
    }
    pin('campaign.json', study)
    work = tmp_path / 'results'
    work.mkdir()
    args = ['--workspace', str(work), '--evidence', str(tmp_path)]
    main([*args, 'inventory'])
    main([*args, 'calibrate', '--baseline'])
    main([*args, 'inventory'])
    assert json.loads((work / 'inventory.json').read_bytes())['certified'] == 2
    assert json.loads((work / 'calibration.json').read_bytes())['detected'] == ['first']
    from tools.whole_card_grading import verify_replays

    for key in ('broadened', 'narrowed', 'equivalent', 'restored', 'original'):
        bad_replays = {
            **trial['replays'],
            key: normal if key in ('broadened', 'narrowed') else trial['replays']['narrowed'],
        }
        with pytest.raises(ValueError):
            verify_replays(study['probes'], bad_replays)
    reports = {k: json.loads((work / f'{k}.json').read_bytes()) for k in ('semantic', 'operational', 'continuity')}
    for label, report in reports.items():
        assert report['version'] == label + '-v1'
        assert report['purpose'] == 'calibration'
    assert reports['semantic']['replays']['broadened']['false_positives'] == ['decoy']
    assert reports['operational']['controls']['first']['diagnostics'] == []
    assert reports['continuity']['restored'] == ['first']
    assert 'precision' not in reports['continuity']
    assert 'diagnostics' not in reports['semantic']
    with pytest.raises(SystemExit):
        main([*args, 'inventory', '--live'])
    trial['controls'][0]['detected'] = False
    bad = pin('controls.json', trial)
    with pytest.raises(ValueError, match='digest'):
        main([*args, 'calibrate', '--baseline'])
    pin('campaign.json', {**study, 'baseline': bad})
    with pytest.raises(ValueError, match='changed'):
        main([*args, 'inventory'])
    alternate = tmp_path / 'other'
    alternate.mkdir()
    with pytest.raises(ValueError, match='calibration'):
        main(['--workspace', str(alternate), *args[2:], 'calibrate', '--baseline'])
    assert not (alternate / 'calibration.json').exists()


def test_calibration_exercises_actual_grader(monkeypatch):
    from tools import whole_card_grading as grading

    def accept_everything(*args):
        return {'passed': ['a'], 'missed': [], 'complete': ['s']}

    monkeypatch.setattr(grading, 'grade', accept_everything)
    with pytest.raises(ValueError):
        grading.calibrate(
            {'a': {'original': True, 'diagnostics': []}},
            [{'id': 'a', 'original': True, 'diagnostics': [], 'detected': True, 'restored': True, 'reason': 'missing'}],
        )
