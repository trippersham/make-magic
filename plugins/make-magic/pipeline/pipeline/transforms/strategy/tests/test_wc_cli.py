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
    reports = {k: json.loads((work / f'{k}.json').read_bytes()) for k in ('probes', 'operational', 'continuity')}
    for label, report in reports.items():
        assert report['version'] == label + '-v1'
        assert report['purpose'] == 'calibration'
    assert reports['probes']['replays']['broadened']['false_positives'] == ['decoy']
    assert reports['operational']['controls']['first']['diagnostics'] == []
    assert reports['continuity']['restored'] == ['first']
    assert 'precision' not in reports['continuity']
    assert 'diagnostics' not in reports['probes']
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
        return {'passed': ['a'], 'missed': [], 'intact': ['s']}

    monkeypatch.setattr(grading, 'check_probes', accept_everything)
    with pytest.raises(ValueError):
        grading.calibrate(
            {'a': {'original': True, 'diagnostics': []}},
            [{'id': 'a', 'original': True, 'diagnostics': [], 'detected': True, 'restored': True, 'reason': 'missing'}],
        )


def study_args(root, monkeypatch, *, variant=None, probe=None):
    from pipeline.transforms.strategy.tests.test_wc_admission import DRAW
    from pipeline.transforms.strategy.tests.test_wc_requests import settings
    from tools.whole_card_requests import freeze, packed

    panel, questions = fixture(root)

    def pin(name, data):
        raw = data if isinstance(data, bytes) else json.dumps(data).encode()
        (root / name).write_bytes(raw)
        return {'path': name, 'sha256': sha256(raw).hexdigest()}

    campaign = pin(
        'campaign.json',
        {
            'version': 'campaign-v1',
            'inventory': panel.digest,
            'questions': pin('q.json', questions),
            'ids': [q['id'] for q in questions['questions']],
        },
    )
    base = freeze(panel.inputs)
    # Independent synthetic control author, with the same sources and a different valid prompt.
    if variant != 'candidate':
        base.extraction, base.derivation = 29, 46
    if variant not in ('candidate', 'relabeled'):
        prefix = 'PRIVATE REVIEW' if variant == 'private' else 'Original instructions.'
        for k, prompt in base.prompts.items():
            base.prompts[k] = prefix + '\n' + prompt
            base.hashes[k] = sha256(base.prompts[k].encode()).hexdigest()
        schema = json.loads(base.schema_text)
        schema['title'] = 'Original'
        base.schema_text = '{}' if variant == 'private' else json.dumps(schema, separators=(',', ':'))
        base.contract = sha256(base.schema_text.encode()).hexdigest()
    control = {
        'inventory': panel.digest,
        'author': base.contract,
        'extraction': base.extraction,
        'derivation': base.derivation,
        'requests': {
            k: {'input': sha256(json.dumps(v, separators=(',', ':')).encode()).hexdigest(), 'prompt': base.hashes[k]}
            for k, v in panel.inputs.items()
        },
    }
    delivery = {
        'protocol': {**settings().model_dump(), 'model': 'fixture'},
        'baseline': pin('control.json.gz', packed(base)),
        'probe': pin('probe.json', DRAW if probe is None else probe),
    }
    pair = pin(
        'paired.json',
        {'study': campaign, 'delivery': pin('delivery.json', delivery), 'control': pin('control.json', control)},
    )
    if variant != 'private':
        monkeypatch.setenv('MAKE_MAGIC_PAIRED_SHA256', pair['sha256'])
    work = root / 'w'
    work.mkdir()
    return work, panel.inputs, ['--workspace', str(work), '--evidence', str(root)]


@pytest.mark.parametrize('arm', ['baseline', 'candidate'])
@pytest.mark.parametrize('damage', ['campaign.json', 'paired.json', 'baseline', None])
def test_existing_control_and_study_are_required_before_reporting(tmp_path, monkeypatch, arm, damage):
    from pipeline.transforms.strategy.tests.test_wc_requests import settings
    from tools import whole_card_dispatch as dispatch
    from tools.whole_card_requests import freeze, prepare

    work, inputs, args = study_args(tmp_path, monkeypatch)
    main([*args, 'prepare', '--dry-run'])
    if damage == 'baseline':
        # Keep the approved study files, substitute a coherent but differently authored pair.
        (work / 'requests.json').unlink()
        prepare(work, inputs, freeze(inputs), settings())
    elif damage:
        (work / damage).unlink()
    seen = []
    monkeypatch.setattr(dispatch, 'report', lambda *a, **kw: seen.append(kw['arm']) or {})
    if damage:
        with pytest.raises(ValueError, match=r'[Mm]issing|[Cc]ontrol'):
            main([*args, 'admissions', '--arm', arm])
        assert not seen
        if damage != 'baseline':
            assert not (work / damage).exists()
    else:
        main([*args, 'admissions', '--arm', arm])
        assert seen == [arm]


def test_dry_run_completes_an_interrupted_bundle_write(tmp_path, monkeypatch):
    from tools import whole_card_requests

    work, _, args = study_args(tmp_path, monkeypatch)
    prepare = [*args, 'prepare', '--dry-run']
    with monkeypatch.context() as interrupted:

        def stop(*args):
            raise InterruptedError

        interrupted.setattr(whole_card_requests, 'store_bytes', stop)
        with pytest.raises(InterruptedError):
            main(prepare)
    manifest = (work / 'requests.json').read_bytes()
    assert not list(work.glob('*.json.gz'))
    main(prepare)
    assert (work / 'requests.json').read_bytes() == manifest
    for digest in json.loads(manifest)['bundles'].values():
        assert sha256((work / f'{digest}.json.gz').read_bytes()).hexdigest() == digest
    assert not (work / 'capture.db').exists()
    (work / 'started').touch()
    next(work.glob('*.json.gz')).unlink()
    with pytest.raises((FileNotFoundError, ValueError)):
        main(prepare)
