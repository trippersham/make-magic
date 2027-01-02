"""Synthetic flat sources keep the reviewed face labels separate from the author input."""

import json
import os
from copy import deepcopy

import pytest

from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.card_extraction import card_input, fingerprint
from pipeline.transforms.strategy.graph_observation import inspect_card
from pipeline.transforms.strategy.tests.test_ability_author import REPLY, SPELL
from pipeline.transforms.strategy.tests.test_direct_graph import disable_reader
from pipeline.transforms.strategy.tests.test_wc_behavior import study
from pipeline.transforms.strategy.tests.test_wc_current import setup_study, store
from pipeline.transforms.strategy.tests.test_wc_references import digest
from tools import whole_card_faces
from tools.whole_card import main
from tools.whole_card_behavior import replay
from tools.whole_card_observation import Ref, operation

FLAT = {
    'oracle_id': 'pair',
    'name': 'East',
    'type_line': 'Sorcery // Sorcery',
    'oracle_text': 'Draw two cards.\n//\nDraw two cards.',
    'otags': ['draw'],
    'mana_cost': '{1}',
}
BOTH = dict(REPLY, abilities=[SPELL, dict(SPELL, line=3, effects=[dict(SPELL['effects'][0], line=3)])], ignored=[2])


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    disable_reader(monkeypatch)


def review(root, panel, catalog):
    subjects, citations, questions = {}, {}, []
    for key, source in panel.inputs.items():
        status = 'certified' if key in panel.certified else 'held'
        refs = []
        for i, quote in enumerate(source['lines'], 1):
            ref = f'{key}.{i}'
            refs.append(ref)
            owner = ['East', None, 'West'][i - 1] if key == 'a' else source['name']
            citations[ref] = {'oracle_id': source['oracle_id'], 'line': i, 'face': owner, 'quote': quote}
        subjects[key] = {
            'oracle_id': source['oracle_id'],
            'name': source['name'],
            'fingerprint': fingerprint(source),
            'lines': refs,
            'status': status,
        }
        questions.append(
            {
                'key': key,
                'id': f'fact-{key}',
                'citations': refs,
                'evidence': 'review',
                'review': 'reviewed' if status == 'certified' else 'pending',
            }
        )
    meta = {
        'oracle_id': 'pair',
        'name': 'East // West',
        'layout': 'transform',
        'faces': [{'name': name, 'type_line': 'Sorcery', 'mana_cost': '{1}'} for name in ('East', 'West')],
    }
    subjects['a'].update(faces=['East', 'West'], characteristics=meta, layout_evidence='Reviewed sides')
    document = {
        'format': 'whole-card-questions-v2',
        'subjects': subjects,
        'citations': citations,
        'questions': questions,
    }
    campaign = {
        'version': 'campaign-v1',
        'inventory': panel.digest,
        'questions': store(root, 'q.json', document),
        'ids': ['fact-a', 'fact-b', 'fact-c'],
    }
    return {
        'campaign': store(root, 'campaign.json', campaign),
        'catalog': catalog,
        'supplement': store(root, 'face.json', {'name': 'East // West'}),
        'characteristics': store(root, 'meta.json', {'a': meta}),
        'layouts': store(root, 'layouts.json', {'a': 'Reviewed sides'}),
    }


def test_review_selects_both_faces_without_rebinding_the_record(tmp_path):
    panel, pins = study(tmp_path, first=BOTH, pair=FLAT)
    original = replay(tmp_path, panel, **pins).certified['a']
    assert original.record and original.faces[0].failure == {'stage': 'face', 'error': 'unresolved'}
    inputs = review(tmp_path, panel, pins['catalogs'][0])
    result = whole_card_faces.reviewed_faces(tmp_path, 'a', **inputs)
    assert [face.name for face in result.faces] == ['East', 'West']
    assert result.card == FLAT and result.record == original.record
    assert result.record and result.record.source_name == 'East'
    for face, line, other in zip(result.faces, (1, 3), (3, 1), strict=True):
        assert face.graph and not face.graph.gaps and face.traversal is not None
        source = face.graph.sources[0]
        assert (source.oracle_id, source.face, source.lines) == ('pair', face.name, (line,))
        assert source.fingerprint == fingerprint(card_input(FLAT))
        assert operation(face.graph, Ref('pair', face.name, line, 'draw-a-card')).status == 'compatible'
        assert operation(face.graph, Ref('pair', face.name, other, 'draw-a-card')).status == 'missing'
    events = set(load_assets().events)
    for name, reason in [('East', 'face'), ('East // West', 'stale')]:
        graph = inspect_card(dict(FLAT, selected_face='West', name=name), result.record, events)
        assert [g.reason for g in graph.gaps] == [reason]
        assert graph.sources[0].fingerprint is None
    forged = dict(FLAT, selected_face='West', _reviewed_back={'name': 'West', 'fingerprint': result.record.fingerprint})
    assert [g.reason for g in inspect_card(forged, result.record, events).gaps] == ['face']
    assert replay(tmp_path, panel, **pins).certified['a'].report() == original.report()


def test_even_repinned_sources_must_agree_with_the_review(tmp_path):
    panel, pins = study(tmp_path, first=BOTH, pair=FLAT)
    inputs = review(tmp_path, panel, pins['catalogs'][0])
    catalog = json.loads((tmp_path / 'cards.json').read_bytes())
    original = json.loads((tmp_path / 'q.json').read_bytes())
    campaign = json.loads((tmp_path / 'campaign.json').read_bytes())
    for changes in (
        {'oracle_id': 'other'},
        {'otags': []},
        {'keywords': ['Trample']},
        {'type_line': 'Land // Sorcery'},
        {'name': 'East // West'},
        {'layout': 'split'},
        {'mana_cost': '{5}'},
        {'_reviewed_back': 'West'},
        {'oracle_text': 'Draw two cards.\nDraw two cards.\n//'},
    ):
        altered = store(tmp_path, 'changed.json', dict(catalog, a=FLAT | changes))
        with pytest.raises(ValueError):
            whole_card_faces.reviewed_faces(tmp_path, 'a', **(inputs | {'catalog': altered}))
    for changes in (
        {'name': 'West // East'},
        {'name': 'East // North'},
        {'name': 'East // West', 'oracle_id': 'pair'},
    ):
        altered = store(tmp_path, 'changed.json', changes)
        with pytest.raises(ValueError):
            whole_card_faces.reviewed_faces(tmp_path, 'a', **(inputs | {'supplement': altered}))
    for row, field, value in (
        ('a.1', 'oracle_id', 'other'),
        ('a.1', 'line', True),
        ('a.3', 'quote', 'Other'),
        ('a.2', 'face', 'East'),
        ('a.1', 'face', 'West'),
        ('a.3', 'face', None),
        ('a', 'faces', ['West', 'East']),
        ('a', 'layout_evidence', 'other'),
        ('a', 'lines', ['a.3', 'a.2', 'a.1']),
        ('a', 'name', 'West'),
    ):
        doc = deepcopy(original)
        doc['subjects' if row == 'a' else 'citations'][row][field] = value
        changed = dict(campaign, questions=store(tmp_path, 'changed.json', doc))
        altered = store(tmp_path, 'altered.json', changed)
        with pytest.raises(ValueError):
            whole_card_faces.reviewed_faces(tmp_path, 'a', **(inputs | {'campaign': altered}))
    with pytest.raises(ValueError):
        whole_card_faces.reviewed_faces(tmp_path, 'c', **inputs)
    with pytest.raises(ValueError, match='digest'):
        whole_card_faces.reviewed_faces(
            tmp_path, 'a', **(inputs | {'supplement': dict(inputs['supplement'], sha256='0' * 64)})
        )
    assert all(f.traversal for f in whole_card_faces.reviewed_faces(tmp_path, 'a', **inputs).faces)


def test_fresh_inventory_and_review_cannot_assign_a_missing_divider(tmp_path):
    card = dict(FLAT, oracle_text='Draw two cards.\nOther.\nDraw two cards.')
    panel, pins = study(tmp_path, first=BOTH, pair=card)
    with pytest.raises(ValueError):
        whole_card_faces.reviewed_faces(tmp_path, 'a', **review(tmp_path, panel, pins['catalogs'][0]))


def reviewed_study(root):
    panel, pins = study(root, first=BOTH, pair=FLAT)
    evidence = review(root, panel, pins['catalogs'][0])
    campaign = json.loads((root / 'campaign.json').read_bytes())
    decision = {'disposition': 'supported', 'paths': [['abilities', 0]], 'proof': 'Synthetic draw'}
    ledger = {
        'format': 'reviewed-references-v1',
        'inventory': panel.digest,
        'questions': campaign['questions']['sha256'],
        'documents': {'c': REPLY},
        'reviews': {'c': {'reviewer': 'Reader', 'sha256': digest(REPLY), 'decisions': {'fact-c': decision}}},
    }
    pins['review'] = store(root, 'references.json', ledger)
    return panel, pins, {key: evidence[key] for key in ('supplement', 'characteristics', 'layouts')}


@pytest.mark.parametrize('fault', [None, 'stale', 'crossed', 'missing', 'unreviewed'])
def test_behavior_command_authenticates_faces_in_the_reviewed_population(tmp_path, monkeypatch, fault):
    def adjust_control(_, item):
        item['source'] = 'pair'
        for key in ('original', 'restored'):
            item[key]['document'] = digest(BOTH)

    *options, _ = setup_study(tmp_path, monkeypatch, adjust_control)
    controls = tmp_path / 'controls'
    control = json.loads((controls / (os.environ['MAKE_MAGIC_CONTROLS_SHA256'] + '.json')).read_bytes())
    expected = json.loads((tmp_path / 'campaign.json').read_bytes())['expected']
    _, pins, seals = reviewed_study(tmp_path)
    campaign = json.loads((tmp_path / 'campaign.json').read_bytes())
    control['study'] = store(tmp_path, 'campaign.json', dict(campaign, expected=expected))
    updated = store(controls, 'updated.json', control)
    (controls / 'updated.json').rename(controls / (updated['sha256'] + '.json'))
    monkeypatch.setenv('MAKE_MAGIC_CONTROLS_SHA256', updated['sha256'])
    monkeypatch.setenv('MAKE_MAGIC_REFERENCES_SHA256', pins.pop('review')['sha256'])
    if fault == 'stale':
        seals['layouts']['sha256'] = '0' * 64
    elif fault == 'crossed':
        seals['supplement'] = store(tmp_path, 'wrong.json', {'name': 'West // East'})
    elif fault == 'missing':
        del seals['characteristics']
    elif fault == 'unreviewed':
        monkeypatch.delenv('MAKE_MAGIC_REFERENCES_SHA256')
        (tmp_path / 'references.json').unlink()
    manifest = dict(pins, study=control['study'], face_supplements={'a': seals})
    monkeypatch.setenv('MAKE_MAGIC_BEHAVIOR_SHA256', store(tmp_path, 'behavior.json', manifest)['sha256'])
    if fault:
        with pytest.raises(ValueError):
            main([*options, 'behavior', '--all'])
        assert not (tmp_path / 'work/behavior-operational.json').exists()
        return
    main([*options, 'behavior', '--all'])
    report = json.loads((tmp_path / 'work/behavior-operational.json').read_bytes())
    assert set(report['certified']) == {'a', 'b', 'c'} and not report['held']
    faces = report['certified']['a']['faces']
    assert [face['face'] for face in faces] == ['East', 'West']
    assert [face['source']['lines'] for face in faces] == [[1], [3]]
    assert all(face['traversed'] and not face['failure'] for face in faces)
    assert report.get('face_supplements') == {'a': {role: pin['sha256'] for role, pin in seals.items()}}


def test_supplement_requires_review_and_all_seals_and_preserves_the_unsupplemented_gap(tmp_path):
    panel, pins, seals = reviewed_study(tmp_path)
    original = replay(tmp_path, panel, **pins).certified['a']
    assert original.faces[0].failure == {'stage': 'face', 'error': 'unresolved'}
    approved = {'a': seals}
    with pytest.raises(ValueError, match='review'):
        replay(
            tmp_path,
            panel,
            catalogs=pins['catalogs'],
            linked_document=pins['linked_document'],
            face_supplements=approved,
        )
    for key in ('linked', 'unknown'):
        with pytest.raises(ValueError):
            replay(tmp_path, panel, **pins, face_supplements={key: seals})
    for role, pin in seals.items():
        stale = seals | {role: dict(pin, sha256='0' * 64)}
        with pytest.raises(ValueError, match='digest'):
            replay(tmp_path, panel, **pins, face_supplements={'a': stale})
    crossed = dict(seals, supplement=store(tmp_path, 'other.json', {'name': 'East // North'}))
    with pytest.raises(ValueError, match='face'):
        replay(tmp_path, panel, **pins, face_supplements={'a': crossed})
    restored = replay(tmp_path, panel, **pins, face_supplements=approved).certified['a']
    assert restored.card == FLAT and restored.record == original.record and restored.admission == original.admission
    assert [face.name for face in restored.faces] == ['East', 'West']
    assert all(face.traversal is not None for face in restored.faces)
    assert replay(tmp_path, panel, **pins).certified['a'].report() == original.report()
