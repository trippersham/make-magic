"""Replay approved whole sources without turning a graph inventory into a grade."""

import json

import pytest

from pipeline.transforms.strategy.tests.test_wc_current import setup_study, store
from tools.whole_card import main


def command(root, monkeypatch):
    *options, _ = setup_study(root, monkeypatch)
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')

    def card(identity):
        return {
            'oracle_id': identity,
            'name': 'Example',
            'type_line': 'Artifact',
            'card_faces': [{'name': 'Front', 'oracle_text': 'Tap.'}, {'name': 'Back', 'oracle_text': 'Untap.'}],
        }

    cards = {key: card(value) for key, value in [('a', 'A'), ('b', 'B'), ('linked', 'linked')]}
    pins = store(
        root,
        'behavior.json',
        {
            'study': store(root, 'study.json', json.loads((root / 'campaign.json').read_bytes())),
            'catalogs': [store(root, 'catalog.json', cards)],
            'linked_document': store(root, 'support.json', {}),
        },
    )
    monkeypatch.setenv('MAKE_MAGIC_BEHAVIOR_SHA256', pins['sha256'])
    return [*options, 'behavior', '--all']


def test_report_never_hides_a_failed_card_or_promotes_a_hold(tmp_path, monkeypatch, capsys):
    args = command(tmp_path, monkeypatch)
    main(args)
    result = json.loads(capsys.readouterr().out)
    assert result['controls']['detected'] == ['a/test']
    assert 'precision' not in result
    operational = json.loads((tmp_path / 'work/behavior-operational.json').read_text())
    assert operational['held'] == {'c': 'C'}
    assert operational['linked']['oracle_id'] == 'linked'
    assert set(operational['certified']) == {'a', 'b'}
    assert all(frame['failure']['stage'] == 'migration' for frame in operational['certified'].values())
    main(args)
    assert json.loads(capsys.readouterr().out) == result


def test_behavior_rejects_changed_review_inputs(tmp_path, monkeypatch):
    args = command(tmp_path, monkeypatch)
    (tmp_path / 'catalog.json').write_text('{}')
    with pytest.raises(ValueError, match='stale digest'):
        main(args)
    monkeypatch.delenv('MAKE_MAGIC_BEHAVIOR_SHA256')
    with pytest.raises(ValueError, match='behavior pin'):
        main(args)
    assert not (tmp_path / 'work/behavior-operational.json').exists()
