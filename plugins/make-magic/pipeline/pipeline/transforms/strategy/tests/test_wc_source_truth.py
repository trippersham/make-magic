"""A graph replay must use the reviewed bytes and retain the original hold history."""

import json

import pytest

from pipeline.transforms.strategy.tests.test_ability_author import REPLY, SOURCE
from pipeline.transforms.strategy.tests.test_direct_graph import disable_reader
from pipeline.transforms.strategy.tests.test_wc_behavior_command import command
from pipeline.transforms.strategy.tests.test_wc_current import store
from pipeline.transforms.strategy.tests.test_wc_references import digest, study
from tools.whole_card import main
from tools.whole_card_behavior import replay
from tools.whole_card_inventory import inventory
from tools.whole_card_observation import Ref, operation


def reviewed(root, monkeypatch):
    args = command(root, monkeypatch)
    manifest = json.loads((root / 'behavior.json').read_bytes())
    catalog = json.loads((root / 'catalog.json').read_bytes())
    catalog['c'] = dict(catalog['a'], oracle_id='C')
    manifest['catalogs'] = [store(root, 'catalog.json', catalog)]
    pin = store(root, 'behavior.json', manifest)
    monkeypatch.setenv('MAKE_MAGIC_BEHAVIOR_SHA256', pin['sha256'])
    ledger = {
        'format': 'reviewed-references-v1',
        'inventory': inventory(root).digest,
        'questions': json.loads((root / 'campaign.json').read_bytes())['questions']['sha256'],
        'documents': {'c': REPLY},
        'reviews': {
            'c': {
                'reviewer': 'Independent reader',
                'sha256': digest(REPLY),
                'decisions': {
                    f'fact-c.{line}': {
                        'disposition': 'supported',
                        'paths': [['abilities', 0]],
                        'proof': 'Synthetic approval to test a compiler failure in a reviewed packet.',
                    }
                    for line in (1, 2)
                },
            }
        },
    }
    review = store(root, 'references.json', ledger)
    monkeypatch.setenv('MAKE_MAGIC_REFERENCES_SHA256', review['sha256'])
    return args, review


def test_cli_counts_failed_promotions_without_counting_the_linked_face(tmp_path, monkeypatch, capsys):
    args, review = reviewed(tmp_path, monkeypatch)
    main(args)
    result = json.loads(capsys.readouterr().out)
    assert result['certified'] == 3 and result['held'] == 0
    report = json.loads((tmp_path / 'work/behavior-operational.json').read_text())
    assert report['review'] == review['sha256']
    assert set(report['certified']) == {'a', 'b', 'c'}
    assert report['linked']['oracle_id'] == 'linked'
    assert report['certified']['c']['failure'] or report['certified']['c']['admission']['status'] != 'admitted'
    assert inventory(tmp_path).held == ('c',)


def test_review_cannot_be_silently_dropped_or_changed(tmp_path, monkeypatch):
    args, review = reviewed(tmp_path, monkeypatch)
    monkeypatch.delenv('MAKE_MAGIC_REFERENCES_SHA256')
    with pytest.raises(ValueError, match='reference'):
        main(args)
    monkeypatch.setenv('MAKE_MAGIC_REFERENCES_SHA256', review['sha256'])
    (tmp_path / 'references.json').write_bytes(b'{}')
    with pytest.raises(ValueError, match='digest'):
        main(args)
    assert not (tmp_path / 'work/behavior-operational.json').exists()


def test_only_supported_promotions_supply_graph_operations(tmp_path, monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    disable_reader(monkeypatch)
    panel, _, ledger = study(tmp_path)
    ledger['reviews']['c']['decisions']['c-counterexample']['disposition'] = 'disputed'
    cards: dict[str, dict] = {key: dict(SOURCE, oracle_id=key.upper()) for key in ('b', 'd')}
    cards['linked'] = {
        'oracle_id': 'linked',
        'name': 'Example',
        'type_line': 'Artifact',
        'card_faces': [{'name': 'Front', 'oracle_text': 'Tap.'}, {'name': 'Back', 'oracle_text': 'Untap.'}],
    }
    pins = {
        'review': store(tmp_path, 'references.json', ledger),
        'catalogs': [store(tmp_path, 'catalog.json', cards)],
        'linked_document': store(tmp_path, 'support.json', {}),
    }
    frames = replay(tmp_path, panel, **pins)
    assert frames.held == {'c': 'C'}
    graph = frames.certified['d'].faces[0].graph
    assert graph is not None
    assert operation(graph, Ref('D', 'Study', 1, 'draw-a-card')).status == 'compatible'
    del cards['d']
    pins['catalogs'] = [store(tmp_path, 'catalog.json', cards)]
    with pytest.raises(ValueError, match='characteristics'):
        replay(tmp_path, panel, **pins)
