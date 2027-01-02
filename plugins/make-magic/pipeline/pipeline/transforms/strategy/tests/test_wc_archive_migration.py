"""A detached historical answer is neither a live delivery nor an independent reference grade."""

import json
import os
import subprocess
import sys
from hashlib import sha256

import pytest

from pipeline.transforms.strategy.card_extraction import card_input, fingerprint
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.machine_vocab import author_contract
from pipeline.transforms.strategy.tests.test_ability_author import REPLY, SOURCE
from tools.whole_card import main

pytestmark = pytest.mark.skipif(CANONICAL, reason='Start with the original wire schema')


def archive():
    card = dict(SOURCE, name='Divination', oracle_id='divination')
    row = {
        'version': 34,
        'card': card,
        'source': fingerprint(card_input(card)),
        'raw_sha256': sha256(json.dumps(REPLY).encode()).hexdigest(),
        'document': REPLY,
        'prior': 'available',
    }
    return {'version': 'migration-v1', 'contract': author_contract(), 'rows': {'reviewed/draw': row}}


def install(root, data, monkeypatch):
    raw = json.dumps(data).encode()
    (root / 'migration.json').write_bytes(raw)
    monkeypatch.setenv('MAKE_MAGIC_MIGRATION_SHA256', sha256(raw).hexdigest())
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    work = root / 'work'
    work.mkdir(exist_ok=True)
    return ['--evidence', str(root), '--workspace', str(work), 'migration', '--all']


@pytest.mark.parametrize('price', [None, '{2}{U}'])
def test_replay_preserves_original_and_requires_the_checked_bridge(tmp_path, monkeypatch, price):
    data = archive()
    if price is not None:
        data['rows']['reviewed/draw']['card']['mana_cost'] = price
    args = install(tmp_path, data, monkeypatch)
    main(args)
    bridge = tmp_path / 'work' / 'migration-control.json'
    frozen = bridge.read_bytes()
    assert json.loads(frozen)['rows']['reviewed/draw']['document'] == REPLY
    main(args)
    assert frozen == bridge.read_bytes()
    env = dict(
        os.environ,
        MAKE_MAGIC_AUTHOR_CONTRACT='canonical',
        MAKE_MAGIC_MIGRATION_CONTROL_SHA256=sha256(frozen).hexdigest(),
    )
    cmd = [sys.executable, '-B', '-m', 'tools.whole_card', *args]
    out = tmp_path / 'work' / 'migration-candidate.json'
    subprocess.run(cmd, check=True, env=env)
    final = out.read_bytes()
    row = json.loads(final)['rows']['reviewed/draw']
    assert row['frame']['admission']['status'] == 'admitted'
    assert row['frame']['faces'][0]['traversed']
    assert row['movement'][0][0] == '/abilities/0/moves_library'
    assert 'moves_library' not in row['document']['abilities'][0]
    assert '/abilities/0/targets' in row['changed']
    assert json.loads((tmp_path / 'migration.json').read_bytes()) == data
    bridge.write_bytes(frozen + b' ')
    blocked = subprocess.run(cmd, capture_output=True, env=env)
    assert blocked.returncode and b'stale digest' in blocked.stderr
    bridge.write_bytes(frozen)
    subprocess.run(cmd, check=True, env=env)
    main(args)
    assert frozen == bridge.read_bytes() and final == out.read_bytes()


@pytest.mark.parametrize('bad', [{'version': 35}, {'source': 'f' * 64}, {'prior': 'native'}, {'document': None}])
def test_inconsistent_archive_is_not_a_delivery(tmp_path, monkeypatch, bad):
    data = archive()
    data['rows']['reviewed/draw'].update(bad)
    args = install(tmp_path, data, monkeypatch)
    with pytest.raises(ValueError):
        main(args)
    assert not list((tmp_path / 'work').iterdir())


def test_priced_reviewed_face_survives_only_on_the_sealed_archive(tmp_path, monkeypatch):
    from pipeline.transforms.strategy.tests.test_wc_behavior import study
    from pipeline.transforms.strategy.tests.test_wc_reviewed_faces import BOTH, FLAT, review

    panel, pins = study(tmp_path, first=BOTH, pair=FLAT)
    evidence = review(tmp_path, panel, pins['catalogs'][0])
    data = archive()
    row = data['rows'].pop('reviewed/draw')
    row.update(
        card=FLAT,
        source=fingerprint(card_input(FLAT)),
        document=BOTH,
        raw_sha256=sha256(json.dumps(BOTH).encode()).hexdigest(),
    )
    data['rows']['reviewed/a'] = row
    data['questions'] = json.loads((tmp_path / 'campaign.json').read_bytes())['questions']
    data['faces'] = {'reviewed/a': {key: evidence[key] for key in ('supplement', 'characteristics', 'layouts')}}
    args = install(tmp_path, data, monkeypatch)
    main(args)
    work = tmp_path / 'work'
    bridge = (work / 'migration-control.json').read_bytes()
    env = dict(
        os.environ,
        MAKE_MAGIC_AUTHOR_CONTRACT='canonical',
        MAKE_MAGIC_MIGRATION_CONTROL_SHA256=sha256(bridge).hexdigest(),
    )
    subprocess.run([sys.executable, '-B', '-m', 'tools.whole_card', *args], check=True, env=env)
    result = json.loads((work / 'migration-candidate.json').read_bytes())['rows']['reviewed/a']
    assert result['source'] == row['source']
    current = fingerprint(dict(card_input(FLAT), mana_cost=FLAT['mana_cost']))
    east, west = result['frame']['faces']
    assert [east['source']['lines'], west['source']['lines']] == [[1], [3]]
    assert all(face['traversed'] and face['source']['fingerprint'] == current for face in (east, west))

    row['card'] = dict(FLAT, mana_cost='{5}')
    with pytest.raises(ValueError, match='characteristics differ'):
        main(install(tmp_path, data, monkeypatch))
