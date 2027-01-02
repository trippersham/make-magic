"""The overlap is intentional. Held declarations and linked faces are never answers."""

import json
from hashlib import sha256
from pathlib import Path

import pytest

from tools.whole_card_inventory import RESERVE, inventory, require_storage


def card(identity):
    return {
        'oracle_id': identity,
        'name': 'Example',
        'type_line': 'Artifact',
        'lines': ['Front | Tap.', 'Back | Untap.'],
        'keywords': [],
        'otags': [],
    }


def evidence(root, **changes):
    files = {
        'certified': {'a': card('A'), 'b': card('B')},
        'documents': {'a': {}, 'b': {}},
        'supplement': {'b': card('B'), 'c': card('C')},
        'decisions': {'b': {'status': 'Gold reference'}, 'c': {'status': 'Hold'}},
        'drafts': {'c': {}},
        'linked': card('linked'),
    }
    files.update(changes)
    manifest = {}
    for role, content in files.items():
        path = root / (role + '.json')
        raw = json.dumps(content).encode()
        path.write_bytes(raw)
        manifest[role] = {'path': path.name, 'sha256': sha256(raw).hexdigest()}
    (root / 'inventory.json').write_text(json.dumps(manifest))
    return root


def test_inventory(tmp_path):
    panel = inventory(evidence(tmp_path))
    assert panel.certified == ('a', 'b')
    assert panel.held == ('c',)
    assert panel.overlap == ('b',)
    assert [src['oracle_id'] for src in panel.inputs.values()] == ['A', 'B', 'C']
    assert panel.linked == 'linked'


@pytest.mark.parametrize(
    ('change', 'reason'),
    [
        (
            {'supplement': {'b': {**card('B'), 'lines': ['Back | Untap.', 'Front | Tap.']}, 'c': card('C')}},
            'source changed',
        ),
        ({'supplement': {'b': card('B'), 'c': card('A')}}, 'duplicate'),
        ({'linked': card('C')}, 'linked'),
        ({'documents': {'a': {}, 'b': {}, 'c': {}}}, 'certified'),
        ({'decisions': {'b': {'status': 'Gold reference'}, 'c': {'status': 'Gold reference'}}}, 'disposition'),
        ({'decisions': {'b': {'status': 'Gold reference'}}}, 'disposition'),
        ({'drafts': {}}, 'draft'),
        ({'certified': {'a': dict(card('A'), answer='leaked'), 'b': card('B')}}, 'intrinsic'),
    ],
)
def test_bad_campaign_fails_even_with_consistent_file_hashes(tmp_path, change, reason):
    with pytest.raises(ValueError, match=reason):
        inventory(evidence(tmp_path, **change))


def test_one_stale_byte_invalidates_even_if_same_data(tmp_path):
    root = evidence(tmp_path)
    with (root / 'certified.json').open('ab') as stream:
        stream.write(b' ')
    with pytest.raises(ValueError, match='digest'):
        inventory(root)


def test_reserve_is_after_outstanding_writes(tmp_path: Path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr('shutil.disk_usage', lambda _: SimpleNamespace(free=RESERVE + 4096))
    require_storage(tmp_path, 4096)
    with pytest.raises(ValueError, match='space'):
        require_storage(tmp_path, 4097)
    with pytest.raises(ValueError):
        require_storage(tmp_path, -1)
