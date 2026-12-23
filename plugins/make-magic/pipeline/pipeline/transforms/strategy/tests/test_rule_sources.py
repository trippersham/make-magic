"""Offline checks for the rules snapshot. Only the digests come from the real edition."""

import hashlib
import json
import re
from pathlib import Path

import pytest

RULES = [
    '106.12',
    '106.12a',
    '111.3',
    '111.10a',
    '111.10b',
    '111.10c',
    '111.10f',
    '111.10g',
    '111.10h',
    '111.10w',
    '111.10x',
    '115.6',
    '118.12',
    '118.12a',
    '201.5',
    '205.3g',
    '603.6a',
    '603.7',
    '605.1a',
    '605.1b',
    '605.5b',
    '701.36a',
    '701.36b',
    '702.24a',
    '702.122a',
    '702.123a',
    '702.189a',
    '707.2',
    '707.9a',
    '707.9b',
]
HEADER = 'Magic: The Gathering Comprehensive Rules\n\nThese rules are effective as of November 6, 2026.\n'
SAMPLE = HEADER + ''.join(f'{rule}{"" if rule[-1].isalpha() else "."} Body   {rule}\n' for rule in RULES)


SAMPLE = SAMPLE.replace('Body   205.3g', 'The artifact types are First (see rule 100), and Second.')


def test_pinned_edition() -> None:
    path = Path(__file__).resolve().parents[1] / 'data' / 'rule_sources.json'
    assert path.is_file()
    data = json.loads(path.read_text(encoding='utf-8'))
    assert set(data) == {'url', 'edition', 'clauses', 'artifact_types'}
    assert {'Vibranium', 'Blood', 'Food'} <= set(data['artifact_types'])
    assert data['url'] == 'https://media.wizards.com/2026/downloads/MagicCompRules%2020261106.txt'
    assert data['edition'] == '2026-11-06'
    assert set(data['clauses']) == set(RULES)
    assert all(re.fullmatch('[0-9a-f]{64}', digest) for digest in data['clauses'].values())
    # Independent digest of the Vibranium clause in the November 6 edition.
    assert data['clauses']['111.10w'] == 'ffa49c4882b999434e0edcb5b0199a1791382815cc2d68c4c385be22229b6ae4'


def test_refresh_and_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from pipeline.transforms.strategy import sync_rule_sources as sync

    source, target = tmp_path / 'CR.txt', tmp_path / 'rule_sources.json'
    monkeypatch.setattr(sync, 'TARGET', target)
    source.write_text(SAMPLE + 'Example: ignored\n707.2a Other\n', encoding='utf-8-sig', newline='\r\n')
    sync.main([str(source)])
    original = target.read_bytes()
    assert json.loads(original)['artifact_types'] == ['First', 'Second']
    assert {k: v for k, v in json.loads(original)['clauses'].items() if k != '205.3g'} == {
        rule: hashlib.sha256(f'Body {rule}'.encode()).hexdigest() for rule in RULES if rule != '205.3g'
    }
    source.write_text(SAMPLE.replace('   ', '\t'), encoding='utf-8')
    sync.main([str(source), '--check'])
    sync.main([str(source)])
    assert target.read_bytes() == original

    source.write_text(SAMPLE.replace('Body   707.2', 'Changed'), encoding='utf-8')
    with pytest.raises(SystemExit) as exc:
        sync.main([str(source), '--check'])
    assert exc.value.code != 0
    assert target.read_bytes() == original
    sync.main([str(source)])
    assert target.read_bytes() != original
    sync.main([str(source), '--check'])


@pytest.mark.parametrize(
    'invalid',
    [
        SAMPLE.replace('November 6', 'November 7'),
        SAMPLE.replace('111.10w ', '111.10wa '),
        SAMPLE.replace('707.2. ', '707.2a '),
        SAMPLE + '111.3. Duplicate\n',
        SAMPLE.replace('Body   603.6a', '   '),
    ],
    ids=['edition', 'missing', 'subrule', 'duplicate', 'empty'],
)
def test_invalid_source_preserves_pins(invalid: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from pipeline.transforms.strategy import sync_rule_sources as sync

    source, target = tmp_path / 'CR.txt', tmp_path / 'rule_sources.json'
    monkeypatch.setattr(sync, 'TARGET', target)
    target.write_bytes(b'prior snapshot')
    source.write_text(invalid, encoding='utf-8')
    with pytest.raises(SystemExit) as exc:
        sync.main([str(source)])
    assert exc.value.code != 0
    assert target.read_bytes() == b'prior snapshot'
