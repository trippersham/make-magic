"""Check pins and heading extraction with a synthetic, independently numbered rules file."""

import hashlib
import json
import re
from pathlib import Path

import pytest

TOKENS = [f'111.10{suffix}' for suffix in 'abcdefghijkmnpqrstuvwx']
KEYWORDS = [f'701.{n}' for n in range(2, 73)] + [f'702.{n}' for n in range(2, 197)]
RULES = [
    '106.12',
    '106.12a',
    '107.18',
    '111.3',
    '111.6',
    '111.10',
    *TOKENS,
    '115.6',
    '118.8',
    '118.8a',
    '118.8b',
    '118.8d',
    '118.12',
    '118.12a',
    '201.5',
    '205.3g',
    '205.3h',
    '205.3i',
    '601.2b',
    '601.2f',
    '601.2h',
    '603.6a',
    '603.7',
    '605.1a',
    '605.1b',
    '605.5b',
    '700.2',
    '700.2d',
    '700.2g',
    '700.2h',
    '700.2i',
    *[f'701.{n}a' for n in (2, 5, 7, 8, 9, 13, 16, 18, 21, 22, 23, 26, 34)],
    '701.26b',
    '701.36a',
    '701.36b',
    *[f'702.{n}a' for n in (2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 15, 17, 19, 20, 24, 111)],
    *[f'702.47{suffix}' for suffix in 'abcde'],
    *[f'702.49{suffix}' for suffix in 'abcd'],
    *[f'702.102{suffix}' for suffix in 'abcd'],
    '702.132a',
    *[f'702.139{suffix}' for suffix in 'abcd'],
    '702.148a',
    '702.148b',
    *[f'702.166{suffix}' for suffix in 'abcd'],
    '702.11b',
    '702.11c',
    '702.11d',
    '702.29a',
    '702.29e',
    '702.29f',
    '702.122a',
    '702.123a',
    '702.172a',
    '702.189a',
    '707.2',
    '707.9a',
    '707.9b',
    '707.10',
    *[
        '301.5a',
        '301.5d',
        '303.4b',
        '303.4e',
        '603.4',
        '614.1a',
        '701.10a',
        '701.10b',
        '701.10d',
        '701.10e',
        '701.10f',
        '701.10g',
        '701.11a',
        '701.11b',
        '701.12a',
        '701.12b',
        '701.14a',
        '701.14b',
        '701.14c',
        '701.14d',
        '701.15a',
        '701.15b',
        '701.17a',
        '701.17b',
        '701.18b',
        '701.19a',
        '701.19b',
        '701.20a',
        '701.20b',
        '701.23b',
        '701.24a',
        '701.25a',
        '701.27a',
        '701.27c',
        '701.27e',
        '701.27h',
        '701.37a',
        '701.37b',
        '701.38a',
        '701.38c',
        '701.3a',
        '701.3b',
        '701.3d',
        '701.40a',
        '701.40b',
        '701.42a',
        '701.42b',
        '701.42c',
        '701.43a',
        '701.43b',
        '701.44a',
        '701.44b',
        '701.46a',
        '701.47a',
        '701.50a',
        '701.50d',
        '701.50e',
        '701.54a',
        '701.54c',
        '701.54d',
        '701.57a',
        '701.58a',
        '701.58b',
        '701.60a',
        '701.60c',
        '701.60d',
        '701.66a',
        '701.6a',
        '701.6b',
        '701.8b',
        '702.100a',
        '702.101a',
        '702.103a',
        '702.103b',
        '702.103e',
        '702.103f',
        '702.108a',
        '702.109a',
        '702.110a',
        '702.110b',
        '702.114a',
        '702.116a',
        '702.118a',
        '702.118b',
        '702.121a',
        '702.124a',
        '702.124h',
        '702.124j',
        '702.124k',
        '702.125a',
        '702.126a',
        '702.127a',
        '702.129a',
        '702.130a',
        '702.131a',
        '702.131b',
        '702.133a',
        '702.134a',
        '702.137a',
        '702.138a',
        '702.138b',
        '702.13a',
        '702.13b',
        '702.143a',
        '702.145a',
        '702.145b',
        '702.145c',
        '702.145d',
        '702.145e',
        '702.145f',
        '702.145g',
        '702.146a',
        '702.146b',
        '702.14a',
        '702.14c',
        '702.150a',
        '702.152a',
        '702.160a',
        '702.164a',
        '702.164b',
        '702.164c',
        '702.165a',
        '702.169a',
        '702.169b',
        '702.169c',
        '702.169d',
        '702.16a',
        '702.16b',
        '702.16c',
        '702.16d',
        '702.16e',
        '702.16f',
        '702.170a',
        '702.170b',
        '702.170d',
        '702.174a',
        '702.174b',
        '702.174d',
        '702.174e',
        '702.174f',
        '702.174g',
        '702.174h',
        '702.174i',
        '702.174j',
        '702.175a',
        '702.177a',
        '702.181a',
        '702.184a',
        '702.185a',
        '702.185b',
        '702.188a',
        '702.18a',
        '702.21a',
        '702.22a',
        '702.22c',
        '702.22d',
        '702.22g',
        '702.22h',
        '702.22j',
        '702.22k',
        '702.28a',
        '702.28b',
        '702.29c',
        '702.29d',
        '702.33a',
        '702.33c',
        '702.33d',
        '702.33e',
        '702.33f',
        '702.34a',
        '702.36a',
        '702.36b',
        '702.37a',
        '702.37e',
        '702.40a',
        '702.41a',
        '702.44a',
        '702.51a',
        '702.52a',
        '702.52b',
        '702.56a',
        '702.5a',
        '702.61a',
        '702.62a',
        '702.62b',
        '702.66a',
        '702.69a',
        '702.6c',
        '702.73a',
        '702.74a',
        '702.75a',
        '702.79a',
        '702.83a',
        '702.84a',
        '702.85a',
        '702.88a',
        '702.89a',
        '702.90a',
        '702.90b',
        '702.90c',
        '702.91a',
        '702.92a',
        '702.93a',
        '702.94a',
        '702.96a',
        '702.97a',
        '713.1a',
        '713.1b',
        '720.3a',
    ],
]
HEADER = 'Magic: The Gathering Comprehensive Rules\n\nThese rules are effective as of November 6, 2026.\n'
BODIES = {rule: f'Body {rule}' for rule in RULES}
BODIES.update({rule: f'A Test {rule[-1]} token is an example.' for rule in TOKENS})
BODIES['111.10i'] = 'An Example token is a test.'
SAMPLE = HEADER + ''.join(
    f'{rule}{"" if rule[-1].isalpha() else "."} {body.replace(" ", "   ")}\n' for rule, body in BODIES.items()
)
SAMPLE += '701.1. Introduction\n702.1. Introduction\n702.1a Nonheading\n'
SAMPLE += ''.join(f'{rule}. Test {rule}\n' for rule in KEYWORDS)

SAMPLE = SAMPLE.replace('Body   205.3h', 'The enchantment types are First, and Second.')
SAMPLE = SAMPLE.replace('Body   205.3g', 'The artifact types are First (see rule 100), and Second.')


def test_pinned_edition() -> None:
    path = Path(__file__).resolve().parents[1] / 'data' / 'rule_sources.json'
    assert path.is_file()
    data = json.loads(path.read_text(encoding='utf-8'))
    assert set(data) == {'url', 'edition', 'clauses', 'artifact_types', 'enchantment_types', 'headings'}
    assert {'Aura', 'Role', 'Shard'} <= set(data['enchantment_types'])
    assert {'Vibranium', 'Blood', 'Food'} <= set(data['artifact_types'])
    assert data['url'] == 'https://media.wizards.com/2026/downloads/MagicCompRules%2020261106.txt'
    assert data['edition'] == '2026-11-06'
    assert set(data['clauses']) == set(RULES)
    assert set(data['headings']) == {*TOKENS, *KEYWORDS}
    assert data['headings']['111.10i'] == 'Incubator'
    assert data['headings']['111.10r'] == 'Young Hero Role'
    assert data['headings']['701.16'] == 'Investigate'
    assert data['headings']['702.186'] == '∞ (Infinity)'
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
    headings = json.loads(original)['headings']
    assert headings == {
        **{rule: f'Test {rule[-1]}' for rule in TOKENS},
        '111.10i': 'Example',
        **{rule: f'Test {rule}' for rule in KEYWORDS},
    }
    assert {k: v for k, v in json.loads(original)['clauses'].items() if k not in ('205.3g', '205.3h')} == {
        rule: hashlib.sha256(BODIES[rule].encode()).hexdigest() for rule in RULES if rule not in ('205.3g', '205.3h')
    }
    source.write_text(SAMPLE.replace('   ', '\t'), encoding='utf-8')
    sync.main([str(source), '--check'])
    sync.main([str(source)])
    assert target.read_bytes() == original

    source.write_text(SAMPLE.replace('Test 702.196', 'Renamed'), encoding='utf-8')
    with pytest.raises(SystemExit):
        sync.main([str(source), '--check'])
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
        SAMPLE.replace('An   Example   token', 'Unexpected'),
        SAMPLE + '111.10y A Bonus token is an example.\n',
        SAMPLE.replace('701.16. ', '701.16a '),
        SAMPLE + '702.196. Duplicate\n',
        SAMPLE + '702.197. New heading\n',
        SAMPLE.replace('702.40. ', '702.198. '),
    ],
    ids=[
        'edition',
        'missing',
        'subrule',
        'duplicate',
        'empty',
        'token',
        'added-token',
        'lost',
        'twice',
        'added',
        'swapped',
    ],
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
