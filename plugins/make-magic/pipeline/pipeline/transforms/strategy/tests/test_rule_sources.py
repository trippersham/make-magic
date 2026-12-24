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
    *[f'701.{n}a' for n in (2, 5, 7, 8, 9, 13, 16, 18, 21, 22, 23, 26, 34)],
    '701.26b',
    '701.36a',
    '701.36b',
    *[f'702.{n}a' for n in (2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 15, 17, 19, 20, 24, 111)],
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
