"""Refresh the heading index and clause pins in data/rule_sources.json from a local Comprehensive Rules TXT file.

Run python -m pipeline.transforms.strategy.sync_rule_sources CR.txt --check
to verify the snapshot offline. Omit --check to regenerate it (ADR 0001).
"""

import argparse
import hashlib
import json
import re
from pathlib import Path

TARGET = Path(__file__).with_name('data') / 'rule_sources.json'
URL = 'https://media.wizards.com/2026/downloads/MagicCompRules%2020261106.txt'
EDITION = '2026-11-06'
# This edition skips l and o in 111.10. The first numbered rules of
# 701 and 702 introduce the sections and do not name mechanics.
TOKENS = {f'111.10{suffix}' for suffix in 'abcdefghijkmnpqrstuvwx'}
MECHANICS = TOKENS | {f'701.{n}' for n in range(2, 73)} | {f'702.{n}' for n in range(2, 197)}
# Wizards ends numeric labels with a period and lettered labels with the letter.
LABELS = {
    '106.12.',
    '106.12a',
    '111.3.',
    '111.6.',
    '111.10.',
    *TOKENS,
    '115.6.',
    '118.8.',
    '118.8a',
    '118.8b',
    '118.8d',
    '118.12.',
    '118.12a',
    '201.5.',
    '205.3g',
    '205.3h',
    '205.3i',
    '601.2b',
    '601.2f',
    '601.2h',
    '603.6a',
    '603.7.',
    '605.1a',
    '605.1b',
    '605.5b',
    '700.2.',
    '700.2d',
    '700.2g',
    '700.2h',
    # Pin the defining clauses for each claimed Event, partial form
    # and characteristic as well as those used by shared definitions.
    *(f'701.{n}a' for n in (2, 5, 7, 8, 9, 13, 16, 18, 21, 22, 23, 26, 34)),
    '701.26b',
    '701.36a',
    '701.36b',
    *(f'702.{n}a' for n in (2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 15, 17, 19, 20, 24, 111)),
    '702.29a',
    '702.29e',
    '702.29f',
    '702.122a',
    '702.123a',
    '702.172a',
    '702.189a',
    '707.2.',
    '707.9a',
    '707.9b',
    '707.10.',
}


def _headings(lines: list[str]) -> dict[str, str]:
    """Extract only names. A new heading or an unfamiliar token form needs review."""
    names: dict[str, str] = {}
    for line in lines:
        fields = line.split()
        if not fields:
            continue
        label, body = fields[0], ' '.join(fields[1:])
        rule = label.removesuffix('.')
        if re.fullmatch(r'111\.10[a-z]+', label):
            match = re.match(r'An? (.+?) token is ', body)
            if not match:
                raise ValueError(f'Unrecognized token clause {rule}')
            name = match[1]
        elif re.fullmatch(r'70[12]\.\d+\.', label) and rule not in {'701.1', '702.1'}:
            name = body
        else:
            continue
        if not name or rule in names:
            raise ValueError(f'Empty or duplicate heading {rule}')
        names[rule] = name
    if drift := MECHANICS.symmetric_difference(names):
        raise ValueError(f'Unexpected or missing headings: {sorted(drift)}')
    return names


def _snapshot(source: Path) -> str:
    """Hash the UTF-8 body of each numbered line with whitespace collapsed.

    Examples and subrules occupy separate lines in this edition.
    """
    lines = source.read_text(encoding='utf-8-sig').splitlines()
    if lines[:3] != [
        'Magic: The Gathering Comprehensive Rules',
        '',
        'These rules are effective as of November 6, 2026.',
    ]:
        raise ValueError(f'Expected the {EDITION} Comprehensive Rules')

    clauses: dict[str, str] = {}
    subtypes: dict[str, list[str]] = {}
    for line in lines:
        fields = line.split(maxsplit=1)
        if not fields or fields[0] not in LABELS:
            continue
        rule = fields[0].removesuffix('.')
        if rule in clauses:
            raise ValueError(f'Duplicate clause {rule}')
        if len(fields) != 2:
            raise ValueError(f'Empty clause {rule}')
        body = ' '.join(fields[1].split())
        if rule in ('205.3g', '205.3h'):
            kind = 'artifact' if rule == '205.3g' else 'enchantment'
            # Import the enumerated terms. Fail the sync on any change of list format.
            _, sep, listing = body.partition(f'The {kind} types are ')
            names = re.sub(r' \(see rule [0-9.]+\)', '', listing.removesuffix('.'))
            types = names.replace(', and ', ', ').split(', ')
            if not sep or len(types) < 2 or not all(name.isalpha() for name in types):
                raise ValueError(f'Unrecognized {kind} subtype list')
            subtypes[f'{kind}_types'] = types
        clauses[rule] = hashlib.sha256(body.encode('utf-8')).hexdigest()

    missing = [label for label in LABELS if label.removesuffix('.') not in clauses]
    if missing:
        raise ValueError(f'Missing clauses: {", ".join(missing)}')
    snapshot = {
        'url': URL,
        'edition': EDITION,
        'clauses': clauses,
        **subtypes,
        'headings': _headings(lines),
    }
    return json.dumps(snapshot, indent=2, ensure_ascii=False) + '\n'


def main(argv: list[str] | None = None) -> None:
    """Validate the entire input before writing any pins."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--check', action='store_true', help='Fail on drift without writing')
    args = parser.parse_args(argv)
    try:
        snapshot = _snapshot(args.source)
        if args.check:
            if TARGET.read_text(encoding='utf-8') != snapshot:
                parser.error(f'{TARGET} differs from {args.source}')
        else:
            TARGET.write_text(snapshot, encoding='utf-8')
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
