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
    '107.18.',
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
    '700.2i',
    # Pin the defining clauses for each claimed Event, partial form
    # and characteristic as well as those used by shared definitions.
    *(f'701.{n}a' for n in (2, 5, 7, 8, 9, 13, 16, 18, 21, 22, 23, 26, 34)),
    '701.26b',
    '701.36a',
    '701.36b',
    '701.66a',
    *(f'702.{n}a' for n in (2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 15, 17, 19, 20, 24, 111)),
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
    '707.2.',
    '707.9a',
    '707.9b',
    '707.10.',
    # Direct keyword prices, linked spell instructions and starting-deck permissions.
    '702.102a',
    '702.102b',
    '702.102c',
    '702.102d',
    '702.132a',
    '702.139a',
    '702.139b',
    '702.139c',
    '702.139d',
    '702.148a',
    '702.148b',
    '702.166a',
    '702.166b',
    '702.166c',
    '702.166d',
    '702.47a',
    '702.47b',
    '702.47c',
    '702.47d',
    '702.47e',
    '702.49a',
    '702.49b',
    '702.49c',
    '702.49d',
    # Defining clauses and exceptions for the reviewed mechanic families.
    *[
        '301.5a',
        '301.5d',
        '303.4b',
        '303.4e',
        '603.4.',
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
