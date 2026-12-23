"""Refresh data/rule_sources.json from a local Comprehensive Rules TXT file.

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
# Wizards ends numeric labels with a period and lettered labels with the letter.
LABELS = [
    '106.12.',
    '106.12a',
    '111.3.',
    '111.10a',
    '111.10b',
    '111.10c',
    '111.10f',
    '111.10g',
    '111.10h',
    '111.10w',
    '111.10x',
    '115.6.',
    '118.12.',
    '118.12a',
    '201.5.',
    '205.3g',
    '603.6a',
    '603.7.',
    '605.1a',
    '605.1b',
    '605.5b',
    '701.36a',
    '701.36b',
    '702.24a',
    '702.122a',
    '702.123a',
    '702.189a',
    '707.2.',
    '707.9a',
    '707.9b',
]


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
    artifacts: list[str] = []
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
        if rule == '205.3g':
            # Import the enumerated terms. Fail the sync on any change of list format.
            _, sep, listing = body.partition('The artifact types are ')
            names = re.sub(r' \(see rule [0-9.]+\)', '', listing.removesuffix('.'))
            artifacts = names.replace(', and ', ', ').split(', ')
            if not sep or len(artifacts) < 2 or not all(name.isalpha() for name in artifacts):
                raise ValueError('Unrecognized artifact subtype list')
        clauses[rule] = hashlib.sha256(body.encode('utf-8')).hexdigest()

    missing = [label for label in LABELS if label.removesuffix('.') not in clauses]
    if missing:
        raise ValueError(f'Missing clauses: {", ".join(missing)}')
    return (
        json.dumps({'url': URL, 'edition': EDITION, 'clauses': clauses, 'artifact_types': artifacts}, indent=2) + '\n'
    )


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
