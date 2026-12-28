"""Check the frozen card inputs before starting or resuming an extraction study."""

import argparse
import gzip
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from pipeline.transforms.strategy.card_extraction import card_input


def _unique(items: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(items)
    if len(items) != len(result):
        raise ValueError('duplicate key in study input')
    return result


def read_sources(path: Path) -> dict[str, dict[str, Any]]:
    """Reject duplicate identities even if the caller assigned different row keys."""
    return source_rows(study_object(path.read_bytes()))


def study_object(raw: bytes) -> dict[str, Any]:
    """Decode the exact bytes checked against the study digest."""
    value = json.loads(raw, object_pairs_hook=_unique)
    if not isinstance(value, dict):
        raise ValueError('expected study object')
    return value


def source_rows(cards: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    identities = [card.get('oracle_id') for card in cards.values()]
    if not identities or not all(identities) or len(set(identities)) != len(identities):
        raise ValueError('missing or duplicate card identity')
    return cards


@dataclass(frozen=True)
class Inventory:
    sources: int
    lines: int
    native: tuple[str, ...]
    decks: int
    positions: int


def audit_inputs(cards_path: Path, decks_path: Path, inputs_path: Path) -> Inventory:
    """Compare the whole input with the frozen author request, including tags and face order."""
    cards = read_sources(cards_path)
    inputs = {key: card_input(card) for key, card in cards.items()}
    expected = json.loads(inputs_path.read_bytes(), object_pairs_hook=_unique)
    if inputs.keys() != expected.keys():
        raise ValueError(f'expected input set differs at {sorted(inputs.keys() ^ expected.keys())}')
    for key, data in inputs.items():
        if data != expected[key]:
            raise ValueError(f'{key} changed author input')
    by_id = {row['oracle_id']: row for row in inputs.values()}
    unused = set(by_id)
    with gzip.open(decks_path, 'rt', encoding='utf-8') as stream:
        decks = json.load(stream, object_pairs_hook=_unique)
    positions = 0
    for deck_id, deck in decks.items():
        if not deck['cards']:
            raise ValueError(f'{deck_id} has no positions')
        for i, card in enumerate(deck['cards']):
            identity = card['oracle_id']
            if card_input(card) != by_id.get(identity):
                raise ValueError(f'{deck_id} position {i} changed card source')
            unused.discard(identity)
            positions += 1
    if unused:
        raise ValueError(f'{len(unused)} unused card sources')
    # A position swap between decks preserves both cardinality and source identity.
    membership = {
        deck_id: [[c['oracle_id'], c.get('role'), c.get('quantity', 1)] for c in deck['cards']]
        for deck_id, deck in decks.items()
    }
    frozen = inputs_path.with_suffix('.decks.json')
    if membership != json.loads(frozen.read_bytes(), object_pairs_hook=_unique):
        raise ValueError('Changed deck membership, order, role or quantity')
    return Inventory(
        len(inputs),
        sum(len(data['lines']) for data in inputs.values()),
        tuple(sorted(key for key, data in inputs.items() if not data['lines'])),
        len(decks),
        positions,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cards', type=Path)
    parser.add_argument('decks', type=Path, help='Gzipped deck snapshots')
    parser.add_argument('inputs', type=Path, help='Independent frozen request inputs by row ID')
    args = parser.parse_args()
    print(json.dumps(asdict(audit_inputs(args.cards, args.decks, args.inputs))))


if __name__ == '__main__':
    main()
