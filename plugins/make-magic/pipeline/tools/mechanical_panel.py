"""Freeze one outcome-blind comparison panel for all authors and repeats in a round."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from uuid import UUID

from tools.verify_mechanics import read_sources

# Preserve the historical draw size and namespace for reproducible replay.
# This sample supplies cases for investigation. It cannot certify a whole card.
SIZE = 256
NAMESPACE = 'make-magic/comparison/v1'


def draw_panel(oracle_ids: list[str], *, round_number: int) -> list[str]:
    """Rank unique Oracle IDs by a round-specific digest, independent of list order.

    The fixed encoding keeps draws reproducible across runtimes. Commit to
    the round before observing results. Different rounds may overlap.
    """
    if round_number < 1 or len(oracle_ids) < SIZE:
        raise ValueError('Need a positive round and a full sampling frame')
    if len(set(oracle_ids)) != len(oracle_ids) or any(str(UUID(oid)) != oid for oid in oracle_ids):
        raise ValueError('Expected one canonical Oracle ID per card')

    def rank(oid: str) -> tuple[bytes, str]:
        return sha256(f'{NAMESPACE}/{round_number}/{oid}'.encode()).digest(), oid

    return sorted(oracle_ids, key=rank)[:SIZE]


def freeze_panel(oracle_ids: list[str], *, round_number: int, destination: Path) -> None:
    """Record the population and ordered membership before dispatching either arm."""
    panel = {
        'namespace': NAMESPACE,
        'round': round_number,
        'population': len(oracle_ids),
        'frame_sha256': sha256('\n'.join(sorted(oracle_ids)).encode()).hexdigest(),
        'oracle_ids': draw_panel(oracle_ids, round_number=round_number),
    }
    with destination.open('x', encoding='utf-8') as stream:
        json.dump(panel, stream, indent=2)
        stream.write('\n')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--round', type=int, required=True)
    args = parser.parse_args()
    rows = read_sources(args.inputs)
    freeze_panel([row['oracle_id'] for row in rows.values()], round_number=args.round, destination=args.destination)


if __name__ == '__main__':
    main()
