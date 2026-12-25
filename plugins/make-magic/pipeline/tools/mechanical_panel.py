"""Freeze one outcome-blind comparison panel for all authors and repeats in a round."""

import argparse
import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from uuid import UUID

from pipeline.transforms.strategy.benchmark_contract import Comparison
from tools.verify_mechanics import read_sources

# On the original 1,664-card frame, 256 cards estimated the paired Linked
# change within three points in 92% of 5,000 draws. Full replay remains required.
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


@dataclass(frozen=True)
class PairedTotals:
    """Pool by supported expectation. Mutual admission is a separate diagnostic."""

    control: dict[str, int]
    candidate: dict[str, int]
    expected: int = 0
    shared: int = 0
    lost: int = 0
    gained: int = 0
    mutual_cards: int = 0
    mutual_expected: int = 0
    mutual_shared: int = 0
    mutual_lost: int = 0
    mutual_gained: int = 0


def compare_panel(
    oracle_ids: list[str],
    control: Mapping[str, tuple[str, Comparison]],
    candidate: Mapping[str, tuple[str, Comparison]],
) -> PairedTotals:
    """Reject drift in membership, labels and rejection accounting before scoring."""
    ids = set(oracle_ids)
    if not ids or len(ids) != len(oracle_ids) or ids != control.keys() or ids != candidate.keys():
        raise ValueError('Comparison membership differs from the frozen panel')
    states = Counter(), Counter()
    counts: Counter[str] = Counter()
    for oid in oracle_ids:
        old, new = control[oid], candidate[oid]
        for totals, (state, score) in zip(states, (old, new), strict=True):
            if state not in ('admitted', 'native', 'partial', 'rejected'):
                raise ValueError('Missing or unknown admission decision')
            if state == 'rejected' and (score.matched or score.extra or score.unreviewed):
                raise ValueError('A rejected answer cannot contribute claims')
            totals[state] += 1
        a, b = old[1], new[1]
        expected = a.matched | a.missed
        if expected != b.matched | b.missed:
            raise ValueError('The two arms need the same expectations')
        delta = {
            'expected': len(expected),
            'shared': len(a.matched & b.matched),
            'lost': len(a.matched - b.matched),
            'gained': len(b.matched - a.matched),
        }
        counts.update(delta)
        if old[0] != 'rejected' and new[0] != 'rejected':
            counts['mutual_cards'] += 1
            counts.update({'mutual_' + k: v for k, v in delta.items()})
    return PairedTotals(dict(states[0]), dict(states[1]), **counts)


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
