"""Inspect reviewed dispositions for CR 111.10, 701 and 702, offline.

Run python -m pipeline.transforms.strategy.mechanic_inventory [heading or rule].
An Event is a named occurrence. A characteristic is a membership query only.
An expansion requires a cited shared definition. Partial support covers only
the recorded projection. Unsupported means no reviewed route in this graph.

This report never supplies instructions to the author or traversal. To extend
coverage, add an independent consumer example in test_mechanic_inventory.py,
check the defining clause with sync_rule_sources and review the row's limit.
"""

import argparse
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.card_extraction import EXTRA_EVENTS
from pipeline.transforms.strategy.sync_rule_sources import EDITION, MECHANICS, URL
from pipeline.transforms.strategy.token_rules import verification

_DATA = Path(__file__).parent / 'data'


class Mechanic(BaseModel):
    """One exact CR heading, its production references and the boundary of the claim."""

    model_config = ConfigDict(extra='forbid', strict=True, frozen=True)

    rule: str
    name: str
    disposition: Literal['event', 'characteristic', 'expansion', 'partial', 'unsupported']
    via: tuple[str, ...] = ()
    limit: str = Field(pattern=r'\S')


class Inventory(BaseModel):
    """Version the reviewed set separately from the prompts and extraction cache."""

    model_config = ConfigDict(extra='forbid', strict=True, frozen=True)

    version: Literal[1]
    edition: str
    entries: tuple[Mechanic, ...]


def _expansions(directory: Path, sources: dict) -> dict[str, tuple[str, str]]:
    """Check both directions against the actual catalogs, including new rows.

    A definition can cite several rules. Its own heading must match its name
    and a defining clause. Helpers such as copying under CR 707 have no row.
    """
    headings = {name.lower().replace(' ', '-'): rule for rule, name in sources['headings'].items()}
    result = {}
    for catalog in ('token_rules', 'keyword_rules'):
        rows = json.loads((directory / f'{catalog}.json').read_bytes())
        for name, row in rows.items():
            approved = row.pop('verification', None)
            clauses = row['clauses']
            if not clauses or set(clauses).difference(sources['clauses']):
                raise ValueError(f'Unpinned definition for {name}')
            if approved != verification(name, row, sources):
                raise ValueError(f'Stale {catalog} definition for {name}')
            rule = headings.get(name)
            if rule is None and not any(c.startswith(('111.10', '701.', '702.')) for c in clauses):
                continue
            if not rule or rule in result or (rule not in clauses and f'{rule}a' not in clauses):
                raise ValueError(f'Missing or ambiguous rule binding for {name}')
            status = 'partial' if row.get('partial') else 'expansion'
            result[rule] = status, f'{catalog}.{name}'
    return result


def load_inventory(directory: Path = _DATA) -> Inventory:
    """Reject incomplete coverage, stale sources and unbound support claims."""
    inventory = Inventory.model_validate_json((directory / 'mechanic_inventory.json').read_bytes())
    sources = json.loads((directory / 'rule_sources.json').read_bytes())
    if inventory.edition != EDITION or sources['edition'] != EDITION or sources['url'] != URL:
        raise ValueError(f'Expected the {EDITION} Comprehensive Rules')
    headings = sources['headings']
    if set(headings) != MECHANICS:
        raise ValueError('The pinned heading index does not match this edition')
    entries = {m.rule: m.name for m in inventory.entries}
    if len(entries) != len(inventory.entries):
        raise ValueError('Duplicate inventory rule')
    if entries != headings:
        raise ValueError(f'Inventory differs from the pinned headings: {sorted(entries.items() ^ headings.items())}')

    definitions = _expansions(directory, sources)
    events = set(load_assets().events) | EXTRA_EVENTS
    for row in inventory.entries:
        via = row.via
        if row.disposition != 'unsupported':
            clause = row.rule if row.rule.startswith('111.') else f'{row.rule}a'
            if clause not in sources['clauses'] or not via or len(via) != len(set(via)):
                raise ValueError(f'Incomplete evidence for {row.name}')
        if row.rule in definitions:
            status, reference = definitions[row.rule]
            valid = row.disposition == status and via == (reference,)
        elif row.rule.startswith('111.'):
            valid = row.disposition == 'unsupported' and not via
        elif row.rule == '701.12':
            valid = (
                row.disposition == 'partial'
                and via == ('provision.exchange-control',)
                and '701.12b' in sources['clauses']
            )
        elif row.disposition == 'characteristic':
            valid = via == (f"keyword:'{row.name.lower()}'",)
        elif row.disposition == 'partial':
            from pipeline.transforms.strategy.corpus_rules import routes

            properties = {port for ports in routes().values() for port in ports if port.startswith('property:')}
            valid = set(via) <= events | properties | {reference for _, reference in definitions.values()} | {
                'casting.spree'
            }
        elif row.disposition == 'event':
            valid = set(via) <= events
        else:
            valid = row.disposition == 'unsupported' and not via
        if not valid:
            raise ValueError(f'Invalid {row.disposition} claim for {row.rule} {row.name}: {via}')
    return inventory


def main(argv: list[str] | None = None) -> None:
    """Validate the whole edition even when selecting one mechanic."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('heading', nargs='?', help='Exact heading (case insensitive) or CR number')
    args = parser.parse_args(argv)
    try:
        inventory = load_inventory()
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))
    if args.heading is not None:
        term = args.heading.casefold()
        matches = tuple(row for row in inventory.entries if term in (row.rule, row.name.casefold()))
        if not matches:
            parser.error(f'Unknown heading: {args.heading}')
        inventory = inventory.model_copy(update={'entries': matches})
    print(inventory.model_dump_json(indent=2, exclude_defaults=True))


if __name__ == '__main__':
    main()
