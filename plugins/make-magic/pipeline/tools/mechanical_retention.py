"""Replay frozen declarations through the real graph. No provider or private data is required for public tests.

A case protects the supported facts of ONE delivery and the reviewed exclusions
it respected. Never union outputs from distinct deliveries to satisfy a case.
Membership and the evidence bytes are pinned before checking the next build.
"""

import argparse
import gzip
import os
from collections import defaultdict
from collections.abc import Iterable, Iterator
from hashlib import file_digest
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from pipeline.transforms.strategy.ability_compiler import validate_citations
from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.ability_migration import migrate_outcomes, migrate_restrictions, migrate_values
from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.benchmark_contract import Claims, dependency, project
from pipeline.transforms.strategy.card_extraction import card_input, fingerprint
from pipeline.transforms.strategy.cel_program import HISTORICAL_INPUT
from pipeline.transforms.strategy.graph_builder import direct_enabled
from pipeline.transforms.strategy.graph_observation import CompiledGraph, Selector, inspect_card
from pipeline.transforms.strategy.instructions import CardRecord
from pipeline.transforms.strategy.legacy_extraction import migrate_legacy_extraction
from pipeline.transforms.strategy.machine_vocab import EXTRACTION_VERSION
from pipeline.transforms.strategy.selected_face import select_face
from pipeline.transforms.strategy.structured_author import GenerationError, checked_document, decode_document

type View = Literal['basic', 'linked']


class Frozen(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True, strict=True)


class Failure(Frozen):
    view: View
    lost: Claims
    contradictions: Claims


def _validate_claims(claims: Claims) -> None:
    """Reject malformed archive keys even when they have no matching obligation."""
    for line, direction, value in claims:
        if type(line) is not int or line < 1 or direction not in ('in', 'pay', 'out') or not value.strip():
            raise ValueError(f'Invalid claim {(line, direction, value)}')


class Checks(Frozen):
    required: Claims = frozenset()
    excluded: Claims = frozenset()

    @model_validator(mode='after')
    def coherent(self):
        if self.required & self.excluded:
            raise ValueError('Conflicting verdicts')
        _validate_claims(self.required | self.excluded)
        return self

    def compare(self, observed: Claims, view: View) -> Failure | None:
        """Only an explicitly excluded claim can contradict the archive."""
        _validate_claims(observed)
        lost = self.required - observed
        contradictions = self.excluded & observed
        if lost or contradictions:
            return Failure(view=view, lost=lost, contradictions=contradictions)
        return None


class Operation(Frozen):
    line: int = Field(gt=0)
    event: str = Field(min_length=1)
    trigger: str | None = None

    def selector(self, oracle_id: str) -> Selector:
        return Selector(0, oracle_id=oracle_id, **self.model_dump())


class Dependency(Frozen):
    result: Operation
    prior: Operation


class Fresh(Frozen):
    oracle_id: str
    fingerprint: str
    reply: str = Field(min_length=1)


class Case(Frozen):
    run: str = Field(min_length=1)
    card: dict[str, Any]
    fingerprint: str
    reply: str = Field(min_length=1)
    legacy_version: Literal[17, 18, 'pre-v25'] | None = None
    basic: Checks
    linked: Checks
    dependencies: frozenset[Dependency] = frozenset()
    unresolved_face: bool = False
    rejected: bool = False

    @model_validator(mode='after')
    def validate_input(self):
        data = card_input(self.card)
        if not data['oracle_id'] or fingerprint(data) != self.fingerprint:
            raise ValueError('Changed card source')
        if (self.rejected or self.unresolved_face) and (
            self.basic.required or self.linked.required or self.dependencies
        ):
            raise ValueError('Unscored source has positive obligations')
        if self.rejected and self.unresolved_face:
            raise ValueError('Only one reason for an unscored source')
        for checks in (self.basic, self.linked):
            for _, direction, value in checks.required | checks.excluded:
                separators = {'.', '|'} & set(value)
                if checks is self.basic or direction == 'pay':
                    if separators:
                        raise ValueError('Invalid basic or price obligation')
                elif (direction == 'out' and value.count('|') != 2) or (direction == 'in' and separators != {'.'}):
                    raise ValueError('Invalid linked obligation')
            if any(n > len(data['lines']) for n, _, _ in checks.required | checks.excluded):
                raise ValueError('Citation outside the card')
        return self


def graphs(case: Case) -> Iterator[CompiledGraph]:
    """Validate before face selection. A missing face has no measurable operations."""
    if not direct_enabled():
        raise ValueError('Retention requires direct construction')
    card = case.card
    source = card_input(card)
    try:
        if case.legacy_version in (17, 18):
            packet = migrate_legacy_extraction(case.reply, source_version=case.legacy_version, lines=source['lines'])
        else:
            payload = decode_document(case.reply.encode())
            if case.legacy_version == 'pre-v25':
                # An archived rejection may predate a well-formed document.
                # Normalize only shape errors at the historical wire boundary.
                try:
                    payload = migrate_values(migrate_outcomes(payload))
                except (KeyError, TypeError, AttributeError) as exc:
                    raise ValueError('Malformed pre-v25 extraction') from exc
            packet = Extraction.model_validate(
                payload, context=HISTORICAL_INPUT if case.legacy_version == 'pre-v25' else None
            )
        if case.legacy_version is not None:
            packet = migrate_restrictions(packet, source['lines'])
        validate_citations(packet, source['lines'])
    except (GenerationError, ValueError):
        if case.rejected:
            return
        raise
    if case.rejected:
        raise ValueError('Review previously rejected delivery')
    record = CardRecord(
        oracle_id=source['oracle_id'],
        source_name=source['name'],
        lines=source['lines'],
        fingerprint=case.fingerprint,
        model_id='offline',
        extraction_version=EXTRACTION_VERSION,
        extraction=packet,
    )
    faces = card.get('card_faces')
    names = [face['name'] for face in faces] if faces else []
    if not names and '//' in (card.get('type_line') or ''):
        names = [s.strip() for s in card['name'].split('//')]
    choices = [dict(card, selected_face=name) for name in names]
    selected = [c for c in choices if select_face(c, record.lines) is not None]
    if case.unresolved_face and (not choices or selected):
        raise ValueError('Expected unresolved face, review the new source')
    if choices and not selected:
        if case.unresolved_face:
            return
        raise ValueError('Unresolved face cannot prove a graph obligation')
    if selected and len(selected) != len(choices):
        raise ValueError('Only some faces resolved')
    for choice in selected or [card]:
        graph = inspect_card(choice, record, set(load_assets().events))
        if not graph.sources or any(
            a.oracle_id != source['oracle_id'] for a in graph.abilities if a.line and a.holder is None
        ):
            raise ValueError('Missing or inconsistent issuer')
        yield graph


def inspect(case: Case) -> Iterator[Failure]:
    """Keep both projections on every face, including new emissions on old lines."""
    source = card_input(case.card)
    prices = frozenset(
        i for i, line in enumerate(source['lines'], 1) if line.rpartition(' | ')[2].lower().startswith('spree')
    )
    basic: Claims = frozenset()
    linked: Claims = frozenset()
    pending = set(case.dependencies)
    for graph in graphs(case):
        for check in case.dependencies:
            identity = source['oracle_id']
            status = dependency(graph, check.result.selector(identity), check.prior.selector(identity))
            if status == 'supported':
                pending.discard(check)
            elif status != 'missing':
                raise ValueError(f'{status} dependency {check.model_dump_json()}')
        got = project(graph, mode_prices=prices)
        basic |= got.basic | got.additional_basic
        linked |= got.linked | got.additional_linked
    if pending:
        raise ValueError(f'Missing dependencies {pending}')
    for failure in (case.basic.compare(basic, 'basic'), case.linked.compare(linked, 'linked')):
        if failure:
            yield failure


class Manifest(Frozen):
    # Only the original archive format predates explicit outcome choices.
    # Never infer a version by retrying a rejected response.
    format_version: Literal[1, 2] = 1
    cases: int = Field(gt=0)
    digest: str


def _digest(path: Path) -> str:
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def freeze(root: Path, cases: Iterable[Case]) -> None:
    """Create a new private bundle. Never update the baseline in the test command."""
    seen = set()
    lines = []
    for case in cases:
        raw = case.model_dump_json()
        checked = Case.model_validate_json(raw)
        key = checked.run, checked.card['oracle_id']
        if key in seen:
            raise ValueError(f'Duplicate delivery {key}')
        seen.add(key)
        lines.append(raw)
    if not seen:
        raise ValueError('Empty history')
    root.mkdir(mode=0o700)
    path = root / 'cases.jsonl.gz'
    with gzip.open(path, 'xt', encoding='utf-8') as stream:
        for line in lines:
            print(line, file=stream)
    manifest = Manifest(format_version=2, cases=len(seen), digest=_digest(path))
    (root / 'manifest.json').write_text(manifest.model_dump_json(), encoding='utf-8')


type History = dict[tuple[str, str], Case]


def load(root: Path) -> History:
    path = root / 'cases.jsonl.gz'
    manifest = Manifest.model_validate(decode_document((root / 'manifest.json').read_bytes()))
    if _digest(path) != manifest.digest:
        raise ValueError('History digest mismatch')
    history: History = {}
    with gzip.open(path, 'rb') as stream:
        for row in stream:
            raw = decode_document(row)
            if not isinstance(raw, dict) or any(
                not isinstance(raw.get(view), dict) or set(raw[view]) != {'required', 'excluded'}
                for view in ('basic', 'linked')
            ):
                raise ValueError('Missing verdict sets')
            case = Case.model_validate_json(row)
            if manifest.format_version == 1 and case.legacy_version is None:
                case = case.model_copy(update={'legacy_version': 'pre-v25'})
            identity = case.run, case.card['oracle_id']
            if identity in history:
                raise ValueError(f'Duplicate delivery {identity}')
            history[identity] = case
    if manifest.cases != len(history):
        raise ValueError('History membership mismatch')
    return history


def _retain(previous: History, current: History) -> None:
    for key, old in previous.items():
        if key not in current:
            raise ValueError(f'Missing delivery {key}')
        new = current[key]
        if old.card != new.card or old.reply != new.reply or old.legacy_version != new.legacy_version:
            raise ValueError(f'Changed evidence {key}')
        if new.rejected and not old.rejected:
            raise ValueError(f'New rejection {key}')
        if new.unresolved_face and not old.unresolved_face:
            raise ValueError(f'Lost face evidence {key}')
        if not old.dependencies <= new.dependencies:
            raise ValueError(f'Weaker dependencies {key}')
        for a, b in ((old.basic, new.basic), (old.linked, new.linked)):
            if not a.required <= b.required or not a.excluded <= b.excluded:
                raise ValueError(f'Weaker obligations {key}')


def _check(cases: Iterable[Case], *, fresh: bool) -> int:
    errors = []
    count = 0
    schema = Extraction.model_json_schema() if fresh else None
    for case in cases:
        count += 1
        label = f'{case.run} {case.card["name"]}'
        try:
            if schema is not None:
                checked_document(case.reply.encode(), schema)
            for failure in inspect(case):
                errors.append(f'{label} {failure.model_dump_json()}')
            if case.unresolved_face or case.rejected:
                count -= 1
        except (ValueError, GenerationError) as exc:
            errors.append(f'{label} rejected: {str(exc).splitlines()[0]}')
    if errors:
        raise ValueError('\n'.join(errors))
    return count


def verify(root: Path, *, previous: Path | None = None, pin: Path | None = None) -> int:
    """Report every loss and new contradiction even if other claims were recovered."""
    if pin is not None and _digest(root / 'cases.jsonl.gz') != pin.read_text().strip():
        raise ValueError('Unexpected installed history digest')
    history = load(root)
    if previous is not None:
        _retain(load(previous), history)
    return _check(history.values(), fresh=False)


def verify_fresh(root: Path, replies: Iterable[Fresh], *, panel: frozenset[str] | None = None) -> int:
    """One new delivery per frozen source must meet all of its established obligations."""
    history: dict[str, list[Case]] = defaultdict(list)
    for (_, oid), case in load(root).items():
        if panel is None or oid in panel:
            history[oid].append(case)
    if not history or (panel is not None and panel != history.keys()):
        raise ValueError('Missing panel sources in history')
    seen = set()
    candidates = []
    for reply in replies:
        oid = reply.oracle_id
        if oid in seen:
            raise ValueError(f'Duplicate fresh delivery {oid}')
        seen.add(oid)
        if oid not in history or any(c.fingerprint != reply.fingerprint for c in history[oid]):
            raise ValueError(f'Unexpected fresh source {oid}')
        previous = history[oid]
        checks = {}
        for view in ('basic', 'linked'):
            obligations: list[Checks] = [getattr(c, view) for c in previous]
            checks[view] = Checks(
                required=frozenset(x for v in obligations for x in v.required),
                excluded=frozenset(x for v in obligations for x in v.excluded),
            )
        candidates.append(
            Case(
                run='fresh',
                card=previous[0].card,
                fingerprint=reply.fingerprint,
                reply=reply.reply,
                basic=checks['basic'],
                linked=checks['linked'],
                dependencies=frozenset(x for c in previous for x in c.dependencies),
            )
        )
    if seen != history.keys():
        raise ValueError(f'Missing fresh deliveries {sorted(history.keys() - seen)}')
    return _check(candidates, fresh=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--previous', type=Path, help='Require this entire prior history')
    mode.add_argument('--fresh', type=Path, help='One Fresh JSON record per expected source')
    parser.add_argument('--panel', type=Path, help='Frozen selection of Oracle IDs, one per line')
    args = parser.parse_args()
    os.environ['MAKE_MAGIC_GRAPH_BUILDER'] = 'direct'
    if args.fresh:
        panel = frozenset(args.panel.read_text().splitlines()) if args.panel else None
        with args.fresh.open('rb') as f:
            retained = verify_fresh(args.bundle, (Fresh.model_validate(decode_document(r)) for r in f), panel=panel)
    else:
        if args.panel:
            parser.error('--panel requires --fresh')
        retained = verify(args.bundle, previous=args.previous)
    print(f'{retained} deliveries retained')
