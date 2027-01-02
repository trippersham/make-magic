"""Freeze complete, source-only requests and reconstruct the same first-delivery slots offline."""

import gzip
import json
import os
import re
from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from pipeline.transforms.strategy import machine_vocab
from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.card_extraction import ability_prompt, fingerprint
from tools.mechanical_capture import Request
from tools.verify_mechanics import source_rows, study_object
from tools.whole_card_inventory import record, require_storage, sealed, store_bytes, validate_source

type Sources = dict[str, dict[str, Any]]
# Leave room for SQLite rollback, the provider subprocess and the uncommitted reply.
IN_FLIGHT = 12 * 1024**2


class Protocol(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, frozen=True)
    model: str = Field(pattern=r'^[\w.-]+$')
    effort: Literal['low', 'medium', 'high', 'xhigh']
    timeout: int = Field(gt=0)
    repeats: int = Field(ge=2)


class Bundle(BaseModel):
    """One copy of the provider schema per author. No review information in the prompt set."""

    model_config = ConfigDict(extra='forbid', strict=True)
    extraction: int
    derivation: int
    contract: str
    schema_text: str
    sources: dict[str, str]
    prompts: dict[str, str]
    hashes: dict[str, str]

    def verify(self, cards: Sources) -> None:
        if sha256(self.schema_text.encode()).hexdigest() != self.contract:
            raise ValueError('changed author schema')
        expected = {key for key, card in cards.items() if card['lines']}
        if self.prompts.keys() != expected or self.hashes.keys() != expected or self.sources != _sources(cards):
            raise ValueError('changed author sources')
        for key, prompt in self.prompts.items():
            if sha256(prompt.encode()).hexdigest() != self.hashes[key]:
                raise ValueError(f'{key} changed prompt')
            if not prompt.endswith('\nCard data:\n' + json.dumps(cards[key], ensure_ascii=False)):
                raise ValueError(f'{key} source does not match prompt')


class Author(BaseModel):
    """The complete schema plus both versions identify the declared author."""

    model_config = ConfigDict(extra='forbid', strict=True, frozen=True)
    contract: str = Field(pattern='^[0-9a-f]{64}$')
    extraction: int = Field(gt=0)
    derivation: int = Field(gt=0)

    def check(self, bundle: Bundle, title: str) -> None:
        if (bundle.contract, bundle.extraction, bundle.derivation) != (self.contract, self.extraction, self.derivation):
            raise ValueError(f'Changed {title} author')


class Cohorts(BaseModel):
    """One sealed schedule. Its pressure subset uses the same first delivery as the full panel."""

    model_config = ConfigDict(extra='forbid', strict=True)
    version: Literal['paired-v2']
    baseline: Author
    candidate: Author
    pressure: list[str] = Field(min_length=1)
    gold: list[str] = Field(min_length=1)
    held: dict[str, Annotated[list[str], Field(min_length=1)]]

    def check(self, cards: Sources) -> None:
        if list(cards) != self.gold or not self.held.keys() <= cards.keys():
            raise ValueError('Changed cohort membership or order')
        if len(set(self.pressure)) != len(self.pressure) or not set(self.pressure) <= cards.keys():
            raise ValueError('Missing, repeated or unknown pressure cohort member')
        if any(not cards[key]['lines'] for key in self.pressure):
            raise ValueError('Only authored cards may enter the pressure cohort')

    def check_reviews(self, report: dict) -> None:
        # Block dispatch on surprise holds. Never discard a challenge or silently
        # certify it because the independent reviewer accepted the remainder.
        if set(report['held']) != self.held.keys():
            raise ValueError('Reference holds changed after registration')
        for key, expected in self.held.items():
            review = report['reviews'][key]
            blocked = [k for k, status in review['decisions'].items() if status in ('disputed', 'gap')]
            if review['wire'] != 'valid' or not blocked or sorted(expected) != sorted(blocked):
                raise ValueError('Review does not match the registered held questions')


def cohorts(root: Path, pair: dict, cards: Sources) -> Cohorts | None:
    if 'cohorts' not in pair:
        return None
    plan = Cohorts.model_validate(sealed(root, pair['cohorts']))
    plan.check(cards)
    return plan


def _sources(cards: Sources) -> dict[str, str]:
    for card in source_rows(cards).values():
        validate_source(card)
    return {key: fingerprint(card) for key, card in cards.items()}


def freeze(cards: Sources) -> Bundle:
    sources = _sources(cards)
    prompts = {key: ability_prompt(card) for key, card in cards.items() if card['lines']}
    wire = json.dumps(Extraction.model_json_schema(), separators=(',', ':'))
    return Bundle(
        extraction=machine_vocab.EXTRACTION_VERSION,
        derivation=machine_vocab.DERIVATION_VERSION,
        contract=machine_vocab.author_contract(),
        schema_text=wire,
        sources=sources,
        prompts=prompts,
        hashes={k: sha256(v.encode()).hexdigest() for k, v in prompts.items()},
    )


def schedule(cards: Sources, base: Bundle, candidate: Bundle, config: Protocol) -> Iterator[Request]:
    """Hold the inputs constant. Alternate who goes first by source and by repeat."""
    base.verify(cards)
    candidate.verify(cards)
    arms = (('baseline', base), ('candidate', candidate))
    setting = config.model_dump_json().encode()
    for repeat in range(config.repeats):
        for i, key in enumerate(key for key, c in cards.items() if c['lines']):
            for name, bundle in reversed(arms) if (i + repeat) % 2 else arms:
                yield (
                    f'{name}-{repeat + 1}',
                    key,
                    b'\0'.join((setting, bundle.schema_text.encode(), bundle.prompts[key].encode())),
                )


def load_bundle(path: Path, digest: str) -> Bundle:
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError('changed request bundle')
    return Bundle.model_validate(study_object(gzip.decompress(data)))


def packed(bundle: Bundle) -> bytes:
    return gzip.compress(bundle.model_dump_json().encode(), compresslevel=3, mtime=0)


def request_plan(cards: Sources, base: Bundle, candidate: Bundle, config: Protocol) -> dict:
    requests = [[arm, key, sha256(raw).hexdigest()] for arm, key, raw in schedule(cards, base, candidate, config)]
    if not requests:
        raise ValueError('no eligible requests')
    return {
        'protocol': config.model_dump(),
        'sources': base.sources,
        'native': [k for k, d in cards.items() if not d['lines']],
        'slots': requests,
    }


def prepare(work: Path, cards: Sources, base: Bundle, config: Protocol) -> dict:
    """Dry run. Bind every slot, even identical prompts, without creating a delivery ledger."""
    candidate = freeze(cards)
    plan = request_plan(cards, base, candidate, config)
    blobs = {name: packed(b) for name, b in [('baseline', base), ('candidate', candidate)]}
    unique = {sha256(blob).hexdigest(): blob for blob in blobs.values()}
    size = sum(map(len, unique.values()))
    require_storage(work, IN_FLIGHT + size + len(json.dumps(plan).encode()))
    plan['bundles'] = {name: sha256(data).hexdigest() for name, data in blobs.items()}
    record(work / 'requests.json', plan)
    for digest, data in unique.items():
        store_bytes(work / (digest + '.json.gz'), data)
    return {
        'requests': len(plan['slots']),
        'native': plan['native'],
        'calls': 0,
        'compressed_bytes': size,
        'in_flight_bytes': IN_FLIGHT,
        'bundles': plan['bundles'],
    }


def verify_control(base: Bundle, data: Sources, pins: dict) -> None:
    """The independent control environment signs the complete wire request, not just the card suffix."""
    base.verify(data)
    requests = pins['requests']
    if (
        (base.contract, base.extraction, base.derivation) != (pins['author'], pins['extraction'], pins['derivation'])
        or {k: sha256(json.dumps(v, separators=(',', ':')).encode()).hexdigest() for k, v in data.items()}
        != {k: entry['input'] for k, entry in requests.items()}
        or base.hashes != {k: entry['prompt'] for k, entry in requests.items() if data[k]['lines']}
    ):
        raise ValueError('Author bundle does not match the independently frozen control')


def approved_pair(root: Path, work: Path) -> dict:
    """The operator supplies the reviewed digest independently of the mutable campaign."""
    path = root / 'paired.json'
    raw = path.read_bytes()
    if path.resolve().is_relative_to(work.resolve()) or sha256(raw).hexdigest() != os.getenv(
        'MAKE_MAGIC_PAIRED_SHA256'
    ):
        raise ValueError('Expected independent paired.json pin in MAKE_MAGIC_PAIRED_SHA256')
    pair = study_object(raw)
    if not {'study', 'delivery', 'control'} <= pair.keys():
        raise ValueError('Missing approved delivery and control pins')
    for entry in ('study', 'delivery', 'control', *({'cohorts'} & pair.keys())):
        if (root / pair[entry]['path']).resolve().is_relative_to(work.resolve()):
            raise ValueError('Campaign evidence must be outside the workspace')
    return pair


def approved_author(root: Path, pair: dict, cards: Sources) -> tuple[Bundle, Protocol, dict]:
    """The control generation is fixed for this study, including at initialization."""
    delivery = sealed(root, pair['delivery'])
    pins = sealed(root, pair['control'])
    if pins['inventory'] != sealed(root, pair['study'])['inventory']:
        raise ValueError('Control panel changed')
    anchor = delivery['baseline']
    baseline = load_bundle(root / anchor['path'], anchor['sha256'])
    verify_control(baseline, cards, pins)
    config = Protocol.model_validate(delivery['protocol'])
    plan = cohorts(root, pair, cards)
    if plan is not None:
        plan.baseline.check(baseline, 'control')
        if config.repeats != 2:
            raise ValueError('The paired campaign requires two repeats per arm')
    elif (baseline.extraction, baseline.derivation) != (29, 46):
        raise ValueError('Expected the v29/d46 control for the historical study')
    return baseline, config, sealed(root, delivery['probe'])


def check_candidate(base: Bundle, candidate: Bundle) -> None:
    """Version labels alone cannot make a second copy of the same wire contract a control."""
    if candidate.extraction <= base.extraction or candidate.contract == base.contract:
        raise ValueError('Expected a distinct candidate author contract')


def read_plan(work: Path, cards: Sources, config: Protocol, *, control: Bundle | None = None) -> tuple[Bundle, Bundle]:
    """Verify both arms before using either. Standalone trials only compare one installed author."""
    path = work / 'requests.json'
    if not path.is_file():
        raise ValueError('Missing campaign request plan')
    manifest = study_object(path.read_bytes())
    pins = manifest['bundles']
    if pins.keys() != {'baseline', 'candidate'} or not all(
        isinstance(v, str) and re.fullmatch('[0-9a-f]{64}', v) for v in pins.values()
    ):
        raise ValueError('Invalid request bundle pins')
    bundles = {name: load_bundle(work / (v + '.json.gz'), v) for name, v in pins.items()}
    base, candidate = bundles['baseline'], bundles['candidate']
    if control is None:
        if base != candidate or any((work / name).exists() for name in ('campaign.json', 'paired.json')):
            raise ValueError('Missing independent campaign control')
    else:
        if base != control:
            raise ValueError('Workspace control differs from the independently pinned author')
        check_candidate(base, candidate)
    expected = request_plan(cards, base, candidate, config)
    if Protocol.model_validate(manifest['protocol']) != config or manifest != {**expected, 'bundles': pins}:
        raise ValueError('changed delivery manifest')
    return base, candidate
