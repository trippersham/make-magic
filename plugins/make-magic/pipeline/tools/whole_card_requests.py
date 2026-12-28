"""Freeze complete, source-only requests and reconstruct the same first-delivery slots offline."""

import gzip
import json
from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from pipeline.transforms.strategy import machine_vocab
from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.card_extraction import ability_prompt, fingerprint
from tools.mechanical_capture import Request
from tools.verify_mechanics import source_rows, study_object
from tools.whole_card_inventory import record, require_storage, store_bytes, validate_source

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
