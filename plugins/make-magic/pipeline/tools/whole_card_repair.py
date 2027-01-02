"""Opt in to one separate proposal for a verified candidate compiler failure."""

import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.extraction_repair import RepairProposal, propose_repair
from pipeline.transforms.strategy.instructions import CardRecord
from tools import whole_card_dispatch as dispatch
from tools.codex_receipt import ready
from tools.mechanical_capture import Capture, CaptureError, Request, Response
from tools.verify_mechanics import study_object
from tools.whole_card_admission import assess
from tools.whole_card_inventory import record
from tools.whole_card_requests import Bundle, Protocol, Sources, freeze, schedule


def _campaign(
    work: Path, cards: Sources, config: Protocol, evidence: Path | None
) -> tuple[Bundle, dict[tuple[str, str], Response]]:
    """Rebuild both arms read-only. Preparing a new campaign could mask missing evidence."""
    if not all((work / name).is_file() for name in ('started', 'cli.json', 'requests.json')):
        raise CaptureError('Missing first campaign evidence')
    base, candidate = dispatch.verified_plan(work, cards, config, evidence)
    if candidate != freeze(cards):
        raise ValueError('Run repair in the matching candidate installation')
    replies = Capture(work / 'capture.db').audit(
        schedule(cards, base, candidate, config),
        settings=(config.model, config.effort),
    )
    # The ledger preserves partial output as delivered to prevent a second attempt.
    # A verified refusal also closes a slot, but a timeout never completes the campaign.
    for pair, reply in replies.items():
        if reply.status == 'refused' and dispatch._interrupted(reply, config):
            continue
        if not ready(reply, model=config.model, effort=config.effort, seen=set()):
            raise CaptureError(f'Incomplete first capture for {pair}')
    return candidate, replies


def _proposal(work: Path, config: Protocol, slot: Request) -> str:
    """Only the directory creator can dispatch. A failed or missing claim never authorizes a retry."""
    arm, key, _ = slot
    storage = work / 'repairs' / sha256(json.dumps([arm, key]).encode()).hexdigest()
    pin = study_object((work / 'cli.json').read_bytes())
    if not storage.exists():
        if (work / 'PAUSE').exists() or dispatch.identify_cli() != pin:
            raise CaptureError('Paused campaign or changed author executable')
        # Do not claim a new proposal if any earlier sessions collide.
        dispatch.other_sessions(work, storage, strict=True)
        # Keep a claim outside the removable proposal. A crash between the
        # claim and ledger creation must also block a second dispatch.
        claims = work / 'repair-claims'
        claims.mkdir(mode=0o700, exist_ok=True)
        try:
            (claims / storage.name).touch(mode=0o600, exist_ok=False)
            storage.mkdir(mode=0o700, parents=True)
        except FileExistsError as exc:
            raise CaptureError('Repair already claimed') from exc
        # Dispatch checks the pin again when it selects the executable for this request.
        record(storage / 'cli.json', pin)
        dispatch._dispatch(storage, config, lambda: (slot,), 1, campaign=work)
    if not (storage / 'started').is_file() or not (storage / 'cli.json').is_file():
        raise CaptureError('Incomplete repair claim')
    if study_object((storage / 'cli.json').read_bytes()) != pin:
        raise CaptureError('Changed repair executable pin')
    reply = Capture(storage / 'capture.db').audit(
        [slot], reserved=dispatch.other_sessions(work, storage), settings=(config.model, config.effort)
    )[arm, key]
    if not ready(reply, model=config.model, effort=config.effort, seen=set()):
        raise CaptureError('Unverified repair delivery')
    return reply.raw.decode()


def propose(
    work: Path, cards: Sources, config: Protocol, *, arm: str, key: str, evidence: Path | None = None
) -> RepairProposal:
    """Audit the entire first campaign and use only the selected occurrence's sealed bytes.

    The direct compiler owns repair eligibility and the review delta. Neither a clean
    compilation nor a successful transport promotes the proposal to a first delivery.
    """
    config = Protocol.model_validate(vars(config))
    cards = deepcopy(cards)
    candidate, replies = _campaign(work, cards, config, evidence)
    if not arm.startswith('candidate-') or (arm, key) not in replies:
        raise CaptureError('Unknown candidate occurrence')
    # A collision in a different proposal must not suppress an independent
    # replay. Check all attempts of the selected original before compilation.
    reserved = dispatch.other_sessions(work, work)
    attempts = Capture(work / 'capture.db').history(arm, key)
    if any(reply and reply.session in reserved for reply in attempts):
        raise CaptureError('Duplicate session')
    first = replies[arm, key]
    source = cards[key]
    admission = assess(source, first, model=config.model, effort=config.effort, seen=set())
    if admission.status != 'compiler' or not admission.gaps:
        raise CaptureError('Expected a verified compiler gap')
    original = CardRecord(
        oracle_id=source['oracle_id'],
        source_name=source['name'],
        source_type_line=source['type_line'],
        lines=source['lines'],
        fingerprint=candidate.sources[key],
        model_id=first.model,
        extraction_version=candidate.extraction,
        author_contract=candidate.contract,
        author_prompt=candidate.hashes[key],
        extraction=Extraction.model_validate_json(first.raw),
    )

    class Author:
        def generate(self, prompt: str, *, schema: dict) -> str:
            wire = json.dumps(schema, separators=(',', ':'))
            if wire != candidate.schema_text:
                raise CaptureError('Changed ordered repair schema')
            # Bind the original session locally. The provider sees only the production
            # repair prompt (including exact previous bytes) and its ordered schema.
            settings = json.dumps({'protocol': config.model_dump(), 'first_session': first.session}).encode()
            request = b'\0'.join((settings, wire.encode(), prompt.encode()))
            return _proposal(work, config, ('repair-' + arm, key, request))

    return propose_repair(source, first.raw, Author(), record=original)
