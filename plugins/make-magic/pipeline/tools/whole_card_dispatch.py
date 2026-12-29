"""Explicit live delivery. Verify every frozen request and receipt before dispatch or resume."""

import os
from collections import Counter
from collections.abc import Callable, Iterable
from hashlib import file_digest
from pathlib import Path
from tempfile import gettempdir

from pipeline.transforms.strategy.structured_author import CodexAuthor
from tools.codex_receipt import _SESSION, identify_cli, ready, request_receipt
from tools.mechanical_capture import Capture, CaptureError, Request, Response
from tools.verify_mechanics import study_object
from tools.whole_card_inventory import RESERVE, record, require_storage
from tools.whole_card_requests import (
    IN_FLIGHT,
    Bundle,
    Protocol,
    Sources,
    approved_author,
    approved_pair,
    freeze,
    read_plan,
    schedule,
)

_REVIEW = 'MAKE_MAGIC_REVIEWED_CAPTURE_SHA256'


def require_probe(work: Path, config: Protocol, candidate: Bundle) -> None:
    """Verify the completed trial without running the candidate compiler in the control reader."""
    provider = work / 'provider'
    for name in ('probe.json', 'contract.json', 'provider/started', 'provider/cli.json', 'provider/capture.db'):
        if not (work / name).is_file():
            raise CaptureError(f'Missing campaign evidence {name}')
    files = [work / name for name in ('started', 'cli.json', 'capture.db')]
    if any(path.exists() for path in files):
        if not all(path.is_file() for path in files):
            raise CaptureError('Missing campaign ledger or executable pin')
        if (work / 'cli.json').read_bytes() != (provider / 'cli.json').read_bytes():
            raise CaptureError('Changed campaign executable')
    stamp = study_object((work / 'contract.json').read_bytes())
    probe = study_object((work / 'probe.json').read_bytes())
    history = Capture(provider / 'capture.db').history('provider', 'smoke')
    reply = history[-1] if history else None
    if (
        stamp.get('wheel') is not True
        or (stamp.get('contract'), stamp.get('extraction'), stamp.get('derivation'))
        != (candidate.contract, candidate.extraction, candidate.derivation)
        or probe.get('schema') != candidate.contract
        or probe.get('delivered') != 1
        or probe.get('remaining') != 0
        or not probe.get('retained')
        or not reply
        or reply.tokens != probe.get('tokens')
        or not ready(reply, model=config.model, effort=config.effort, seen=set())
    ):
        raise CaptureError('Unverified campaign probe')


def verified_plan(work: Path, data: Sources, config: Protocol, evidence: Path | None) -> tuple[Bundle, Bundle]:
    """A paired campaign needs external approval on every read, including repair."""
    if evidence is None:
        return read_plan(work, data, config)
    pair = approved_pair(evidence, work)
    if study_object((work / 'paired.json').read_bytes()) != pair or study_object(
        (work / 'campaign.json').read_bytes()
    ) != {'sha256': pair['study']['sha256']}:
        raise ValueError('Changed study checkpoint')
    control, protocol, _ = approved_author(evidence, pair, data)
    if protocol != config:
        raise ValueError('Changed campaign protocol')
    base, candidate = read_plan(work, data, config, control=control)
    require_probe(work, config, candidate)
    return base, candidate


def execute(
    root: Path, data: Sources, base: Bundle, config: Protocol, *, limit: int | None = None, evidence: Path | None = None
) -> dict[str, int]:
    """Resume the paired schedule. A limit bounds new calls, never historical checks.

    After inspecting a stopped run, supply its exact capture.db SHA-256 in
    MAKE_MAGIC_REVIEWED_CAPTURE_SHA256. Review again after any ledger change.
    Remaining includes interrupted slots. Only untouched slots may proceed under review.
    """
    if limit is not None and limit < 1:
        raise ValueError('limit must be positive')
    if not (root / 'requests.json').is_file():
        raise CaptureError('Dry run required before capture')
    approved, candidate = verified_plan(root, data, config, evidence)
    if base != approved or candidate != freeze(data):
        raise ValueError('changed control or candidate installation')
    return _dispatch(root, config, lambda: schedule(data, approved, candidate, config), limit)


def other_sessions(work: Path, storage: Path, *, strict: bool = False) -> set[str]:
    """Read all other ledgers in this campaign, even if a proposal failed."""
    sessions = set()
    repairs = work / 'repairs'
    siblings = [work, work / 'provider']
    if repairs.exists():
        siblings.extend(path for path in repairs.iterdir() if path.is_dir())
    for directory in siblings:
        if directory == storage:
            continue
        ledger = Capture(directory / 'capture.db')
        # Losing a sibling directory must never release a reserved session.
        expected = directory == work / 'provider' and (work / 'probe.json').exists()
        if expected or ledger.path.exists() or (directory / 'started').exists() or directory.parent == repairs:
            for session in ledger.sessions():
                if strict and session in sessions:
                    raise CaptureError('Duplicate session')
                sessions.add(session)
    return sessions


def _interrupted(reply: Response, config: Protocol) -> bool:
    """Only bound, tool-free failures can close a slot without a verified delivery."""
    if (
        reply.model != config.model
        or reply.effort != config.effort
        or reply.tool is not False
        or not isinstance(reply.session, str)
        or not _SESSION.fullmatch(reply.session)
    ):
        return False
    timeout = reply.timed_out is True and reply.exit_code is None
    exited = reply.timed_out is False and type(reply.exit_code) is int
    if reply.status == 'ambiguous':
        return not reply.raw and reply.tokens is None and (timeout or (exited and reply.exit_code != 0))
    if type(reply.tokens) is not int or not 0 <= reply.tokens < 10**18:
        return False
    if reply.status == 'refused':
        return not reply.raw and exited and reply.exit_code == 0
    return reply.status == 'delivered' and bool(reply.raw) and timeout


def _dispatch(
    root: Path,
    config: Protocol,
    requests: Callable[[], Iterable[Request]],
    limit: int | None,
    *,
    campaign: Path | None = None,
) -> dict[str, int]:
    require_storage(root, IN_FLIGHT)
    binary = identify_cli()
    ledger = Capture(root / 'capture.db', min_free_bytes=RESERVE + IN_FLIGHT)
    # A review applies only to the main paired history. Never inherit it for probes or repairs.
    review = os.getenv(_REVIEW) if campaign is None else None
    if review is not None and (not ledger.path.is_file() or not (root / 'started').is_file()):
        raise CaptureError('Review requires an existing capture')
    if ledger.path.exists() and not (root / 'cli.json').is_file():
        raise CaptureError('Missing executable pin')
    record(root / 'cli.json', binary)
    started = root / 'started'
    if ledger.path.exists() != started.exists():
        raise CaptureError('Interrupted initialization or missing ledger')
    if not ledger.path.exists():
        started.touch(exist_ok=False)
        ledger.create(requests(), model=config.model, effort=config.effort)
    work = campaign or root
    seen = other_sessions(work, root, strict=True)
    settings = (config.model, config.effort)
    if review is None:
        prior = ledger.reconcile(requests(), settings=settings, reserved=seen)
    else:
        # Hold a read lock through both checks. A main-file digest cannot cover a separate WAL.
        with ledger.path.open('rb') as stream, ledger._transaction(readonly=True) as db:
            if db.execute('SELECT paused FROM campaign').fetchall() != [(0,)]:
                raise CaptureError('Paused or invalid campaign')
            if (
                db.execute('PRAGMA journal_mode').fetchone() != ('delete',)
                or file_digest(stream, 'sha256').hexdigest() != review
            ):
                raise CaptureError('Unverified or changed capture review')
            prior = ledger.reconcile(requests(), settings=settings, reserved=seen)
    author = CodexAuthor(
        model=config.model, effort=config.effort, timeout=config.timeout, executable=binary['executable']
    )
    delivered: dict[tuple[str, str], int] = {}

    def accept(pair: tuple[str, str], reply: Response) -> None:
        if not ready(reply, model=config.model, effort=config.effort, seen=seen):
            message = f'Unverified first delivery for {pair}'
            if campaign is None and reply.session not in seen and _interrupted(reply, config):
                message += f'. Audit all attempts before resuming with the reviewed capture.db digest in {_REVIEW}'
            raise CaptureError(message)
        seen.add(reply.session)
        delivered[pair] = reply.tokens or 0

    def send(wire: bytes) -> Response:
        _, schema, source = wire.split(b'\0', 2)
        prompt = source.decode()
        return request_receipt(author, prompt, study_object(schema))

    interrupted = set()
    for pair, history in prior.items():
        if review is not None and history and history[-1].status in ('quota', 'nondelivery'):
            raise CaptureError(f'Review cannot authorize retry for {pair}')
        for reply in history:
            if reply.status in ('quota', 'nondelivery'):
                if reply.session:
                    seen.add(reply.session)
            elif review is not None and _interrupted(reply, config):
                # Strict reconciliation permits this outcome only at the end of a history.
                interrupted.add(pair)
                seen.add(reply.session)
            else:
                accept(pair, reply)
    if review is not None and not interrupted:
        raise CaptureError('No interrupted capture to review')
    calls = 0
    for arm, key, wire in requests():
        if (arm, key) in delivered or (arm, key) in interrupted:
            continue
        if (root / 'PAUSE').exists() or calls == limit:
            break
        require_storage(Path(gettempdir()), IN_FLIGHT)
        reply = ledger.capture(arm, key, wire, send)
        accept((arm, key), reply)
        if interrupted:
            prior[arm, key].append(reply)
        calls += 1
    result = {'delivered': len(delivered), 'tokens': sum(delivered.values()), 'remaining': len(prior) - len(delivered)}
    if interrupted:
        # Recheck every claim. A reviewed interruption is still a missing delivery.
        if ledger.reconcile(requests(), settings=settings, reserved=other_sessions(work, root, strict=True)) != prior:
            raise CaptureError('Changed capture during reviewed dispatch')
        result.update(interrupted=len(interrupted), untouched=result['remaining'] - len(interrupted))
    elif len(delivered) == len(prior):
        ledger.audit(requests(), reserved=other_sessions(work, root))
    return result


def report(root: Path, data: Sources, config: Protocol, *, arm: str, evidence: Path | None = None) -> dict:
    """Replay one author's sealed receipts in its matching installation. Never send a request."""
    from tools.whole_card_admission_slots import read_slots

    slots = read_slots(root, data, config, arm=arm, evidence=evidence)
    rows = [
        dict(arm=name, key=key, attempts=len(slot.history), **slot.admission.model_dump(mode='json'))
        for (name, key), slot in slots.items()
    ]
    return {'counts': dict(Counter(row['status'] for row in rows)), 'rows': rows}


def probe(root: Path, data: dict, config: Protocol) -> dict:
    """Send one ordinary, disjoint full card. A valid envelope alone is insufficient."""

    cards = {'smoke': data}
    bundle = freeze(cards)
    if not bundle.prompts:
        raise ValueError('provider probe requires an authored card')
    _, key, wire = next(schedule(cards, bundle, bundle, config))
    slot = ('provider', key, wire)
    storage = root / 'provider'
    storage.mkdir(mode=0o700, exist_ok=True)
    result = _dispatch(storage, config, lambda: (slot,), 1, campaign=root)
    if result['remaining']:
        raise CaptureError('provider probe paused')
    return audit_probe(root, data, config)


def audit_probe(root: Path, data: dict, config: Protocol) -> dict:
    from tools.whole_card_admission import assess

    cards = {'smoke': data}
    bundle = freeze(cards)
    _, key, wire = next(schedule(cards, bundle, bundle, config))
    slot = ('provider', key, wire)
    storage = root / 'provider'
    reply = Capture(storage / 'capture.db').audit(
        [slot], reserved=other_sessions(root, storage), settings=(config.model, config.effort)
    )[('provider', key)]
    result = {'delivered': 1, 'tokens': reply.tokens, 'remaining': 0}
    evidence = assess(data, reply, model=config.model, effort=config.effort, seen=set())
    if evidence.status != 'admitted' or not evidence.retained:
        raise CaptureError(f'No clean graph witness ({evidence.status})')
    return {**result, 'retained': len(evidence.retained), 'schema': bundle.contract, 'prompt': bundle.hashes[key]}
