"""Explicit live delivery. Verify every frozen request and receipt before dispatch or resume."""

import os
from collections import Counter
from collections.abc import Callable, Iterable
from hashlib import file_digest, sha256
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
    Cohorts,
    Protocol,
    Sources,
    approved_author,
    approved_pair,
    cohorts,
    freeze,
    read_plan,
    schedule,
)

_REVIEW = 'MAKE_MAGIC_REVIEWED_CAPTURE_SHA256'


def _receipt(reply: Response) -> str:
    """Bind the exact session and first bytes without publishing either."""
    return sha256(reply.session.encode() + b'\0' + reply.raw).hexdigest()


def require_probe(work: Path, config: Protocol, candidate: Bundle, *, legacy_card: dict | None = None) -> None:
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
        # Historical reports lack this field. Live capture compares the full fresh audit.
        or ('receipt' in probe and probe['receipt'] != _receipt(reply))
    ):
        raise CaptureError('Unverified campaign probe')
    if legacy_card is not None:
        # No qualification digest exists for this study. The control reader can
        # authenticate a receipt, but older reports require the original prompt.
        smoke = freeze({'smoke': legacy_card})
        if 'receipt' not in probe or smoke.contract == candidate.contract:
            if not smoke.prompts or probe.get('prompt') != smoke.hashes['smoke']:
                raise CaptureError('Cannot verify historical probe prompt in this installation')
            wire = b'\0'.join(
                (config.model_dump_json().encode(), candidate.schema_text.encode(), smoke.prompts['smoke'].encode())
            )
            Capture(provider / 'capture.db').audit(
                [('provider', 'smoke', wire)], settings=(config.model, config.effort)
            )


def verified_plan(work: Path, data: Sources, config: Protocol, evidence: Path | None) -> tuple[Bundle, Bundle]:
    """A paired campaign needs external approval on every read, including repair."""
    if evidence is None:
        return read_plan(work, data, config)
    pair = approved_pair(evidence, work)
    if study_object((work / 'paired.json').read_bytes()) != pair or study_object(
        (work / 'campaign.json').read_bytes()
    ) != {'sha256': pair['study']['sha256']}:
        raise ValueError('Changed study checkpoint')
    control, protocol, card = approved_author(evidence, pair, data)
    if protocol != config:
        raise ValueError('Changed campaign protocol')
    base, candidate = read_plan(work, data, config, control=control)
    if plan := cohorts(evidence, pair, data):
        plan.candidate.check(candidate, 'candidate')
        require_probe(work / 'baseline', config, base)
        require_qualification(work)
    require_probe(work, config, candidate, legacy_card=None if plan else card)
    return base, candidate


def execute(
    root: Path,
    data: Sources,
    base: Bundle,
    config: Protocol,
    *,
    limit: int | None = None,
    evidence: Path | None = None,
    cohort: str = 'development',
    resume_quota: bool = False,
) -> dict[str, int]:
    """Resume the paired schedule. A limit bounds new calls, never historical checks.

    After inspecting a stopped run, supply its exact capture.db SHA-256 in
    MAKE_MAGIC_REVIEWED_CAPTURE_SHA256. Review again after any ledger change.
    Remaining includes interrupted slots. Only untouched slots may proceed under review.
    """
    if evidence is not None and (type(limit) is not int or not 1 <= limit <= 4):
        raise ValueError('Paired capture requires a limit of one to four new slots')
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError('limit must be positive')
    if not (root / 'requests.json').is_file():
        raise CaptureError('Dry run required before capture')
    approved, candidate = verified_plan(root, data, config, evidence)
    if base != approved or candidate != freeze(data):
        raise ValueError('changed control or candidate installation')
    plan = cohorts(evidence, approved_pair(evidence, root), data) if evidence is not None else None
    subjects = None
    if plan is None:
        if cohort != 'development':
            raise ValueError('Unregistered cohort')
    else:
        if cohort == 'pressure':
            subjects = set(plan.pressure)
        elif cohort == 'gold':
            assert evidence is not None
            require_clearance(root, plan, evidence, config)
        else:
            raise ValueError('Expected a registered cohort')
    return _dispatch(
        root,
        config,
        lambda: schedule(data, approved, candidate, config),
        limit,
        subjects=subjects,
        resume_quota=resume_quota,
    )


def other_sessions(work: Path, storage: Path, *, strict: bool = False) -> set[str]:
    """Read all other ledgers in this campaign, even if a proposal failed."""
    sessions = set()
    repairs = work / 'repairs'
    siblings = [work, work / 'provider', work / 'baseline' / 'provider']
    claims = work / 'repair-claims'
    if claims.exists() and any(not (repairs / claim.name).is_dir() for claim in claims.iterdir()):
        raise CaptureError('Missing claimed repair directory')
    if repairs.exists():
        siblings.extend(path for path in repairs.iterdir() if path.is_dir())
    for directory in siblings:
        if directory == storage:
            continue
        ledger = Capture(directory / 'capture.db')
        # Losing a sibling directory must never release a reserved session.
        expected = directory.name == 'provider' and (directory.parent / 'probe.json').exists()
        if expected or ledger.path.exists() or (directory / 'started').exists() or directory.parent == repairs:
            for session in ledger.sessions():
                if strict and session in sessions:
                    raise CaptureError('Duplicate session')
                sessions.add(session)
    return sessions


def _interrupted(reply: Response, config: Protocol) -> bool:
    """Review can retire an empty transport interruption, never retry it."""
    # run() can fail after launch. Even without a session this consumes its slot.
    if reply == Response('ambiguous') and reply.timed_out is False:
        return True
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
    subjects: set[str] | None = None,
    resume_quota: bool = False,
) -> dict[str, int]:
    require_storage(root, IN_FLIGHT)
    binary = identify_cli()
    ledger = Capture(root / 'capture.db', min_free_bytes=RESERVE + IN_FLIGHT)
    # A review applies only to the main paired history. Never inherit it for probes or repairs.
    review = os.getenv(_REVIEW) if campaign is None else None
    if resume_quota and (review is not None or not ledger.path.is_file()):
        raise CaptureError('Quota resume requires an existing campaign without interruption review')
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
            if reply.status == 'quota':
                raise CaptureError(f'Campaign paused for quota at {pair}')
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
                if reply.session:
                    seen.add(reply.session)
            else:
                accept(pair, reply)
    if review is not None and not interrupted:
        raise CaptureError('No interrupted capture to review')
    # Audit the entire ledger first. A smaller dispatch cohort must not
    # release prior sessions or create a second first attempt.
    selected = {pair for pair in prior if subjects is None or pair[1] in subjects}
    if subjects is not None and (not subjects or subjects != {k for _, k in selected}):
        raise ValueError('Expected a nonempty, registered cohort of authored cards')
    if subjects is not None and any(history for pair, history in prior.items() if pair not in selected):
        raise CaptureError('A delivery outside the pressure cohort has already started')
    calls = 0
    for arm, key, wire in requests():
        if (arm, key) not in selected or (arm, key) in delivered or (arm, key) in interrupted:
            continue
        if (work / 'PAUSE').exists() or (root / 'PAUSE').exists() or calls == limit:
            break
        require_storage(Path(gettempdir()), IN_FLIGHT)
        quota = None
        if resume_quota and calls == 0:
            history = prior[arm, key]
            if not history or history[-1].status != 'quota':
                raise CaptureError('No quota refusal for the next request')
            quota = history[-1]
            if (
                quota.model != config.model
                or quota.effort != config.effort
                or not isinstance(quota.session, str)
                or not _SESSION.fullmatch(quota.session)
                or quota.timed_out is not False
                or quota.tool is not False
                or quota.tokens is not None
                or type(quota.exit_code) is not int
                or quota.exit_code != 1
            ):
                raise CaptureError('Unverified quota refusal')
        reply = ledger.capture(arm, key, wire, send, resume_quota=quota)
        accept((arm, key), reply)
        if interrupted:
            prior[arm, key].append(reply)
        calls += 1
    sent = selected.intersection(delivered)
    result = {'delivered': len(sent), 'tokens': sum(delivered[k] for k in sent), 'remaining': len(selected - sent)}
    if interrupted:
        # Recheck every claim. A reviewed interruption is still a missing delivery.
        if ledger.reconcile(requests(), settings=settings, reserved=other_sessions(work, root, strict=True)) != prior:
            raise CaptureError('Changed capture during reviewed dispatch')
        blocked = selected & interrupted
        result.update(interrupted=len(blocked), untouched=result['remaining'] - len(blocked))
    elif len(delivered) == len(prior):
        ledger.audit(requests(), reserved=other_sessions(work, root))
    return result


def report(root: Path, data: Sources, config: Protocol, *, arm: str, evidence: Path | None = None) -> dict:
    """Replay one author's sealed receipts in its matching installation. Never send a request."""
    from tools.whole_card_admission_slots import read_slots

    slots = read_slots(root, data, config, arm=arm, evidence=evidence)
    rows = [
        dict(
            arm=name,
            key=key,
            attempts=len(slot.history) + int(slot.admission.status == 'interrupted'),
            **slot.admission.model_dump(mode='json'),
        )
        for (name, key), slot in slots.items()
    ]
    return {'counts': dict(Counter(row['status'] for row in rows)), 'rows': rows}


def probe(
    root: Path, data: dict, config: Protocol, *, campaign: Path | None = None, resume_quota: bool = False
) -> dict:
    """Send one ordinary, disjoint full card. A valid envelope alone is insufficient."""

    cards = {'smoke': data}
    bundle = freeze(cards)
    if not bundle.prompts:
        raise ValueError('provider probe requires an authored card')
    _, key, wire = next(schedule(cards, bundle, bundle, config))
    slot = ('provider', key, wire)
    storage = root / 'provider'
    storage.mkdir(mode=0o700, exist_ok=True)
    result = _dispatch(storage, config, lambda: (slot,), 1, campaign=campaign or root, resume_quota=resume_quota)
    if result['remaining']:
        raise CaptureError('provider probe paused')
    return audit_probe(root, data, config, campaign=campaign)


def audit_probe(root: Path, data: dict, config: Protocol, *, campaign: Path | None = None) -> dict:
    from tools.whole_card_admission import assess

    cards = {'smoke': data}
    bundle = freeze(cards)
    _, key, wire = next(schedule(cards, bundle, bundle, config))
    slot = ('provider', key, wire)
    storage = root / 'provider'
    reply = Capture(storage / 'capture.db').audit(
        [slot], reserved=other_sessions(campaign or root, storage, strict=True), settings=(config.model, config.effort)
    )[('provider', key)]
    result = {'delivered': 1, 'tokens': reply.tokens, 'remaining': 0}
    evidence = assess(data, reply, model=config.model, effort=config.effort, seen=set())
    if evidence.status != 'admitted' or not evidence.retained:
        raise CaptureError(f'No clean graph witness ({evidence.status})')
    return {
        **result,
        'retained': len(evidence.retained),
        'schema': bundle.contract,
        'prompt': bundle.hashes[key],
        'receipt': _receipt(reply),
    }


def qualification(work: Path) -> dict[str, str]:
    """Both installed probes, including failed attempts, precede the first campaign slot."""
    hashes = {}
    for folder in (work / 'baseline', work):
        for name in ('probe.json', 'contract.json', 'probe-input.json', 'provider/cli.json', 'provider/capture.db'):
            path = folder / name
            if not path.is_file():
                raise CaptureError(f'Missing provider proof {path.relative_to(work)}')
            with path.open('rb') as source:
                hashes[str(path.relative_to(work))] = file_digest(source, 'sha256').hexdigest()
    for name in ('requests.json', 'paired.json', 'scoring.json'):
        path = work / name
        hashes[name] = sha256(path.read_bytes()).hexdigest()
    if (work / 'provider/cli.json').read_bytes() != (work / 'baseline/provider/cli.json').read_bytes():
        raise CaptureError('Different provider installations')
    other_sessions(work, work, strict=True)
    return hashes


def require_qualification(work: Path) -> None:
    from tools.whole_card_inventory import sealed

    pin = os.environ.get('MAKE_MAGIC_QUALIFIED_SHA256')
    if not pin or qualification(work) != sealed(work, {'path': 'qualification.json', 'sha256': pin}):
        raise CaptureError('Missing or changed provider qualification')


def require_clearance(work: Path, plan: Cohorts, evidence: Path, config: Protocol) -> None:
    """The independent pressure decision binds all four slots, even withheld ones."""
    from tools.whole_card_inventory import sealed

    pin = os.environ.get('MAKE_MAGIC_CLEARANCE_SHA256')
    if not pin:
        raise CaptureError('Missing reviewed pressure decision')
    decision = sealed(work, {'path': 'clearance.json', 'sha256': pin})
    if decision.get('proceed') is not True or not decision.get('reviewer') or decision.get('losses') != []:
        raise CaptureError('No clearance after pressure review')
    if decision.get('qualification') != os.environ.get('MAKE_MAGIC_QUALIFIED_SHA256'):
        raise CaptureError('Pressure review belongs to a different study')
    judged = work / 'judged-pressure.json'
    if not judged.is_file() or decision.get('judged') != sha256(judged.read_bytes()).hexdigest():
        raise CaptureError('Missing or changed pressure judgments')
    report = study_object(judged.read_bytes())
    if (
        report.get('rubric') != study_object((work / 'scoring.json').read_bytes())['sha256']
        or report.get('judgments') != sha256((work / 'judgments-pressure.json').read_bytes()).hexdigest()
        or set(report.get('scores', {})) != {'graph', 'extraction'}
    ):
        raise CaptureError('Pressure judgments do not match the registered study')
    if decision.get('slots') != slot_history(work, plan.pressure):
        raise CaptureError('Changed pressure evidence')

    from tools.whole_card_judgment import recheck_pressure

    recheck_pressure(work, evidence, config, plan, report, decision.get('dispositions', {}))


def slot_history(work: Path, keys: list[str]) -> dict[str, dict[str, str]]:
    ledger = Capture(work / 'capture.db')
    result: dict[str, dict[str, str]] = {}
    for arm in ('baseline-1', 'candidate-1', 'baseline-2', 'candidate-2'):
        result[arm] = {}
        for key in keys:
            attempts = ledger.history(arm, key)
            if not attempts or not (reply := attempts[-1]) or reply.status in ('quota', 'nondelivery'):
                raise CaptureError('Incomplete pressure slot')
            result[arm][key] = _receipt(reply)
    return result
