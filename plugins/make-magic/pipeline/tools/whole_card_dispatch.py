"""Explicit live delivery. Verify every frozen request and receipt before dispatch or resume."""

from collections.abc import Callable, Iterable
from pathlib import Path
from tempfile import gettempdir

from pipeline.transforms.strategy.structured_author import CodexAuthor
from tools.codex_receipt import identify_cli, ready, request_receipt
from tools.mechanical_capture import Capture, CaptureError, Request, Response
from tools.verify_mechanics import study_object
from tools.whole_card_inventory import RESERVE, record, require_storage
from tools.whole_card_requests import (
    IN_FLIGHT,
    Bundle,
    Protocol,
    Sources,
    freeze,
    load_bundle,
    prepare,
    request_plan,
    schedule,
)


def execute(root: Path, data: Sources, base: Bundle, config: Protocol, *, limit: int | None = None) -> dict[str, int]:
    """Resume the complete paired schedule. A limit bounds new calls, never historical checks."""
    if limit is not None and limit < 1:
        raise ValueError('limit must be positive')
    path = root / 'requests.json'
    if not path.is_file():
        raise CaptureError('Dry run required before capture')
    frozen = study_object(path.read_bytes())
    for digest in frozen['bundles'].values():
        if not (root / (digest + '.json.gz')).is_file():
            raise CaptureError('Lost frozen request bundle')
    plan = prepare(root, data, base, config)
    digest = plan['bundles']['candidate']
    candidate = load_bundle(root / (digest + '.json.gz'), digest)
    return _dispatch(root, config, lambda: schedule(data, base, candidate, config), limit)


def _dispatch(
    root: Path, config: Protocol, requests: Callable[[], Iterable[Request]], limit: int | None
) -> dict[str, int]:
    require_storage(root, IN_FLIGHT)
    binary = identify_cli()
    ledger = Capture(root / 'capture.db', min_free_bytes=RESERVE + IN_FLIGHT)
    if ledger.path.exists() and not (root / 'cli.json').is_file():
        raise CaptureError('Missing executable pin')
    record(root / 'cli.json', binary)
    started = root / 'started'
    if ledger.path.exists() != started.exists():
        raise CaptureError('Interrupted initialization or missing ledger')
    if not ledger.path.exists():
        started.touch(exist_ok=False)
        ledger.create(requests(), model=config.model, effort=config.effort)
    prior = ledger.reconcile(requests(), settings=(config.model, config.effort))
    author = CodexAuthor(
        model=config.model, effort=config.effort, timeout=config.timeout, executable=binary['executable']
    )
    seen: set[str] = set()
    delivered: dict[tuple[str, str], int] = {}

    def accept(pair: tuple[str, str], reply: Response) -> None:
        if not ready(reply, model=config.model, effort=config.effort, seen=seen):
            raise CaptureError(f'Unverified first delivery for {pair}')
        seen.add(reply.session)
        delivered[pair] = reply.tokens or 0

    def send(wire: bytes) -> Response:
        _, schema, source = wire.split(b'\0', 2)
        prompt = source.decode()
        return request_receipt(author, prompt, study_object(schema))

    for pair, history in prior.items():
        for reply in history:
            if reply.status in ('quota', 'nondelivery'):
                if reply.session:
                    seen.add(reply.session)
            else:
                accept(pair, reply)
    calls = 0
    for arm, key, wire in requests():
        if (arm, key) in delivered:
            continue
        if (root / 'PAUSE').exists() or calls == limit:
            break
        require_storage(Path(gettempdir()), IN_FLIGHT)
        reply = ledger.capture(arm, key, wire, send)
        accept((arm, key), reply)
        calls += 1
    if len(delivered) == len(prior):
        ledger.audit(requests())
    return {'delivered': len(delivered), 'tokens': sum(delivered.values()), 'remaining': len(prior) - len(delivered)}


def report(root: Path, data: Sources, config: Protocol, *, arm: str) -> dict:
    """Replay one author's sealed receipts in its matching installation. Never send a request."""
    from collections import Counter

    from tools.whole_card_admission import assess

    manifest = study_object((root / 'requests.json').read_bytes())
    bundles = {k: load_bundle(root / (v + '.json.gz'), v) for k, v in manifest['bundles'].items()}
    if arm not in ('baseline', 'candidate') or bundles[arm] != freeze(data):
        raise ValueError('run admissions in the matching author installation')
    expected = request_plan(data, bundles['baseline'], bundles['candidate'], config)
    if {**expected, 'bundles': manifest['bundles']} != manifest:
        raise ValueError('changed delivery manifest')
    ledger = Capture(root / 'capture.db')
    history = ledger.reconcile(
        schedule(data, bundles['baseline'], bundles['candidate'], config),
        settings=(config.model, config.effort),
        check_transport=False,
    )
    rows = []
    seen: set[str] = set()
    for repeat in range(config.repeats):
        name = f'{arm}-{repeat + 1}'
        for key, source in data.items():
            attempts = history.get((name, key), [])
            reply = attempts[-1] if attempts else None
            disposition = assess(source, reply, model=config.model, effort=config.effort, seen=seen)
            if reply and reply.session:
                seen.add(reply.session)
            rows.append(dict(arm=name, key=key, attempts=len(attempts), **disposition.model_dump(mode='json')))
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
    result = _dispatch(storage, config, lambda: (slot,), 1)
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
    reply = Capture(storage / 'capture.db').audit([slot])[('provider', key)]
    result = {'delivered': 1, 'tokens': reply.tokens, 'remaining': 0}
    evidence = assess(data, reply, model=config.model, effort=config.effort, seen=set())
    if evidence.status != 'admitted' or not evidence.retained:
        raise CaptureError(f'No clean graph witness ({evidence.status})')
    return {**result, 'retained': len(evidence.retained), 'schema': bundle.contract, 'prompt': bundle.hashes[key]}
