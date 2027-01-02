"""Local first-delivery ledger. The caller owns request construction and dispatch."""

import json
import shutil
import sqlite3
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from subprocess import TimeoutExpired
from typing import Literal

type Request = tuple[str, str, bytes]


class CaptureError(RuntimeError):
    """Capture cannot safely proceed or the evidence is incomplete."""


@dataclass(frozen=True)
class Response:
    """Report exact output even on timeout. Only confirmed non-delivery permits retry."""

    status: Literal['delivered', 'refused', 'nondelivery', 'quota', 'ambiguous']
    raw: bytes = b''
    model: str = ''
    effort: str = ''
    session: str = ''
    tool: bool | None = None
    tokens: int | None = None
    timed_out: bool = False
    exit_code: int | None = None


def _manifest(requests: Iterable[Request]) -> dict[tuple[str, str], str]:
    frozen = {}
    for arm, key, data in requests:
        if not arm or not key or not data or (arm, key) in frozen:
            raise CaptureError('Invalid or duplicate manifest entry')
        frozen[arm, key] = sha256(data).hexdigest()
    if not frozen:
        raise CaptureError('Empty manifest')
    return frozen


def _validate(reply: Response, model: str, effort: str) -> None:
    """Validate only transport evidence. Even malformed content counts as delivered."""
    if reply.tool or (reply.model and reply.model != model) or (reply.effort and reply.effort != effort):
        raise CaptureError('Unexpected provider settings or tool use')
    if reply.status in ('nondelivery', 'quota'):
        if reply.raw or reply.timed_out:
            raise CaptureError('Cannot retry with output or timeout')
    elif reply.status != 'ambiguous' and (
        reply.status not in ('delivered', 'refused')
        or (reply.status == 'delivered' and not reply.raw)
        or not reply.session.strip()
        or reply.tool is not False
        or not reply.model
        or not reply.effort
    ):
        raise CaptureError('Invalid delivery receipt')


def _seal(
    identity: tuple[str, str], digest: str, number: int, started: float, finished: float, receipt: str, raw: bytes
) -> bytes:
    """Detect damaged bytes and receipts moved between inputs or attempts."""
    return sha256(json.dumps([*identity, digest, number, started, finished, receipt]).encode() + raw).digest()


@dataclass(frozen=True)
class Capture:
    """One private SQLite file per generation, shared by both arms.

    The caller retains the frozen requests. Pass the complete wire bytes, including
    any structured generation settings, so a changed contract cannot reuse a reply.
    """

    path: Path
    # Keep the control protocol's 1350 MiB disk reserve unless the pilot sets another floor.
    min_free_bytes: int = 1350 * 1024**2

    @contextmanager
    def _transaction(self, *, readonly: bool = False) -> Iterator[sqlite3.Connection]:
        """Serialize short claim and publication steps. Never lock during dispatch."""
        try:
            uri = self.path.absolute().as_uri() + ('?mode=ro' if readonly else '?mode=rw')
            with closing(sqlite3.connect(uri, uri=True)) as db, db:
                db.execute('PRAGMA synchronous=FULL')
                db.execute('BEGIN' if readonly else 'BEGIN IMMEDIATE')
                yield db
        except sqlite3.Error as exc:
            raise CaptureError('Capture database unavailable or damaged') from exc

    def create(self, requests: Iterable[Request], *, model: str, effort: str) -> None:
        """Freeze both arms once. Never create an empty ledger on restart."""
        frozen = _manifest(requests)
        if not model or not effort:
            raise CaptureError('Missing provider settings')
        try:
            self.path.touch(mode=0o600, exist_ok=False)
        except FileExistsError as exc:
            raise CaptureError('Campaign already exists') from exc
        with self._transaction() as db:
            db.execute('CREATE TABLE campaign(model TEXT, effort TEXT, paused INTEGER)')
            db.execute('INSERT INTO campaign VALUES(?,?,0)', (model, effort))
            db.execute('CREATE TABLE inputs(arm TEXT, key TEXT, digest TEXT, count INTEGER, PRIMARY KEY(arm,key))')
            db.executemany('INSERT INTO inputs VALUES(?,?,?,0)', ((*pair, digest) for pair, digest in frozen.items()))
            db.execute("""CREATE TABLE attempts(arm TEXT, key TEXT, number INTEGER, started REAL, finished REAL,
                       receipt TEXT, raw BLOB, seal BLOB, PRIMARY KEY(arm,key,number))""")

    def resume(self) -> None:
        """Release the campaign quota pause. Keep every per-input claim."""
        with self._transaction() as db:
            db.execute('UPDATE campaign SET paused=0')

    @staticmethod
    def _read(
        db: sqlite3.Connection, pair: tuple[str, str], digest: str | None = None
    ) -> tuple[list[Response | None], float]:
        row = db.execute('SELECT digest,count FROM inputs WHERE arm=? AND key=?', pair).fetchone()
        if not row or (digest is not None and digest != row[0]):
            raise CaptureError('Input does not match manifest')
        rows = db.execute(
            'SELECT number,started,finished,receipt,raw,seal FROM attempts WHERE arm=? AND key=? ORDER BY number', pair
        )
        history: list[Response | None] = []
        finished = 0.0
        for number, started, finished, receipt, raw, seal in rows:
            if number != len(history) + 1:
                raise CaptureError('Missing attempt')
            if finished is None and receipt is None and raw is None and seal is None:
                history.append(None)
            elif (
                not isinstance(finished, float)
                or not isinstance(raw, bytes)
                or not isinstance(receipt, str)
                or seal != _seal(pair, row[0], number, started, finished, receipt, raw)
            ):
                raise CaptureError('Damaged receipt')
            else:
                history.append(Response(raw=raw, **json.loads(receipt)))
        if len(history) != row[1]:
            raise CaptureError('Missing attempt')
        return history, finished or 0.0

    def history(self, arm: str, key: str) -> list[Response | None]:
        """Read all attempts including invalid receipts. None indicates a pending claim."""
        with self._transaction(readonly=True) as db:
            return self._read(db, (arm, key))[0]

    def capture(
        self,
        arm: str,
        key: str,
        request: bytes,
        worker: Callable[[bytes], Response],
        *,
        resume_quota: Response | None = None,
    ) -> Response:
        """Dispatch at most once per call. The worker must never retry internally.

        Pass timeout output in a Response or TimeoutExpired.output (reply bytes only).
        Uncertain delivery cannot authorize another attempt. Process death leaves
        a pending claim that requires external reconciliation.
        """
        pair = arm, key
        digest = sha256(request).hexdigest()
        with self._transaction() as db:
            model, effort, paused = db.execute('SELECT * FROM campaign').fetchone()
            history, finished = self._read(db, pair, digest)
            number = len(history) + 1
            if resume_quota is not None:
                # Release only the audited quota pause, atomically with its retry.
                # A stale invocation cannot clear a later pause or claim another slot.
                if paused != 1 or resume_quota.status != 'quota' or not history or history[-1] != resume_quota:
                    raise CaptureError('Changed quota pause')
                db.execute('UPDATE campaign SET paused=0')
                paused = 0
            last = history[-1] if history else None
            if history:
                if last is None:
                    raise CaptureError('Delivery pending or interrupted')
                _validate(last, model, effort)
                if last.status not in ('nondelivery', 'quota'):
                    return last
            if paused:
                raise CaptureError('Campaign paused for quota')
            if last is not None:
                # Match the control's three attempts and 12 s, 24 s backoff.
                if number > 3:
                    raise CaptureError('Attempt limit reached')
                if last.status == 'nondelivery' and time.time() < finished + 12 * (number - 1):
                    raise CaptureError('Transport backoff active')
            if shutil.disk_usage(self.path).free < self.min_free_bytes:
                raise CaptureError('Insufficient free disk space')
            db.execute('UPDATE inputs SET count=? WHERE arm=? AND key=?', (number, *pair))
            started = time.time()
            db.execute('INSERT INTO attempts(arm,key,number,started) VALUES(?,?,?,?)', (*pair, number, started))

        try:
            reply = worker(request)
        except TimeoutExpired as exc:
            reply = Response('ambiguous', exc.output or b'', timed_out=True)
        except OSError as exc:
            reply = Response('ambiguous', timed_out=isinstance(exc, TimeoutError))

        metadata = asdict(reply)
        raw = metadata.pop('raw')
        receipt = json.dumps(metadata)
        finished = time.time()
        seal = _seal(pair, digest, number, started, finished, receipt, raw)
        with self._transaction() as db:
            changed = db.execute(
                """UPDATE attempts SET finished=?,receipt=?,raw=?,seal=?
                                  WHERE arm=? AND key=? AND number=? AND started=? AND finished IS NULL
                                  AND receipt IS NULL AND raw IS NULL AND seal IS NULL""",
                (finished, receipt, raw, seal, *pair, number, started),
            )
            if changed.rowcount != 1:
                raise CaptureError('Lost delivery claim')
            if reply.status == 'quota':
                db.execute('UPDATE campaign SET paused=1')
        _validate(reply, model, effort)
        return reply

    def sessions(self) -> list[str]:
        """Reserve every sealed session, including failed attempts in a sibling ledger.

        The owning author audits its wire manifest. Other authors only need the
        session IDs and must verify the seals before trusting them.
        """
        sessions = []
        with self._transaction(readonly=True) as db:
            for pair in db.execute('SELECT arm,key FROM inputs UNION SELECT arm,key FROM attempts'):
                history, _ = self._read(db, pair)
                for reply in history:
                    if reply is None:
                        raise CaptureError(f'Delivery pending or interrupted for {pair}')
                    if reply.session:
                        sessions.append(reply.session)
        return sessions

    def reconcile(
        self,
        requests: Iterable[Request],
        *,
        settings: tuple[str, str] | None = None,
        check_transport: bool = True,
        pending: set[tuple[str, str]] | None = None,
        reserved: set[str] | None = None,
    ) -> dict[tuple[str, str], list[Response]]:
        """Verify the whole ledger before resume. A missing reply does not release a claim."""
        frozen = _manifest(requests)
        results = {}
        sessions = set(reserved or ())
        with self._transaction(readonly=True) as db:
            if db.execute('SELECT arm,key FROM attempts EXCEPT SELECT arm,key FROM inputs').fetchone():
                raise CaptureError('Found orphan attempt')
            if {(a, k): d for a, k, d in db.execute('SELECT arm,key,digest FROM inputs')} != frozen:
                raise CaptureError('Campaign manifest mismatch')
            campaign = db.execute('SELECT model,effort FROM campaign').fetchall()
            if len(campaign) != 1 or (settings is not None and campaign[0] != settings):
                raise CaptureError('Unexpected campaign settings')
            model, effort = campaign[0]
            for pair in frozen:
                history, _ = self._read(db, pair)
                checked: list[Response] = []
                for i, reply in enumerate(history):
                    if reply is None:
                        # Only offline admissions can enumerate an unfinished final claim.
                        # Never return a retryable prefix to a dispatcher or a judge.
                        if not check_transport and pending is not None and i == len(history) - 1:
                            pending.add(pair)
                            continue
                        raise CaptureError(f'Delivery pending or interrupted for {pair}')
                    if check_transport:
                        _validate(reply, model, effort)
                    if reply.status not in ('nondelivery', 'quota') and i != len(history) - 1:
                        raise CaptureError('Multiple attempts after possible delivery')
                    if check_transport and reply.session:
                        if reply.session in sessions:
                            raise CaptureError('Duplicate session')
                        sessions.add(reply.session)
                    checked.append(reply)
                results[pair] = checked
        return results

    def audit(
        self, requests: Iterable[Request], *, reserved: set[str] | None = None, settings: tuple[str, str] | None = None
    ) -> dict[tuple[str, str], Response]:
        """Require complete first deliveries, including refusals, with unique sessions."""
        results = {}
        for pair, history in self.reconcile(requests, reserved=reserved, settings=settings).items():
            if not history or history[-1].status not in ('delivered', 'refused'):
                raise CaptureError(f'Incomplete capture for {pair}')
            results[pair] = history[-1]
        return results
