"""Private first-delivery evidence for the judge and the redacted admissions report."""

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from tools import whole_card_dispatch as dispatch
from tools.codex_receipt import ready
from tools.mechanical_capture import Capture, Response
from tools.whole_card_admission import Admission, assess
from tools.whole_card_requests import Protocol, Sources, schedule


@dataclass(frozen=True)
class Slot:
    """Keep the admission and exact sealed responses together. History can contain private text."""

    admission: Admission
    history: tuple[Response, ...] = field(repr=False)

    @property
    def delivery(self) -> Response | None:
        """Return transport-verified bytes even for a rejected document. Check admission before use."""
        if (
            self.history
            and self.history[-1].status == 'delivered'
            and self.admission.status not in ('invalid-transport', 'interrupted', 'unverified-session')
        ):
            return self.history[-1]
        return None


def read_slots(
    root: Path, data: Sources, config: Protocol, *, arm: str, evidence: Path | None = None
) -> dict[tuple[str, str], Slot]:
    """Read one installed arm by (arm-repeat, source key), including native and unattempted slots.

    Reconcile both arms in one snapshot. Repeats can share a request digest. A failed
    attempt still owns its session even if a later attempt produced a valid delivery.
    """
    baseline, candidate = dispatch.verified_plan(root, data, config, evidence)
    if {'baseline': baseline, 'candidate': candidate}.get(arm) != dispatch.freeze(data):
        raise ValueError('run admissions in the matching author installation')
    pending: set[tuple[str, str]] = set()
    history = Capture(root / 'capture.db').reconcile(
        schedule(data, baseline, candidate, config),
        settings=(config.model, config.effort),
        check_transport=False,
        pending=pending,
    )
    sessions = Counter(dispatch.other_sessions(root, root))
    sessions.update(reply.session for attempts in history.values() for reply in attempts if reply.session)
    slots = {}
    for repeat in range(1, config.repeats + 1):
        for key, source in data.items():
            pair = f'{arm}-{repeat}', key
            attempts = tuple(history[pair]) if source['lines'] else ()
            reply = attempts[-1] if attempts else None
            if pair in pending:
                admission = Admission(status='interrupted')
            elif any(sessions[attempt.session] > 1 for attempt in attempts):
                admission = Admission(status='invalid-transport')
            elif pending and reply and ready(reply, model=config.model, effort=config.effort, seen=set()):
                # An unsealed attempt could own this session. Keep the bytes private until resolved.
                admission = Admission(status='unverified-session')
            else:
                admission = assess(source, reply, model=config.model, effort=config.effort, seen=set())
            slots[pair] = Slot(admission, attempts)
    return slots
