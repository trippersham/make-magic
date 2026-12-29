"""Review frozen behaviors against exact first deliveries, independent of admission.

The rubric and per-layer observations come from separately reviewed evidence.
Never manufacture a proof (including an absence) from acceptance or wire shape.
"""

from hashlib import sha256
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from tools.codex_receipt import ready
from tools.mechanical_capture import Capture
from tools.whole_card_dispatch import other_sessions, verified_plan
from tools.whole_card_grading import Check, Label, Layer, Observations, Report, compare, grade
from tools.whole_card_inventory import Panel, record, sealed
from tools.whole_card_requests import Protocol, schedule

type Digest = Annotated[str, Field(pattern='^[0-9a-f]{64}$')]


class _Record(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid')


class Probe(Check):
    questions: list[Label] = Field(min_length=1)
    test: Label


class Rubric(_Record):
    """Several original statements can support a single independently tested behavior."""

    checks: list[Probe] = Field(min_length=1)
    context: dict[Label, Label]

    def verify(self, index: Report) -> None:
        links = set()
        ids = set()
        witnesses = set()
        for c in self.checks:
            if c.id in ids or (c.source, c.witness) in witnesses:
                raise ValueError('Repeated check or witness')
            if len(set(c.questions)) != len(c.questions) or any(
                q not in index or index[q]['key'] != c.source for q in c.questions
            ):
                raise ValueError('Missing or crossed question')
            ids.add(c.id)
            witnesses.add((c.source, c.witness))
            links.update(c.questions)
        if links.intersection(self.context) or links.union(self.context) != set(index):
            raise ValueError('Every question must map to behavior or have one reviewed context disposition')
        if {c.source for c in self.checks} != {q['key'] for q in index.values()}:
            raise ValueError('A source has no material checks')


class Registration(_Record):
    version: Literal['judgment-plan-v1']
    campaign: Digest
    references: Digest
    requests: Digest
    scorer: Digest
    extraction: Rubric
    graph: Rubric


class Review(_Record):
    receipts: dict[Label, Digest]
    reviewer: Label
    observations: Observations
    extras_checked: list[Label]


def score(book: Rubric, layer: Layer, subjects: list[str], receipts: dict[str, str], packet: Report) -> Report:
    """Check identity against the entire arm before narrowing to a comparison cohort."""
    review = Review.model_validate(packet)
    actual = review.observations
    if review.receipts != receipts or set(actual.delivered) != set(receipts):
        raise ValueError('Review and first delivery receipts differ')
    checked = set(review.extras_checked)
    if len(checked) != len(review.extras_checked) or not checked <= receipts.keys():
        raise ValueError('Invalid extras review')
    if any(
        not item.detail or not item.detail.strip() or item.detail.strip() == item.proof for item in actual.observations
    ):
        raise ValueError('Each observation must identify supporting evidence or explain the unresolved proof')

    eligible = set(subjects)
    reference = {
        'version': 'expectations-v1',
        'layer': layer,
        'subjects': subjects,
        'checks': [c.model_dump(exclude={'questions', 'test'}) for c in book.checks if c.source in eligible],
    }
    data = actual.model_dump()
    data['delivered'] = [s for s in actual.delivered if s in eligible]
    for name in ['observations', 'extras']:
        data[name] = [item for item in data[name] if item['source'] in eligible]
    result = grade(reference, data)
    unchecked = set(data['delivered']) - checked
    result['unchecked_extras'] = sorted(unchecked)
    result['complete'] = sorted(set(result['complete']) - unchecked)
    result['reviewer'] = review.reviewer
    return result


def scorer_digest() -> str:
    """Bind runnable scoring and observation code separately from the graph."""
    root = Path(__file__).parent
    digest = sha256()
    for path in sorted(root.glob('whole_card*.py')):
        digest.update(path.name.encode() + b'\0' + sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def register(root: Path, work: Path, index: Report, *, pin: str, references: str, create: bool) -> Registration:
    """Anchor the externally reviewed plan before the first study answer."""
    book = Registration.model_validate(sealed(root, {'path': 'judgment-plan.json', 'sha256': pin}))
    if (
        book.campaign != sha256((root / 'campaign.json').read_bytes()).hexdigest()
        or book.references != references
        or book.references != sha256((root / 'references.json').read_bytes()).hexdigest()
        or book.requests != sha256((work / 'requests.json').read_bytes()).hexdigest()
        or book.scorer != scorer_digest()
    ):
        raise ValueError('Study, references, requests or scorer changed')
    for rubric in (book.extraction, book.graph):
        rubric.verify(index)
    target = work / 'scoring.json'
    if not target.exists() and (not create or (work / 'started').exists() or (work / 'capture.db').exists()):
        raise ValueError('Missing pre-delivery registration')
    record(target, {'sha256': pin})
    return book


def deliveries(root: Path, work: Path, panel: Panel, config: Protocol) -> dict[str, dict[str, str]]:
    """Even identical answers in two sessions require separate evidence."""
    bundles = verified_plan(work, panel.inputs, config, root)
    requests = list(schedule(panel.inputs, *bundles, config))
    sessions = other_sessions(work, work, strict=True)
    histories = Capture(work / 'capture.db').reconcile(
        requests, settings=(config.model, config.effort), reserved=sessions
    )
    result: dict[str, dict[str, str]] = {}
    for arm, key, wire in requests:
        outcomes = histories[arm, key]
        delivered = result.setdefault(arm, {})
        if not outcomes:
            continue
        reply = outcomes[-1]
        if ready(reply, model=config.model, effort=config.effort, seen=sessions):
            receipt = sha256()
            for field in (arm.encode(), key.encode(), wire, reply.session.encode(), reply.raw):
                receipt.update(sha256(field).digest())
            delivered[key] = receipt.hexdigest()
    return result


class _Judgments(_Record):
    version: Literal['judgments-v1']
    registration: Digest
    extraction: dict[Label, Review]
    graph: dict[Label, Review]


def judge_campaign(
    panel: Panel,
    book: Registration,
    ledger: dict[str, dict[str, str]],
    *,
    registration: str,
    judgments: Report,
) -> Report:
    """Compare paired slots only, keeping both repeats and the original cohort visible."""
    packets = _Judgments.model_validate(judgments)
    if (
        packets.registration != registration
        or packets.graph.keys() != ledger.keys()
        or packets.extraction.keys() != ledger.keys()
    ):
        raise ValueError('Registration or delivery arms differ')
    cohorts = {'all': list(panel.inputs), 'original': list(panel.certified), 'promoted': list(panel.held)}
    comparisons = [(name.replace('candidate-', 'baseline-'), name) for name in ledger if name.startswith('candidate-')]
    for side in ['baseline', 'candidate']:
        comparisons.extend(
            (side + '-1', name) for name in ledger if name.startswith(side + '-') and name != side + '-1'
        )
    report: Report = {}
    for layer in ('extraction', 'graph'):
        checked: Report = {}
        rubric = getattr(book, layer)
        for cohort, keys in cohorts.items():
            if not keys:
                continue
            arms = {
                name: score(rubric, layer, keys, values, getattr(packets, layer)[name].model_dump())
                for name, values in ledger.items()
            }
            changes = {f'{a}/{b}': compare(arms[a], arms[b]) for a, b in comparisons}
            checked[cohort] = {'reports': arms, 'changes': changes}
        report[layer] = checked
    return report
