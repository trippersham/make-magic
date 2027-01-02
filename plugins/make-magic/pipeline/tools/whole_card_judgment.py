"""Review frozen behaviors against exact first deliveries, independent of admission.

The rubric and per-layer observations come from separately reviewed evidence.
Never manufacture a proof (including an absence) from acceptance or wire shape.
"""

from collections.abc import Sequence
from graphlib import TopologicalSorter
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from tools.codex_receipt import ready
from tools.mechanical_capture import Capture
from tools.whole_card_dispatch import other_sessions, verified_plan
from tools.whole_card_grading import Check, Label, Layer, Observations, Report, check_probes, compare
from tools.whole_card_inventory import Panel, inventory, record, sealed
from tools.whole_card_requests import Cohorts, Protocol, schedule

type Digest = Annotated[str, Field(pattern='^[0-9a-f]{64}$')]


class _Record(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid')


type Answer = bool | int | str | None
type Contrast = Literal['pass', 'wrong', 'unknown', 'type', 'unstable', 'setup']


def check_contrast(expected: Sequence[Answer], observed: Sequence[Answer]) -> Contrast:
    """Check an eligible proposal, its contrast, optional missing evidence and a repeat.

    A known contradiction survives missing evidence for another input. An
    unknown answer cannot demonstrate an exclusion. Setup failures must be
    withheld by the caller even when the corresponding expected answer is null.
    """

    def same(a: Answer, b: Answer) -> bool:
        return type(a) is type(b) and a == b

    if (
        len(expected) not in (3, 4)
        or expected[0] is None
        or expected[1] is None
        or not same(expected[0], expected[-1])
        or same(expected[0], expected[1])
    ):
        raise ValueError('A graph contrast needs different proposals and a repeat of the first')
    if len(expected) != len(observed):
        return 'setup'
    if not same(observed[0], observed[-1]):
        return 'unstable'
    unknown = False
    wrong = False
    for want, got in zip(expected, observed, strict=True):
        if same(want, got):
            continue
        if got is None:
            unknown = True
        elif want is not None and type(want) is not type(got):
            return 'type'
        else:
            wrong = True
    if wrong:
        return 'wrong'
    return 'unknown' if unknown else 'pass'


def lost_answers(
    expected: Sequence[Answer], original: Sequence[Answer], candidate: Sequence[Answer]
) -> tuple[int, ...]:
    """Return each lost decision, even when both runs fail the comparison.

    The last response repeats the first for stability. Count it only once.
    A malformed experiment cannot establish retention or improvement.
    """
    for observed in (original, candidate):
        verdict = check_contrast(expected, observed)
        if verdict in ('setup', 'type', 'unstable'):
            raise ValueError(f'Incomparable graph observations ({verdict})')
    return tuple(
        index
        for index, want in enumerate(expected[:-1])
        if type(original[index]) is type(want)
        and original[index] == want
        and (type(candidate[index]) is not type(want) or candidate[index] != want)
    )


class Calibration(_Record):
    """One independently registered measurement before, during and after a harmful change."""

    expected: bool | int | Label
    original: bool | int | Label | None
    changed: bool | int | Label | None
    restored: bool | int | Label | None

    def matches(self, observed: object) -> bool:
        # A measured quantity of one cannot stand in for an eligibility decision.
        def same(value: object) -> bool:
            return type(value) is type(self.expected) and value == self.expected

        # An exception, missing outcome or changed result domain gives no
        # counterexample to the expected decision.
        return (
            same(self.original)
            and type(self.changed) is type(self.expected)
            and not same(self.changed)
            and same(self.restored)
            and same(observed)
        )


class Probe(Check):
    """One question per polarity. Proving an exclusion requires its working positive."""

    questions: list[Label] = Field(min_length=1)
    test: Label
    aspect: Label | None = None
    control: Label | None = None
    calibration: Calibration | None = None

    def check_polarity(self) -> None:
        """Boolean controls measure eligibility. Labels and counts have their own domains."""
        if (
            self.calibration
            and isinstance(self.calibration.expected, bool)
            and self.calibration.expected != (self.expect in ('compatible', 'conditional'))
        ):
            raise ValueError('Boolean control has the wrong eligibility polarity')


class Obligation(_Record):
    """An independently reviewed requirement, never an additional counted Event."""

    source: Label
    test: Label
    depends: list[Label] = Field(default_factory=list)


class Rubric(_Record):
    checks: list[Probe] = Field(min_length=1)
    context: dict[Label, Label]
    guidance: Label | None = None
    audit: dict[Label, Obligation] = Field(default_factory=dict)

    def controls(self) -> dict[str, tuple[str, ...]]:
        """Require a distinct positive and exclusion for every part of a claim.

        For example, a Forest cannot test which player controlled a Desert.
        Shared observations can inform review without certifying a claim on
        their own. An unpaired positive leaves the entire claim uncovered.
        """
        pairs: dict[str, list[str]] = {}
        covered = {c.control for c in self.checks if c.control is not None and len(c.questions) == 1}
        unpaired = {q for c in self.checks if c.control is None and c.id not in covered for q in c.questions}
        for check in self.checks:
            if check.control is None or len(check.questions) != 1:
                continue
            question = check.questions[0]
            if question not in unpaired:
                pairs.setdefault(question, []).extend((check.control, check.id))
        return {key: tuple(ids) for key, ids in pairs.items()}

    def verify(self, index: Report) -> None:
        by_id = {c.id: c for c in self.checks}
        if len(by_id) != len(self.checks) or len({(c.source, c.witness) for c in self.checks}) != len(by_id):
            raise ValueError('Repeated check or witness')
        owners: set[tuple[str, str | None, bool]] = set()
        for c in self.checks:
            c.check_polarity()
            positive = c.expect in ('compatible', 'conditional')
            if positive:
                if c.control is not None:
                    raise ValueError('Unexpected positive dependency')
            else:
                control = by_id.get(c.control) if c.control else None
                if (
                    not control
                    or control.expect not in ('compatible', 'conditional')
                    or control.source != c.source
                    or control.aspect != c.aspect
                    or set(control.questions) != set(c.questions)
                ):
                    raise ValueError('An exclusion needs its positive control')
            for q in c.questions:
                if q not in index or index[q]['key'] != c.source or (q, c.aspect, positive) in owners:
                    raise ValueError('Missing, repeated or crossed question')
                owners.add((q, c.aspect, positive))
        links = {q for q, _, _ in owners}
        for uid, duty in self.audit.items():
            if uid not in index or index[uid]['key'] != duty.source or uid in by_id:
                raise ValueError('Unknown or crossed obligation')
            if duty.depends != index[uid].get('depends', []) or any(
                k not in self.audit or self.audit[k].source != duty.source for k in duty.depends
            ):
                raise ValueError('A review dependency is missing or crossed')
        tuple(TopologicalSorter({k: a.depends for k, a in self.audit.items()}).static_order())
        material = links.union(self.audit)
        if material.intersection(self.context) or material.union(self.context) != set(index):
            raise ValueError('Every question must map to behavior or have one reviewed context disposition')
        if {c.source for c in self.checks} != {q['key'] for q in index.values()}:
            raise ValueError('A source has no material checks')


class Registration(_Record):
    version: Literal['judgment-plan-v2']
    campaign: Digest
    references: Digest
    requests: Digest
    scorer: Digest
    extraction: Rubric
    graph: Rubric


class Evidence(_Record):
    """Locate the original observation in the reviewed artifact for this delivery."""

    receipt: Digest
    layer: Layer
    location: Label


class Finding(_Record):
    status: Literal['supported', 'contradicted', 'unresolved']
    detail: Label


class Exercise(_Record):
    """A consumer measurement bound to the delivered card and its exact assertion."""

    source: Label
    receipt: Digest
    witness: Label
    location: Label
    observed: bool | int | str | None

    def verdict(self, check: Probe, receipt: str, evidence: Evidence) -> bool | None:
        """A comparable contradiction is different from a missing or invalid measurement."""
        if (self.source, self.receipt, self.witness, self.location) != (
            check.source,
            receipt,
            check.witness,
            evidence.location,
        ):
            raise ValueError('Graph replay changed source, receipt, witness or evidence location')
        check.check_polarity()
        control = check.calibration
        if not control or not control.matches(control.expected) or type(self.observed) is not type(control.expected):
            return None
        return self.observed == control.expected


class Review(_Record):
    receipts: dict[Label, Digest]
    reviewer: Label
    observations: Observations
    extras_checked: list[Label]
    findings: dict[Label, Finding] = Field(default_factory=dict)
    evidence: dict[Label, Evidence]

    def verify(self, book: Rubric, layer: Layer, receipts: dict[str, str]) -> None:
        actual = self.observations
        if (
            self.receipts != receipts
            or set(actual.delivered) != set(receipts)
            or len(actual.delivered) != len(receipts)
        ):
            raise ValueError('Review and first delivery receipts differ')
        checked = set(self.extras_checked)
        if len(checked) != len(self.extras_checked) or not checked <= receipts.keys():
            raise ValueError('Invalid extras review')
        wanted = {c.id: c.source for c in book.checks if c.source in receipts}
        duties = {k: a.source for k, a in book.audit.items() if a.source in receipts}
        if self.findings.keys() != duties.keys() or actual.layer != layer:
            raise ValueError('Incomplete audit or wrong layer')
        if len(wanted) != len(actual.observations) or wanted != {o.id: o.source for o in actual.observations}:
            raise ValueError('Missing or crossed observations')
        claimed = wanted | duties
        reserved = {c.id for c in book.checks}.union(book.audit)
        for extra in actual.extras:
            if extra.id in reserved or extra.id in claimed or extra.source not in receipts:
                raise ValueError('Unknown or duplicated extra')
            claimed[extra.id] = extra.source
        if self.evidence.keys() != claimed.keys():
            raise ValueError('Each reviewed item needs its own evidence')
        for uid, source in claimed.items():
            proof = self.evidence[uid]
            if proof.receipt != receipts[source] or proof.layer != layer:
                raise ValueError('Evidence belongs to a different layer or receipt')
        scored = (*actual.observations, *actual.extras)
        if len({(o.source, self.evidence[o.id].location.strip()) for o in scored}) != len(scored):
            raise ValueError('Each scored observation needs a distinct witness')
        for uid, finding in self.findings.items():
            if finding.detail.strip() in {uid, finding.status} or not any(c.isalnum() for c in finding.detail):
                raise ValueError('Each finding must explain its evidence or what remains unresolved')
        for item in actual.observations:
            if (
                not item.detail
                or item.detail.strip() in {item.proof, item.status}
                or not any(c.isalnum() for c in item.detail)
            ):
                raise ValueError('Each observation must locate a result or explain an unresolved proof')


def _audit(book: Rubric, review: Review, eligible: set[str], proofs: Report, unverified: set[str]) -> Report:
    """A graph claim requires its own witnessed positive and corresponding exclusion.

    Reviewers can judge an authored declaration directly. A prose finding alone
    cannot establish graph behavior. Preserve contradictions and unknowns even
    if the claim lacks a probe. Record the missing controls separately.
    """
    duties = {k: a for k, a in book.audit.items() if a.source in eligible}
    findings = {k: f for k, f in review.findings.items() if k in duties}
    graph = review.observations.layer == 'graph'
    controls = book.controls()
    owners = {q: c.source for c in book.checks if c.source in eligible for q in c.questions}
    owners.update({q: duty.source for q, duty in duties.items()})
    uncovered = owners.keys() - controls.keys() if graph else set()
    supported: set[str] = set()
    dependent = []
    untested = []
    unverified_ids = []
    for key in TopologicalSorter({k: a.depends for k, a in duties.items()}).static_order():
        if key in findings and findings[key].status == 'supported':
            if key in uncovered:
                untested.append(key)
            elif graph and unverified.intersection(controls[key]):
                unverified_ids.append(key)
            elif not supported.issuperset(duties[key].depends) or (
                graph and any(check not in proofs for check in controls[key])
            ):
                dependent.append(key)
            else:
                supported.add(key)
    return {
        'without_controls': sorted(uncovered),
        'untested': sorted(untested),
        'unverified': sorted(unverified_ids),
        'supported': sorted(supported),
        'contradicted': sorted(k for k, f in findings.items() if f.status == 'contradicted'),
        'unresolved': sorted(k for k, f in findings.items() if f.status == 'unresolved'),
        'undelivered': sorted(duties.keys() - findings.keys()),
        'dependent': sorted(dependent),
        'incomplete_sources': sorted({owners[k] for k in (duties.keys() - supported) | uncovered}),
    }


def _scorecard(book: Rubric, subjects: list[str], review: Review, result: Report) -> Report:
    """Partition reviewed probes and audit duties separately. Their source questions can overlap."""
    delivered = set(result['observations']['delivered'])
    checked = set(review.extras_checked)
    complete = set(result['complete'])
    cards: dict[str, Report] = {
        source: {
            'delivered': source in delivered,
            'extras_checked': source in checked,
            'complete': source in complete,
            'positives': {},
            'exclusions': {},
            'audit': {},
            'extras': {},
        }
        for source in subjects
    }
    for extra in result['observations']['extras']:
        cards[extra['source']]['extras'][extra['id']] = extra['status']

    statuses = {o['id']: o['status'] for o in result['observations']['observations']}
    withheld = set(result['withheld_exclusions'])
    blocked = set(result['blocked'])
    for check in book.checks:
        if check.source not in cards:
            continue
        key = check.id
        group = 'positives' if check.expect in ('compatible', 'conditional') else 'exclusions'
        if key in result['proofs']:
            outcome = 'proved'
        elif key in blocked:
            # A withheld sibling has no eligible control, even when its recorded status is unknown.
            outcome = 'unresolved' if statuses.get(key) == 'unknown' and key not in withheld else 'blocked'
        else:
            outcome = 'missing' if statuses[key] == 'missing' else 'contradicted'
        cards[check.source][group][key] = outcome

    for state in ('supported', 'contradicted', 'unresolved', 'dependent', 'undelivered', 'untested', 'unverified'):
        outcome = {'supported': 'proved', 'dependent': 'blocked', 'undelivered': 'blocked'}.get(state, state)
        for key in result['audit'][state]:
            cards[book.audit[key].source]['audit'][key] = outcome

    # Unjudged extras are known emissions. An unresolved probe alone establishes no emission.
    hits = len(result['passed'])
    wrong = len(result['false_positives'])
    unjudged = len(result['unjudged'])
    emitted = hits + wrong + unjudged
    counts: Report = {
        'cards': len(cards),
        'delivered': len(delivered),
        'complete': len(complete),
        'false_positives': wrong,
        'adjudicated': hits + wrong,
        'unjudged': unjudged,
        'emitted': emitted,
    }
    for group in ('positives', 'exclusions', 'audit'):
        totals: dict[str, int] = dict.fromkeys(('proved', 'contradicted', 'missing', 'unresolved', 'blocked'), 0)
        if group == 'audit':
            totals.update(untested=0, unverified=0)
        for card in cards.values():
            for outcome in card[group].values():
                totals[outcome] += 1
        counts[group] = {'total': sum(totals.values()), **totals}
    return {
        # Changing the assertion or its control invalidates a paired comparison.
        'rubric': sha256(book.model_dump_json().encode()).hexdigest(),
        'counts': counts,
        'cards': cards,
        'locations': {key: review.evidence[key].location for key in result['proofs']},
    }


def score(
    book: Rubric,
    layer: Layer,
    subjects: list[str],
    receipts: dict[str, str],
    packet: Report,
    *,
    exercises: dict[str, Exercise] | None = None,
    held: dict[str, list[str]] | None = None,
) -> Report:
    """Attach the reviewed scorecard after controls, audit and extras have determined completion.

    Keep the signed probes separate from the per-question audit. The two sets overlap.
    """
    review = Review.model_validate(packet)
    review.verify(book, layer, receipts)
    actual = review.observations
    eligible = set(subjects)
    checks = {c.id: c for c in book.checks}
    holds = {key: ids for key, ids in (held or {}).items() if key in eligible}
    if holds:
        # A reference dispute is neither a supported claim nor evidence against an author.
        unresolved = {q for ids in holds.values() for q in ids}
        if any(f.status != 'unresolved' for uid, f in review.findings.items() if uid in unresolved) or any(
            o.status != 'unknown' and unresolved.intersection(checks[o.id].questions) for o in actual.observations
        ):
            raise ValueError('A held reference requires unresolved findings and unknown observations')
    roster = {c.source for c in book.checks}
    if not receipts.keys() <= roster or not eligible <= roster:
        raise ValueError('Unexpected source')
    reference = {
        'version': 'expectations-v1',
        'layer': layer,
        'subjects': subjects,
        'checks': [
            c.model_dump(include={'id', 'source', 'expect', 'witness'}) for c in book.checks if c.source in eligible
        ],
    }
    data = actual.model_dump()
    data['delivered'] = [s for s in actual.delivered if s in eligible]
    for name in ['observations', 'extras']:
        data[name] = [item for item in data[name] if item['source'] in eligible]
    # A review can identify a defect without establishing a successful replay.
    # Preserve adverse findings. Withhold positive credit for an unmeasured claim.
    unverified: set[str] = set()
    contradicted: set[str] = set()
    if layer == 'graph':
        runs = exercises or {}
        if not runs.keys() <= {o.id for o in actual.observations}:
            raise ValueError('Unregistered graph replay')
        verdicts = {
            uid: run.verdict(checks[uid], receipts[checks[uid].source], review.evidence[uid])
            for uid, run in runs.items()
        }
        for row in data['observations']:
            check = checks[row['id']]
            if verdicts.get(check.id) is False:
                contradicted.add(check.id)
                measured = runs[check.id].observed
                # Only a Boolean states the opposite eligibility directly.
                # A wrong count or label does not establish a different route.
                if row['status'] == check.expect:
                    row['status'] = (
                        ('compatible' if measured else 'incompatible') if isinstance(measured, bool) else 'unknown'
                    )
            elif (
                verdicts.get(check.id) is None
                and row['status'] == check.expect
                and row['proof'] == check.witness
                and any(uid in book.audit for uid in check.questions)
            ):
                unverified.add(check.id)
                row['status'] = 'unknown'
    # Never turn a broken positive into a passing exclusion. Keep a witnessed
    # false positive as an error even if its companion control failed.
    healthy = {
        o.id
        for o in actual.observations
        if o.id not in unverified
        and o.id not in contradicted
        and o.status == checks[o.id].expect
        and o.proof == checks[o.id].witness
    }
    withheld = []
    for item in data['observations']:
        check = checks[item['id']]
        if check.control and check.control not in healthy and item['status'] == check.expect:
            withheld.append(check.id)
            item['status'] = 'unknown'
    result = check_probes(reference, data)
    result['withheld_exclusions'] = sorted(withheld)
    result['unverified_probes'] = sorted(unverified)
    result['contradicted_probes'] = sorted(contradicted)
    result['audit'] = _audit(book, review, eligible, result['proofs'], unverified | contradicted)
    unchecked = set(data['delivered']) - set(review.extras_checked)
    result['unchecked_extras'] = sorted(unchecked)
    result['complete'] = sorted(set(result['intact']) - unchecked - set(result['audit']['incomplete_sources']))
    if holds:
        result['reference_holds'] = holds
        result['complete'] = sorted(set(result['complete']) - holds.keys())
    result['reviewer'] = review.reviewer
    result['scorecard'] = _scorecard(book, subjects, review, result)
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
    release = sealed(root, {'path': 'references.json', 'sha256': references})
    if release.get('format') != 'reviewed-references-v2':
        raise ValueError('Registration requires an independent review of every source and linked face')
    scope = sealed(root, release['scope'])
    for rubric in (book.extraction, book.graph):
        rubric.verify(index)
        if rubric.audit.keys() != set(scope['audit']) or rubric.context.keys() != set(scope['context']):
            raise ValueError('Registered obligations differ from the independent scope')
    missing = book.graph.audit.keys() - book.graph.controls().keys()
    if missing:
        raise ValueError(f'Missing positive and exclusion controls for {len(missing)} graph obligations')
    if any(not c.calibration or not c.calibration.matches(c.calibration.expected) for c in book.graph.checks):
        raise ValueError('A graph control lacks a working reference, mutation or restoration')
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


class _Execution(_Record):
    """A separate consumer artifact. Bind the file to the same registration and arm."""

    registration: Digest
    arms: dict[Label, dict[Label, Exercise]]


class _Judgments(_Record):
    version: Literal['judgments-v2']
    registration: Digest
    execution: Digest | None = None
    extraction: dict[Label, Review]
    graph: dict[Label, Review]


def judge_campaign(
    panel: Panel,
    book: Registration,
    ledger: dict[str, dict[str, str]],
    *,
    registration: str,
    judgments: Report,
    work: Path | None = None,
    subjects: list[str] | None = None,
    held: dict[str, list[str]] | None = None,
) -> Report:
    """Compare paired slots only, keeping both repeats and the original cohort visible."""
    packets = _Judgments.model_validate(judgments)
    if (
        packets.registration != registration
        or packets.graph.keys() != ledger.keys()
        or packets.extraction.keys() != ledger.keys()
    ):
        raise ValueError('Registration or delivery arms differ')
    traces: dict[str, dict[str, Exercise]] = {}
    if packets.execution:
        if work is None:
            raise ValueError('Missing graph replay workspace')
        raw = sealed(work, {'path': f'graph-{packets.execution}.json', 'sha256': packets.execution})
        execution = _Execution.model_validate(raw)
        if execution.registration != registration or execution.arms.keys() != ledger.keys():
            raise ValueError('Graph replay registration or arms differ')
        traces = execution.arms
    cohorts = {'all': list(panel.inputs), 'original': list(panel.certified), 'promoted': list(panel.held)}
    if subjects is not None:
        if (
            not subjects
            or len(subjects) != len(set(subjects))
            or not set(subjects) <= panel.inputs.keys()
            or any(not set(group) <= set(subjects) for group in ledger.values())
        ):
            raise ValueError('Unexpected subjects in reviewed cohort')
        cohorts = {label: [k for k in subjects if k in members] for label, members in cohorts.items()}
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
                name: score(
                    rubric,
                    layer,
                    keys,
                    values,
                    getattr(packets, layer)[name].model_dump(),
                    held=held,
                    exercises=traces.get(name) if layer == 'graph' else None,
                )
                for name, values in ledger.items()
            }
            for report_arm in arms.values():
                report_arm['registration'] = registration
            changes = {f'{a}/{b}': compare(arms[a], arms[b]) for a, b in comparisons}
            for a, b in comparisons:
                delta = changes[f'{a}/{b}']
                current_layer = getattr(packets, layer)
                first, second = current_layer[a], current_layer[b]
                earlier = set(arms[a]['audit']['supported'])
                later = set(arms[b]['audit']['supported'])
                paired = set(delta['paired_sources'])
                delta['changed_audit_evidence'] = sorted(
                    k
                    for k in earlier & later
                    if first.findings[k].detail != second.findings[k].detail
                    or first.evidence[k].location != second.evidence[k].location
                )
                delta['audit_lost'] = sorted(k for k in earlier - later if rubric.audit[k].source in paired)
                delta['audit_recovered'] = sorted(k for k in later - earlier if rubric.audit[k].source in paired)
            checked[cohort] = {'reports': arms, 'changes': changes}
        report[layer] = checked
    return report


def recheck_pressure(
    work: Path, root: Path, config: Protocol, plan: Cohorts, report: Report, dispositions: Report
) -> None:
    """A partial review cannot certify later answers. Recompute from the current receipts."""
    panel = inventory(root)
    receipts = deliveries(root, work, panel, config)
    pressure = {k: {key: r for key, r in group.items() if key in plan.pressure} for k, group in receipts.items()}
    book = Registration.model_validate(sealed(root, {'path': 'judgment-plan.json', 'sha256': report['rubric']}))
    verdict = sealed(work, {'path': 'judgments-pressure.json', 'sha256': report['judgments']})
    scores = judge_campaign(
        panel,
        book,
        pressure,
        registration=report['rubric'],
        judgments=verdict,
        work=work,
        subjects=plan.pressure,
        held=plan.held,
    )
    if scores != report['scores']:
        raise ValueError('Pressure report differs from current evidence')
    require_dispositions(scores, dispositions)


def require_dispositions(scores: Report, dispositions: Report) -> None:
    """Force an independent explanation of each missing witness before broader dispatch."""
    adverse = set()
    for layer, cohorts in scores.items():
        for arm, report in cohorts['all']['reports'].items():
            if report.get('audit', {}).get('without_controls'):
                raise ValueError(f'Untested graph obligations for {layer}/{arm}')
            if layer == 'graph' and 'audit' in report:
                audit = report['audit']
                held = {uid for ids in report.get('reference_holds', {}).values() for uid in ids}
                incomplete = set().union(*(audit[k] for k in ('unverified', 'unresolved', 'undelivered', 'dependent')))
                if (incomplete - held) or not report['proofs']:
                    raise ValueError(f'Incomplete graph replay for {arm}')
            if report['unchecked_extras'] or report['unjudged']:
                raise ValueError(f'Incomplete review of extra emissions for {layer}/{arm}')
        for pair, delta in cohorts['all']['changes'].items():
            for kind in ('lost_witnesses', 'lost_audit'):
                adverse.update(f'{layer}/{pair}/{kind}/{uid}' for uid in delta['scorecard'][kind])
            for kind in ('broken_exclusions', 'new_false_positives'):
                adverse.update(f'{layer}/{pair}/{kind}/{uid}' for uid in delta[kind])
    if not isinstance(dispositions, dict) or adverse != dispositions.keys():
        raise ValueError('Unreconciled pressure losses or exclusions')
    for key, row in dispositions.items():
        if (
            not isinstance(row, dict)
            or row.get('outcome') not in ('equivalent', 'corrected-error', 'no-verified-regression')
            or not isinstance(row.get('evidence'), str)
            or not row['evidence'].strip()
        ):
            raise ValueError(f'Unresolved pressure loss {key}')
