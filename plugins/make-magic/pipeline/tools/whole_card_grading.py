"""Grade one layer, cohort, and repeat at a time against independent, frozen checks."""

from hashlib import sha256
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

type Layer = Literal['extraction', 'graph']
type Label = Annotated[str, Field(min_length=1, pattern=r'\S')]
type Expected = Literal['compatible', 'conditional', 'incompatible', 'absent']
type Status = Expected | Literal['unknown', 'missing', 'unsupported', 'invalid']
type Report = dict[str, Any]


class _Record(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)


class Check(_Record):
    id: Label
    source: Label
    expect: Expected
    witness: Label  # reviewed source/role identity, independent of graph-local keys


class Expectations(_Record):
    version: Literal['expectations-v1']
    layer: Layer
    subjects: list[Label] = Field(min_length=1)
    checks: list[Check] = Field(min_length=1)


class Witness(_Record):
    id: Label
    source: Label
    proof: Label


class Observation(Witness):
    status: Status
    detail: Label | None = None


class Extra(Witness):
    status: Literal['fabricated', 'unjudged']


class Observations(_Record):
    version: Literal['observations-v1']
    layer: Layer
    delivered: list[Label]
    observations: list[Observation]
    extras: list[Extra]


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def grade(reference: Report, observations: Report) -> Report:
    """Preserve semantic-v1 for replay. Its recall excludes blocked cases.

    Use whole_card_judgment.score for reviewed exclusions, audit and all-positive recall.
    """
    spec = Expectations.model_validate(reference)
    trial = Observations.model_validate(observations)
    subjects, delivered = set(spec.subjects), set(trial.delivered)
    checks = {c.id: c for c in spec.checks}
    actual = {o.id: o for o in trial.observations}
    if (
        spec.layer != trial.layer
        or len(subjects) != len(spec.subjects)
        or len(delivered) != len(trial.delivered)
        or not delivered <= subjects
        or subjects != {c.source for c in spec.checks}
        or len(checks) != len(spec.checks)
    ):
        raise ValueError('inconsistent layer, roster or expectations')
    if (
        len(actual) != len(trial.observations)
        or actual.keys() != {c.id for c in spec.checks if c.source in delivered}
        or any(o.source != checks[o.id].source for o in trial.observations)
    ):
        raise ValueError('missing, duplicate or crossed observations')

    proofs = [(r.source, r.proof) for r in (*trial.observations, *trial.extras)]
    if len(set(proofs)) != len(proofs):
        raise ValueError('duplicate proof within one source')
    crossed = {k for k, r in actual.items() if checks[k].witness != r.proof}
    positives = {'compatible', 'conditional'}
    expected = {c.id for c in spec.checks if c.expect in positives}
    passed = {k for k, row in actual.items() if row.status == checks[k].expect and k not in crossed}
    blocked = {
        k
        for k, c in checks.items()
        if c.source not in delivered or actual[k].status in ('unsupported', 'unknown', 'invalid')
    }
    # A missing operation can falsify a positive. It cannot witness a negative.
    blocked.update(k for k, row in actual.items() if k not in expected and row.status == 'missing')
    wrong = checks.keys() - passed - blocked
    failed_sources = {checks[k].source for k in checks.keys() - passed}
    unjudged = set()
    false_positives = {k for k in wrong if actual[k].status in positives}
    seen = set(checks)
    for extra in trial.extras:
        if extra.id in seen or extra.source not in delivered:
            raise ValueError('duplicate or unattributed extra')
        seen.add(extra.id)
        failed_sources.add(extra.source)
        (unjudged if extra.status == 'unjudged' else false_positives).add(extra.id)

    hits = passed & expected
    return {
        'version': 'semantic-v1',
        'layer': spec.layer,
        'expectations': sha256(spec.model_dump_json().encode()).hexdigest(),
        'subjects': len(subjects),
        'expected_positives': len(expected),
        'expected_exclusions': len(checks) - len(expected),
        'undelivered': sorted(subjects - delivered),
        'blocked': sorted(blocked),
        'crossed': sorted(crossed),
        'passed': sorted(hits),
        'missed': sorted(wrong & expected),
        'false_positives': sorted(false_positives),
        'failed_exclusions': sorted(wrong - expected),
        'passed_exclusions': sorted(passed - expected),
        'unjudged': sorted(unjudged),
        'complete': sorted(delivered - failed_sources),
        'proofs': {k: [actual[k].proof, actual[k].detail] for k in sorted(passed)},
        'precision': _ratio(len(hits), len(hits) + len(false_positives)),
        'recall': _ratio(len(hits), len(expected - blocked)),
        'coverage': _ratio(len(hits), len(expected)),
        'observations': trial.model_dump(),
    }


def compare(before: Report, after: Report) -> Report:
    if (
        before['version'] != 'semantic-v1'
        or after['version'] != 'semantic-v1'
        or before['expectations'] != after['expectations']
    ):
        raise ValueError('comparison requires the same frozen questions and layer')
    previous, current = before['proofs'], after['proofs']
    old = set(before['observations']['delivered'])
    new = set(after['observations']['delivered'])
    paired = old & new
    paired_ids = {o['id'] for o in after['observations']['observations'] if o['source'] in paired}

    def additions(field: str) -> list[str]:
        # An extra has no frozen owner. Preserve a change of source even
        # when its local identifier and spelling are unchanged.
        def identities(report: Report) -> set[tuple[str, str]]:
            evidence = report['observations']
            wanted = set(report[field])
            return {
                (r['source'], r['id'])
                for r in (*evidence['observations'], *evidence['extras'])
                if r['id'] in wanted and r['source'] in paired
            }

        return sorted(key for _, key in identities(after) - identities(before))

    delta: Report = {
        'paired_sources': sorted(paired),
        'new_deliveries': sorted(new - old),
        'lost': sorted(set(before['passed']) & set(after['missed'])),
        'newly_blocked': sorted(set(after['blocked']) - set(before['blocked'])),
        'newly_undelivered': sorted(set(after['undelivered']) - set(before['undelivered'])),
        'new_false_positives': additions('false_positives'),
        'resolved_false_positives': sorted(set(before['false_positives']) & set(after['passed_exclusions'])),
        'new_unjudged': additions('unjudged'),
        'restored_exclusions': sorted(
            (set(after['passed_exclusions']) - set(before['passed_exclusions'])) & paired_ids
        ),
        'gained': sorted((set(after['passed']) - set(before['passed'])) & paired_ids),
        'broken_exclusions': sorted(set(before['passed_exclusions']) & set(after['failed_exclusions'])),
        'broken_cards': sorted(set(before['complete']) - set(after['complete'])),
        'changed_proofs': sorted(k for k in previous.keys() & current.keys() if previous[k] != current[k]),
        'denominators': {field: len(before[field]) for field in ('passed', 'passed_exclusions', 'complete', 'proofs')},
    }
    # A legacy report cannot supply both sides of a reviewed comparison. Keep its original fields.
    if 'scorecard' in before and 'scorecard' in after:
        first, second = before['scorecard'], after['scorecard']
        if first['rubric'] != second['rubric']:
            raise ValueError('comparison requires the same reviewed rubric')
        delta['changed_locations'] = sorted(
            k for k in previous.keys() & current.keys() if first['locations'][k] != second['locations'][k]
        )
        # A blocked observation loses a witness without proving a contradiction.
        # Keep every loss visible, even for an unpaired delivery or a card with another gain.
        delta['scorecard'] = {
            'lost_witnesses': sorted(previous.keys() - current.keys()),
            'lost_audit': sorted(set(before['audit']['supported']) - set(after['audit']['supported'])),
            'changed_proofs': sorted(set(delta['changed_proofs']).union(delta['changed_locations'])),
            'complete_both': sorted(set(before['complete']) & set(after['complete'])),
            'paired': {
                'cards': len(paired),
                **{
                    group: sum(len(first['cards'][source][group]) for source in paired)
                    for group in ('positives', 'exclusions', 'audit')
                },
            },
        }
    return delta


class ExpectedControl(_Record):
    original: bool
    diagnostics: list[Label]


class Control(ExpectedControl):
    id: Label
    restored: bool
    detected: bool
    reason: Label


def calibrate(expected: Report, rows: list[Report]) -> Report:
    """Require the intended failure and run the same semantic grader on all three observations."""
    controls = TypeAdapter(list[Control]).validate_python(rows)
    roster = TypeAdapter(dict[Label, ExpectedControl]).validate_python(expected)
    if not roster or len(controls) != len(roster) or {c.id for c in controls} != roster.keys():
        raise ValueError('control roster mismatch')
    for c in controls:
        pin = roster[c.id]
        if c.original != pin.original or c.diagnostics != pin.diagnostics or not c.restored or c.detected != c.original:
            raise ValueError(f'{c.id} calibration failed')
    # One reviewed extraction obligation per historical change. A broken
    # original is unobservable even if its mutation is also rejected.
    subjects = sorted(roster)
    checks = [{'id': k, 'source': k, 'witness': k, 'expect': 'compatible'} for k in subjects]
    spec = {'version': 'expectations-v1', 'layer': 'extraction', 'subjects': subjects, 'checks': checks}

    def assess(*, mutated: bool) -> Report:
        observations = [
            {
                'source': c.id,
                'id': c.id,
                'proof': c.id,
                'status': 'unsupported'
                if not c.original
                else 'incompatible'
                if mutated and c.detected
                else 'compatible',
            }
            for c in controls
        ]
        return grade(
            spec,
            {
                'version': 'observations-v1',
                'layer': 'extraction',
                'delivered': subjects,
                'observations': observations,
                'extras': [],
            },
        )

    original = assess(mutated=False)
    damaged = assess(mutated=True)
    eligible = sorted(k for k, pin in roster.items() if pin.original)
    blocked = sorted(roster.keys() - set(eligible))
    if (
        original.get('complete') != eligible
        or original.get('blocked') != blocked
        or damaged.get('missed') != eligible
        or damaged.get('blocked') != blocked
        or damaged.get('complete') != []
    ):
        raise ValueError('semantic grader failed calibration')
    return {'detected': damaged['missed'], 'blocked': damaged['blocked']}


def verify_replays(probes: Report, replays: dict[str, Report]) -> dict[str, Report]:
    """Require exactly the reviewed changes against one healthy, restored graph."""
    if (
        replays.keys() != {'original', 'equivalent', 'restored', 'narrowed', 'broadened'}
        or not probes['lost']
        or not probes['invented']
    ):
        raise ValueError('missing graph calibration control')
    spec = Expectations.model_validate(probes['spec'])
    expected = {c.id: c for c in spec.checks}
    targets = {key for key, c in expected.items() if c.expect in {'compatible', 'conditional'}}
    exclusions = expected.keys() - targets
    if not set(probes['lost']) <= targets or not set(probes['invented']) <= exclusions:
        raise ValueError('invalid graph calibration questions')
    silence = grade(probes['spec'], {**replays['original'], 'delivered': [], 'observations': []})
    if (
        silence['complete']
        or silence['passed']
        or silence['passed_exclusions']
        or silence['coverage'] != 0
        or silence['blocked'] != sorted(expected)
        or silence['undelivered'] != sorted(spec.subjects)
        or silence['precision'] is not None
        or silence['recall'] is not None
    ):
        raise ValueError('non-delivery failed graph calibration')
    scored = {}
    for name, trial in replays.items():
        result = grade(probes['spec'], trial)
        lost = set(probes['lost']) if name == 'narrowed' else set()
        invented = set(probes['invented']) if name == 'broadened' else set()
        statuses = {key: c.expect for key, c in expected.items()}
        statuses.update(dict.fromkeys(lost, 'incompatible'))
        statuses.update(dict.fromkeys(invented, 'compatible'))
        impacted = {expected[k].source for k in lost | invented}
        hits = len(targets - lost)
        # Inspect the intact side too. A grader that drops siblings or certifies
        # every card can otherwise identify the changed ID and still pass.
        required = {
            'subjects': len(spec.subjects),
            'version': 'semantic-v1',
            'layer': spec.layer,
            'observations': Observations.model_validate(trial).model_dump(),
            'expected_positives': len(targets),
            'expected_exclusions': len(exclusions),
            'proofs': {key: [expected[key].witness, None] for key in expected.keys() - lost - invented},
            'complete': sorted(set(spec.subjects) - impacted),
            'passed': sorted(targets - lost),
            'missed': sorted(lost),
            'passed_exclusions': sorted(exclusions - invented),
            'failed_exclusions': sorted(invented),
            'false_positives': sorted(invented),
            'blocked': [],
            'undelivered': [],
            'unjudged': [],
            'crossed': [],
            'coverage': hits / len(targets),
            'recall': hits / len(targets),
            'precision': hits / (hits + len(invented)) if hits + len(invented) else None,
        }
        if {row['id']: row['status'] for row in trial['observations']} != statuses or any(
            result.get(field) != value for field, value in required.items()
        ):
            raise ValueError(f'{name} failed graph calibration')
        scored[name] = result
    return scored
