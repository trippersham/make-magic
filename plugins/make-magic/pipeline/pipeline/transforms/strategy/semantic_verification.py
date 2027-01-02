"""Evaluate independently supplied expectations against source-bound graph evidence.

The reviewer supplies explicit examples. No Oracle parser, network access or inference
runs here. An absent branch or unresolved participant cannot pass a negative example.
"""

from collections import Counter
from dataclasses import dataclass
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from pipeline.transforms.strategy.bindings import conjunction
from pipeline.transforms.strategy.card_rules import RequiredEvent, result_price_matches
from pipeline.transforms.strategy.cel_predicates import compare_values
from pipeline.transforms.strategy.conditional_edges import ConditionalGraph, candidate_events, event_accepts
from pipeline.transforms.strategy.event_evidence import Ability, AbilityKey, ActionId, Observation
from pipeline.transforms.strategy.fragments import compile_fragment
from pipeline.transforms.strategy.token_derivation import Candidate, selection_result
from pipeline.transforms.strategy.token_rules import Cost


@dataclass(frozen=True)
class Finding:
    """Missing support, an observed contradiction and an unresolved probe are distinct failures."""

    kind: Literal['missing', 'contradiction', 'unknown']
    detail: str


class Probe(BaseModel):
    """A single participant observation with a known answer."""

    model_config = ConfigDict(extra='forbid', strict=True)
    port: Literal['trigger', 'output', 'selection', 'sacrifice']
    want: bool
    facts: dict[str, Any]
    objects: dict[str, dict]


class Obligation(BaseModel):
    """Check one consequence on one numbered line. Multiple branches can implement it."""

    model_config = ConfigDict(extra='forbid', strict=True)
    id: str = Field(min_length=1)
    why: str = Field(min_length=1)
    line: int = Field(ge=1)
    match: dict[Literal['trigger', 'output', 'rule', 'mode', 'keyword', 'quantity'], str | int | None] = Field(
        default_factory=dict
    )
    expect: dict[str, str | bool | int | list[str]] = Field(default_factory=dict)
    tests: list[Probe] = Field(default_factory=list)
    # None leaves the inputs open. An empty list asserts no prior Event.
    requires: list[RequiredEvent] | None = None

    @model_validator(mode='after')
    def require_expectation(self) -> Self:
        if not (self.match or self.expect or self.tests or self.requires is not None):
            raise ValueError('Supply a branch selector, fact or participant expectation')
        return self


def _matches(graph: ConditionalGraph, branch: Ability, claim: Obligation) -> bool:
    """Keep projections and intrinsic mana tied to the maker on this very branch."""
    if branch.line != claim.line or branch.holder or branch.granted_by:
        return False
    out = branch.output
    token = next((t for t in graph.tokens if t.maker == branch.key), None)
    for key, expected in claim.match.items():
        if key == 'keyword':
            if not out or out.granted_keyword != expected:
                return False
        elif key == 'output' and isinstance(expected, str) and out:
            if expected not in candidate_events(out):
                return False
            if token and event_accepts(out.event, token.subject(), expected, token=True) is not True:
                return False
        elif key in ('trigger', 'output'):
            endpoint = getattr(branch, key)
            if (endpoint and endpoint.event) != expected:
                return False
        elif getattr(branch, key) != expected:
            return False
    return True


def _has_facts(graph: ConditionalGraph, branch: Ability, claim: Obligation) -> bool:
    out = branch.output
    token = next((t for t in graph.tokens if t.maker == branch.key), None)
    for key, want in claim.expect.items():
        value: Any = branch
        for field in key.split('.'):
            if field.startswith('_'):
                return False
            if value is branch and field == 'mana' and token:
                value = next((r.ability for r in token.mana if r.source == branch.key), None)
            elif value is branch and field == 'mana' and branch.production:
                value = branch.production
            elif value is branch and field == 'cost' and branch.mana and out and out.event == 'mana-produced':
                value = branch.mana.cost
            else:
                value = getattr(value, field, None)
        if key == 'output.token_colors' and isinstance(value, list) and isinstance(want, list):
            if sorted(value) != sorted(want):
                return False
        elif type(value) is not type(want) or value != want:
            return False
    return True


def _observe(a: Ability, probe: Probe, projection: str | None) -> bool | None:
    """A payment filter, sacrifice Event and token selection answer different questions."""
    facts = probe.facts
    key = facts.get('object')
    subject = probe.objects.get(key, {}) if isinstance(key, str) else {}
    if probe.port == 'sacrifice':
        if not a.cost or a.cost.sacrifice is None:
            return None
        eligible = compile_fragment(a.cost.sacrifice)(subject)
        if a.cost.sacrifice_token is None:
            return eligible
        token = compare_values('eq', facts.get('token'), a.cost.sacrifice_token, strict=True)
        return conjunction((eligible, token))
    if probe.port == 'selection':
        candidate = Candidate(subject, facts.get('actor'), facts.get('token'))
        return selection_result(a, [candidate], paid=True, mode=a.mode)
    port = a.trigger if probe.port == 'trigger' else a.output
    if not port:
        return None
    producer = probe.port == 'output'
    # The card owns the output or listens for the input. The other role is
    # independent and must remain unknown unless the example supplies it.
    obs = Observation(port.event, {**facts, 'source': 'self'} if producer else facts, probe.objects)
    return conjunction(
        (
            event_accepts(port.event, subject, projection if producer else None, token=facts.get('token')),
            obs.check(port, holder=facts.get('listener') if producer else 'self', producer=producer),
        )
    )


def verify(graph: ConditionalGraph, position: int, claim: Obligation) -> tuple[Finding, ...]:
    """Return unmet expectations, including unresolved evidence, scoped to this deck position."""
    branches = [a for a in graph.abilities if a.position == position and _matches(graph, a, claim)]
    supported = [b for b in branches if _has_facts(graph, b, claim)]
    if not supported:
        return (Finding('missing', f'Line {claim.line} lacks a branch matching {claim.match} with {claim.expect}'),)
    if claim.requires is not None:
        supported = [a for a in supported if a.requires == tuple(claim.requires)]
        if not supported:
            return (Finding('missing', f'Line {claim.line} lacks the required prior Events on {claim.match}'),)
    projection = claim.match.get('output')
    # candidate_events enumerates possible listeners before filtering the subject.
    # A printed token, a qualified path or a positive probe must supply that subject.
    if isinstance(projection, str) and not any(p.want and p.port == 'output' for p in claim.tests):
        witnessed = any(
            (b.output and b.output.event == projection)
            or any(t.maker == b.key for t in graph.tokens)
            or any(path.source.key == b.key and path.event == projection for path in graph.paths)
            for b in supported
        )
        if not witnessed:
            return (Finding('unknown', f'Line {claim.line} lacks a participant for {projection}'),)
    failures = []
    for i, probe in enumerate(claim.tests):
        # A sibling with the wrong restriction can still admit a forbidden
        # participant. Require the expected fields only for positive examples.
        choices = supported if probe.want else branches
        results = [_observe(a, probe, projection if isinstance(projection, str) else None) for a in choices]
        observed = True if True in results else None if None in results else False
        if observed is not probe.want:
            failures.append(
                Finding(
                    'unknown' if observed is None else 'contradiction',
                    f'Line {claim.line} {probe.port} example {i + 1} expected {probe.want}, observed {observed}',
                )
            )
    return tuple(failures)


def verify_payments(
    graph: ConditionalGraph,
    position: int,
    expected: list[list[tuple[int, str]]],
    *,
    holder: AbilityKey | None = None,
) -> tuple[Finding, ...]:
    """Check a closed set of lines, including multiplicity and which outputs share a price.

    Each inner list describes one payment and every result expected on the
    selected lines. Include payment Events such as tapping. Ignore numeric IDs
    so independently authored instruction orders can be compared.
    """
    if not expected or not all(expected):
        raise ValueError('Supply nonempty payment groups')
    lines = {line for group in expected for line, _ in group}
    groups: dict[ActionId, list[tuple[int, str]]] = {}
    prices: dict[ActionId, Cost] = {}
    for row in graph.abilities:
        if row.position != position or row.holder != holder or row.line not in lines or row.granted_by:
            continue
        port = row.output or row.activation
        if not port or not (row.cost or row.payment_id):
            continue
        if not row.payment_id or not row.cost or row.payment_id != row.action_id:
            return (Finding('contradiction', 'A paid branch lost its action or price'),)
        # Spree has a distinct price per mode. The casting receipt checks
        # each selection. A narrower sacrifice filter may refine a result.
        if not row.casting or row.casting.kind != 'spree':
            first = prices.setdefault(row.payment_id, row.cost)
            if first != row.cost and (row.payment_component or not result_price_matches(first, row.cost)):
                return (Finding('contradiction', 'One payment has inconsistent prices'),)
        groups.setdefault(row.payment_id, []).append((row.line, port.event))
    want = Counter(tuple(sorted(group)) for group in expected)
    actual = Counter(tuple(sorted(group)) for group in groups.values())
    if actual == want:
        return ()
    kind = 'contradiction' if actual - want else 'missing'
    return (Finding(kind, f'Payment groups missing {dict(want - actual)}, unexpected {dict(actual - want)}'),)


def verify_inventory(
    graph: ConditionalGraph, position: int, line: int, expected: list[tuple[str, str, str]]
) -> tuple[Finding, ...]:
    """Compare an independently enumerated line against its explicit Event receipts, including activation witnesses.

    Only use this for a closed line. Obligations separately test predicates, trigger
    alternatives and projected Events. Derived grants carry a different source.
    """
    actual = Counter(
        (port.event, port.subject, port.actor)
        for a in graph.abilities
        if a.position == position
        and a.line == line
        and not a.holder
        and not a.granted_by
        and (port := a.output or a.activation)
    )
    wanted = Counter(expected)
    if actual == wanted:
        if not actual and position in graph.incomplete:
            return (Finding('unknown', f'Line {line} has no confirmed coverage'),)
        return ()
    kind = 'contradiction' if actual - wanted else 'missing'
    return (Finding(kind, f'Line {line} missing {dict(wanted - actual)}, unexpected {dict(actual - wanted)}'),)


def verify_token_action(
    graph: ConditionalGraph,
    position: int,
    maker: Obligation,
    *,
    output: str,
    trigger: str | None = None,
    payments: tuple[str, ...] = (),
    mana: str | None = None,
) -> tuple[Finding, ...]:
    """Check one intrinsic token action with self payments or a self trigger.

    Negative probes apply to all equivalent routes. Each positive probe must
    have its own complete witness including the result on the same holder.
    """
    problems = verify(graph, position, maker)
    if problems:
        return problems
    if set(payments) - {'became-tapped', 'permanent-sacrificed'}:
        raise ValueError('Specify only tap and sacrifice of the token itself')
    price = (
        Cost(mana=mana, tap='became-tapped' in payments, sacrifice_self='permanent-sacrificed' in payments)
        if payments or mana
        else None
    )
    complete = set()
    for result in graph.abilities:
        out = result.output
        if result.position != position or not result.holder or result.granted_by or '-pay-' in result.branch:
            continue
        if not out or out.event != output or out.actor != 'you' or result.cost != price:
            continue
        if out.subject != ('self' if output == 'mana-produced' else 'player'):
            continue
        if (result.trigger and result.trigger.event) != trigger:
            continue
        if result.trigger and (result.trigger.subject != 'self' or result.trigger.actor != 'you'):
            continue
        if price is not None:
            if not result.payment_id:
                continue
            paid = Counter(
                (a.output.event, a.output.subject, a.output.actor)
                for a in graph.abilities
                if a.holder == result.holder
                and a.payment_id == result.payment_id
                and a.cost == price
                and a.output
                and '-pay-' in a.branch
            )
            if paid != Counter((event, 'self', 'you') for event in payments):
                continue
        complete.add(result.holder)

    witnesses = [
        a for a in graph.abilities if a.key in complete and _matches(graph, a, maker) and _has_facts(graph, a, maker)
    ]
    if witnesses and all(
        any(_observe(a, probe, 'token-created') is True for a in witnesses) for probe in maker.tests if probe.want
    ):
        return ()
    return (Finding('missing', f'Line {maker.line} lacks a token action with {payments} leading to {output}'),)
