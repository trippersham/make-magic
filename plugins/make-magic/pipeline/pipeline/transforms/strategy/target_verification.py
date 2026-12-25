"""Check direct targeting of a printed listener against independently reviewed source actions."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Literal

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy.card_rules import Endpoint
from pipeline.transforms.strategy.conditional_edges import ConditionalGraph, Path
from pipeline.transforms.strategy.event_evidence import Ability, Observation
from pipeline.transforms.strategy.instructions import CardRecord, Instructions
from pipeline.transforms.strategy.semantic_verification import Obligation, verify
from pipeline.transforms.strategy.targeting import assignments, relative, selections

type Citation = tuple[int, int]
type Verdict = Literal['positive', 'false_positive', 'absence', 'incompatible', 'missing', 'unknown']


@dataclass(frozen=True)
class ClosedSource:
    """The reviewer excludes permanent selection and names the evidence that must survive.

    A spell can target a player or a card in another zone. Its authored targets
    flag must still agree. Use None for a keyword or static grant without a flag.
    """

    targets: bool | None
    required: tuple[Obligation, ...]


def _cites(a: Ability, citation: Citation) -> bool:
    return (a.position, a.source_id.line) == citation and not (a.holder or a.granted_by or a.created_by)


def _conflict(a: Ability, port: Endpoint, b: Ability, opposing: bool) -> bool:
    """Require an explicit controller mismatch or a failed listener guard on every assignment."""
    need = b.trigger
    assert need
    if port.subject != 'deck' or port.actor == 'either' or port.origin not in (None, 'battlefield'):
        return False
    if need.actor not in ('either', relative(port.actor, opposing)):
        return True
    roles = list(assignments(a, port, b, need, owner='you', opposing=opposing))
    for role in roles:
        facts = dict(role.facts(a.object_id), actor=role.controller, object=b.object_id, origin='battlefield')
        if (
            role.external
            or not role.kind
            or Observation(port.event, facts, {}).check(need, holder=b.object_id) is not False
        ):
            return False
    return bool(roles)


def verify_target(
    graph: ConditionalGraph,
    records: Mapping[str, CardRecord],
    source: Citation,
    listener: Citation,
    *,
    expected: bool,
    opposing: bool = False,
    closed: ClosedSource | None = None,
) -> Verdict:
    """Use (position, source line) citations and the same records and perspective as the graph."""

    def matches(p: Path) -> bool:
        return (
            p.event == 'became-target'
            and p.participant == ('printed', listener[0])
            and _cites(p.source, source)
            and _cites(p.target, listener)
        )

    sources = [a for a in graph.abilities if _cites(a, source)]
    listeners = [b for b in graph.abilities if _cites(b, listener) and b.trigger and b.trigger.event == 'became-target']
    hits = [p for p in graph.paths if matches(p)]
    if hits and expected is False:
        return 'false_positive'
    if not sources or not listeners or not isinstance(expected, bool):
        return 'missing'
    if hits:
        return (
            'positive'
            if any(
                p.source in sources
                and p.target in listeners
                and p.source.action_id
                and p.target.action_id
                and p.target.output
                and p.targeting
                and p.targeting.kind
                and not p.targeting.external
                and p.targeting.opposing_source == opposing
                and p.targeting.object_controller == 'you'
                for p in hits
            )
            else 'unknown'
        )
    if any(matches(p) for p in graph.unresolved):
        return 'unknown'
    if expected:
        return 'missing'

    # A partial card can have complete, independent lines. Only the cited
    # instruction and its results can attest to a negative on this pair.
    for a in sources + listeners:
        record = records.get(a.oracle_id or '')
        if not record or not a.action_id or (a.declaration is None and not isinstance(record.packet, Instructions)):
            return 'missing'
        disputed = {line for g in graph.source_gaps if g.position == a.position for line in g.lines}
        if a.unqualified_target or {a.line, a.source_id.line}.intersection(disputed):
            return 'unknown'
    ports = [
        (a, port) for a in sources for port in (a.output, *selections(a)) if port and port.event == 'became-target'
    ]
    if ports:
        if closed:
            return 'unknown'
        return (
            'incompatible'
            if all(_conflict(a, port, b, opposing) for a, port in ports for b in listeners)
            else 'unknown'
        )
    if not closed or not closed.required:
        return 'missing'

    pos, line = source
    packet = records[sources[0].oracle_id or ''].packet
    if isinstance(packet, ac.Extraction):
        declarations = [a for a in packet.abilities if a.line == line]
        if len(declarations) != 1 or any(a.declaration != declarations[0] for a in sources):
            return 'unknown'
        owner = declarations[0]
        targeting = bool(owner.targets) if isinstance(owner, ac.Selecting) else None
        if targeting is not closed.targets or any(
            a.targets is not targeting for a in sources if a.output and not a.cost
        ):
            return 'unknown'
        identity = sources[0].action_id
    elif isinstance(packet, Instructions):
        instructions = [(i, ins) for i, ins in packet.numbered() if ins.line == line]
        if len(instructions) != 1:
            return 'unknown'
        index, action = instructions[0]
        if closed.targets is None and not action.keyword and (action.kind or action.trigger or action.cost):
            return 'unknown'
        if action.targets is not closed.targets:
            return 'unknown'
        identity = (pos, index)
    else:
        return 'unknown'
    if any(a.action_id != identity or a.line != line or a.trigger != sources[0].trigger for a in sources):
        return 'unknown'
    # A grant or a derived holder can reuse the same local line number.
    printed = replace(graph, abilities=tuple(sources))
    for claim in closed.required:
        # Changing another action's targets has no independent output. Require
        # the explicit null and the reviewed stack operation on that same branch.
        response = claim.match.get('output', '') is None and claim.expect.get('response.operation')
        if claim.line != line or not (claim.match.get('output') or response) or verify(printed, pos, claim):
            return 'missing'
    return 'absence'
