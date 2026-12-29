"""Ask reviewed whole-card questions against one compiled graph.

Only Ref travels between snapshots. The returned operations and replayable
receipts belong to this graph, including every local payment and holder key.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import KW_ONLY, dataclass, replace
from functools import wraps
from typing import Literal

from pydantic import PositiveInt, TypeAdapter, ValidationError

from pipeline.transforms.strategy import benchmark_contract as contract
from pipeline.transforms.strategy.card_rules import Endpoint
from pipeline.transforms.strategy.event_evidence import Ability
from pipeline.transforms.strategy.graph_observation import (
    CompiledGraph,
    Interaction,
    Selector,
    Source,
    check_absence,
    observe,
)
from pipeline.transforms.strategy.mana_rules import Symbol
from pipeline.transforms.strategy.token_rules import RuleId

type ReplacementRole = Literal['cause', 'original', 'replacement', 'modifier']
type Status = Literal[
    'compatible', 'incompatible', 'conditional', 'unknown', 'absent', 'invalid', 'unsupported', 'missing'
]


@dataclass(frozen=True)
class Ref:
    """A reviewed result or port. Line zero addresses native supplies only.

    A missing holder or grant means exactly none. Use '*' for any.
    Identify a choice by its reviewed clause and role (e.g. rule).
    Local mode labels are accepted only to diagnose invalid questions.
    Qualify sibling results by their compiled grant, production or replacement
    role. An ordinary result without replacement evidence has neither role.
    """

    oracle_id: str
    face: str
    line: int
    event: str
    _: KW_ONLY
    clause: str | None = None
    occurrence: int | None = None
    mode: str | None = None
    rule: str | None = None
    subject: str | None = None
    actor: str | None = None
    trigger: str | None = None
    origin: str | None = None
    holder: Ref | Literal['*'] | None = None
    grant: Ref | Literal['*'] | None = None
    granted_keyword: RuleId | None = None
    grant_amount: int | None = None
    granted_type: str | None = None
    mana_symbol: Symbol | None = None
    replacement_role: ReplacementRole | None = None


_RESULT = TypeAdapter(tuple[RuleId | None, PositiveInt | None, Symbol | None, ReplacementRole | None])
_GRANTED_TYPE = TypeAdapter(Endpoint.model_fields['granted_type'].rebuild_annotation())


@dataclass(frozen=True)
class _Scope(Selector):
    """Keep the reviewed scope when the consumer removes the event to check anchors."""

    rule: str | None = None
    any_holder: bool = False
    any_grant: bool = False
    granted_keyword: RuleId | None = None
    grant_amount: int | None = None
    granted_type: str | None = None
    mana_symbol: Symbol | None = None
    replacement_role: ReplacementRole | None = None

    def matches(self, ability: Ability, port: Endpoint | None = None) -> bool:
        out = port or ability.output
        return (
            (self.any_holder or ability.holder == self.holder)
            and (self.any_grant or ability.granted_by == self.grant)
            and (self.rule is None or ability.rule == self.rule)
            and super().matches(ability, port)
            and all(
                want is None or want == got
                for want, got in (
                    (self.granted_keyword, out and out.granted_keyword),
                    (self.grant_amount, out and out.grant_amount),
                    (self.granted_type, out and out.granted_type),
                    (self.mana_symbol, ability.production and ability.production.symbol),
                    (self.replacement_role, ability.replacement and ability.replacement.role),
                )
            )
        )


@dataclass(frozen=True)
class Decision:
    """A finding about the requested evidence, independent of any score."""

    status: Status
    operations: tuple[Ability, ...] = ()
    receipt: Interaction | None = None


class _Unresolved(Exception):
    def __init__(self, status: Status):
        self.status: Status = status


def _question[**P](ask: Callable[P, Decision]) -> Callable[P, Decision]:
    """Stop at the first unresolved reference, including nested holders and grants."""

    @wraps(ask)
    def answer(*args: P.args, **kwargs: P.kwargs) -> Decision:
        try:
            return ask(*args, **kwargs)
        except _Unresolved as exc:
            return Decision(exc.status)

    return answer


def _source(graph: CompiledGraph, oracle_id: str, face: str) -> Source:
    matches = [s for s in graph.sources if (s.oracle_id, s.face) == (oracle_id, face)]
    if not matches or not matches[0].fingerprint:
        raise _Unresolved('missing')
    if len(matches) != 1:
        raise _Unresolved('invalid')
    return matches[0]


def _selector(graph: CompiledGraph, ref: Ref) -> Selector:
    source = _source(graph, ref.oracle_id, ref.face)
    if not ref.event or type(ref.line) is not int or ref.line < 0 or ref.mode is not None:
        raise _Unresolved('invalid')
    try:
        _RESULT.validate_python(
            (ref.granted_keyword, ref.grant_amount, ref.mana_symbol, ref.replacement_role), strict=True
        )
        _GRANTED_TYPE.validate_python(ref.granted_type, strict=True)
    except ValidationError as exc:
        raise _Unresolved('invalid') from exc
    if (
        (ref.granted_keyword is not None and ref.event != 'ability-granted')
        or (ref.grant_amount is not None and ref.granted_keyword is None)
        or (ref.granted_type is not None and ref.event != 'type-granted')
        or (ref.mana_symbol is not None and ref.event != 'mana-produced')
    ):
        raise _Unresolved('invalid')
    for parent in (ref.holder, ref.grant):
        if parent is not None and parent != '*' and not isinstance(parent, Ref):
            raise _Unresolved('invalid')
    if ref.line and ref.line not in source.lines:
        raise _Unresolved('missing')
    return _Scope(
        source.position,
        ref.event,
        line=ref.line,
        oracle_id=ref.oracle_id,
        face=ref.face,
        clause=ref.clause,
        occurrence=ref.occurrence,
        rule=ref.rule,
        subject=ref.subject,
        actor=ref.actor,
        trigger=ref.trigger,
        origin=ref.origin,
        holder=_resolve(graph, ref.holder)[1].key if isinstance(ref.holder, Ref) else None,
        grant=_resolve(graph, ref.grant)[1].key if isinstance(ref.grant, Ref) else None,
        any_holder=ref.holder == '*',
        any_grant=ref.grant == '*',
        granted_keyword=ref.granted_keyword,
        grant_amount=ref.grant_amount,
        granted_type=ref.granted_type,
        mana_symbol=ref.mana_symbol,
        replacement_role=ref.replacement_role,
    )


def _resolve(graph: CompiledGraph, ref: Ref, *, ports: bool = False) -> tuple[Selector, Ability]:
    """Reject ambiguous identities. A secondary port must still have its owner."""
    query = _selector(graph, ref)
    rows = graph.select(query) if ref.line else ()
    if ports:
        # A primary and its port attest to one owner. A detached port or
        # another matching owner must not hide behind the first hit.
        supplies = graph.supplies if ref.line else graph.native
        owners = tuple(a for a, port in supplies if query.matches(a, port))
        if len(owners) > 1 or (rows and owners and rows[0] is not owners[0]):
            raise _Unresolved('invalid')
        if owners and ref.line and not any(owners[0] is a for a in graph.abilities):
            raise _Unresolved('missing')
        rows = rows or owners
    if not rows:
        for gap in graph.gaps:
            if (
                gap.position == query.position
                and (not gap.lines or ref.line in gap.lines)
                and (gap.holder is None or gap.holder == query.holder)
            ):
                raise _Unresolved('unsupported')
        raise _Unresolved('missing')
    if len(rows) != 1:
        raise _Unresolved('invalid')
    edge = rows[0]
    return replace(query, mode=edge.mode), edge


@_question
def operation(graph: CompiledGraph, ref: Ref) -> Decision:
    """Inspect an operation independently of whether a listener exists."""
    _, edge = _resolve(graph, ref, ports=True)
    return Decision('compatible', (edge,))


@_question
def restriction(graph: CompiledGraph, ref: Ref, qualifies: Callable[[Ability], bool | None]) -> Decision:
    """Apply an independent check, e.g. graph.participants(...).possible."""
    query, edge = _resolve(graph, ref)
    result = contract.restriction(graph, query, qualifies)
    return Decision(_FINDINGS[result], (edge,))


_FINDINGS: dict[contract.Finding, Status] = {
    'supported': 'compatible',
    'mismatch': 'incompatible',
    'unknown': 'unknown',
    'missing': 'missing',
}


# These are the public dependency_roles keys accepted by this adapter.
# A typo in a prohibited role must never turn an empty lookup into evidence.
_ROLES = {
    'after',
    'choice',
    'created-by',
    'dealer',
    'payment',
    'recipient',
    'subject',
    'trigger',
    'controller',
    'controller-before-move',
    'owner',
    'source-exile',
    'partner-exile',
}


@_question
def dependency(
    graph: CompiledGraph,
    result: Ref,
    prior: Ref,
    *,
    required: bool = True,
    role: str | None = None,
) -> Decision:
    """Require necessity or prohibit even an alternative direct supplier.

    A price component has a compiled payment identity. A 'payment' role
    instead names a decision to accept an optional result as payment.
    """
    query, edge = _resolve(graph, result)
    supplier, evidence = _resolve(graph, prior)
    pair = (edge, evidence)
    if role == 'price':
        if evidence not in graph.payment_components or evidence.payment_id is None:
            return Decision('missing', pair)
        if edge.payment_id is None:
            return Decision('unknown', pair)
        linked = edge.payment_id == evidence.payment_id
    elif required and role is None:
        return Decision(_FINDINGS[contract.dependency(graph, query, supplier)], pair)
    else:
        if role is not None and role not in _ROLES:
            return Decision('invalid', pair)
        group = graph.dependency_roles(edge).get(role, ()) if role is not None else graph.dependencies(edge)
        if None in group:
            return Decision('unknown', pair)
        matches = (a is evidence for a in group)
        linked = bool(group) and (all(matches) if required else any(matches))
    return Decision('compatible' if linked is required else 'incompatible', pair)


@_question
def absence(graph: CompiledGraph, query: Ref, *, required: tuple[Ref, ...]) -> Decision:
    """Only the consumer can close the reviewed scope against independent anchors."""
    anchors = tuple(_resolve(graph, anchor) for anchor in required)
    if len({edge.key for _, edge in anchors}) != len(anchors):
        return Decision('invalid')
    search = _selector(graph, query)
    selectors = tuple(selector for selector, _ in anchors)
    receipt = check_absence(graph, search, required=selectors)
    receipt.verify()
    if receipt.status == 'absence':
        return Decision('absent', receipt.operations, receipt)
    if receipt.status == 'supported':
        _, owner = _resolve(graph, query, ports=True)
        if len(receipt.operations) != 1 or receipt.operations[0] is not owner:
            return Decision('invalid')
        # check_absence returns early for presence. The actual maker or
        # issuer can corroborate a hit, but cannot prove a child's absence.
        scope = replace(search, event=None)
        parents = (owner.holder, owner.granted_by)
        if any(edge.key not in parents and not scope.matches(edge) for _, edge in anchors):
            return Decision('missing')
        return Decision('compatible', receipt.operations, receipt)
    return Decision(receipt.status, receipt.operations, receipt)


@_question
def interaction(
    graph: CompiledGraph,
    source: Ref,
    listener: Ref,
    *,
    participant: tuple[str, str] | Literal['you', 'opponent'],
    prior_object: tuple[str, str] | None = None,
) -> Decision:
    """Keep positive, excluded and unresolved paths on the actual assignment."""
    producer, edge = _resolve(graph, source, ports=True)
    target, heard = _resolve(graph, listener)
    selected = _source(graph, *participant).position if isinstance(participant, tuple) else participant
    prior = _source(graph, *prior_object).position if prior_object else None
    receipt = observe(graph, producer, target, participant=selected, prior_object=prior)
    receipt.verify()
    paths = (*receipt.witnesses, *receipt.excluded, *receipt.unresolved)
    if any(p.source is not edge or p.target is not heard for p in paths):
        return Decision('invalid', (edge, heard), receipt)
    if receipt.status == 'supported':
        conditional = all(p.conditions or p.source.restrictions or p.target.restrictions for p in receipt.witnesses)
        return Decision('conditional' if conditional else 'compatible', (edge, heard), receipt)
    if receipt.status == 'absence':
        raise ValueError('An assignment cannot establish absence')
    return Decision(receipt.status, (edge, heard), receipt)
