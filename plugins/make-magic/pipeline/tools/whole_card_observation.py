"""Ask reviewed whole-card questions against one compiled graph.

Only reviewed references travel between snapshots. The returned operations and replayable
receipts belong to this graph, including every local payment and holder key.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import KW_ONLY, dataclass, replace
from functools import wraps
from typing import Literal

from pydantic import PositiveInt, TypeAdapter, ValidationError

from pipeline.transforms.strategy import benchmark_contract as contract
from pipeline.transforms.strategy import casting_payments, regulations
from pipeline.transforms.strategy.card_rules import Endpoint
from pipeline.transforms.strategy.cel_predicates import conjunction
from pipeline.transforms.strategy.event_evidence import Ability, Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import (
    CompiledGraph,
    Interaction,
    Selector,
    Source,
    check_absence,
    observe,
)
from pipeline.transforms.strategy.mana_rules import Symbol
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.provision_permissions import PermissionFacts, ProposedAction
from pipeline.transforms.strategy.provision_regulation import ActivationLimit
from pipeline.transforms.strategy.regulation_discovery import LandRegulation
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


@dataclass(frozen=True)
class RegulationRef:
    """Identify a rule by its printed source and disposition, independently of Event ports."""

    oracle_id: str
    face: str
    line: int
    operation: Literal['cast', 'activate', 'play-land']
    role: str
    _: KW_ONLY
    clause: str | None = None
    occurrence: int | None = None
    holder: Ref | None = None
    grant: Ref | None = None


_REGULATION_ROLES = {
    'cast': {
        'allow-origin',
        'allow-timing',
        'prohibit',
        'prohibit-mana',
        'allow-immediate',
        'allow-generic-contribution',
    },
    'activate': {'prohibit', 'activation-limit'},
    'play-land': {'additional-plays', 'from-top', 'allow-origin'} if CANONICAL else {'additional-plays', 'from-top'},
}


def _governs(route: regulations.Regulation | LandRegulation, ref: RegulationRef) -> bool:
    """An allowance and access to a zone answer different questions about a play."""
    if isinstance(route, LandRegulation):
        return ref.operation == route.operation and ref.role == route.role
    if isinstance(route.rule, ActivationLimit):
        return ref.role == 'activation-limit'
    return route.rule.operation == ref.operation and route.rule.disposition.kind == ref.role


def _regulation(
    graph: CompiledGraph, ref: RegulationRef, price: Ref | None, action: regulations.Action | None = None
) -> tuple[regulations.Regulation | LandRegulation, tuple[Ability, ...]]:
    """Find the same issuer from both directions. An empty lookup cannot exclude a proposal."""
    if (
        ref.role not in _REGULATION_ROLES.get(ref.operation, ())
        or type(ref.line) is not int
        or ref.line < 1
        or (ref.occurrence is not None and (type(ref.occurrence) is not int or ref.occurrence < 1))
        or any(parent is not None and not isinstance(parent, Ref) for parent in (ref.holder, ref.grant))
        or (action is not None and action.kind != ref.operation)
        or (price is not None and ref.role != 'allow-origin')
    ):
        raise _Unresolved('invalid')
    source = _source(graph, ref.oracle_id, ref.face)
    if ref.line not in source.lines:
        raise _Unresolved('missing')
    scope = _Scope(
        source.position,
        oracle_id=ref.oracle_id,
        face=ref.face,
        source_line=ref.line,
        clause=ref.clause,
        occurrence=ref.occurrence,
        holder=_resolve(graph, ref.holder)[1].key if ref.holder else None,
        grant=_resolve(graph, ref.grant)[1].key if ref.grant else None,
    )
    routes = [
        r
        for r in graph.discover_regulations(action)
        if isinstance(r, (regulations.Regulation, LandRegulation)) and scope.matches(r.edge) and _governs(r, ref)
    ]
    if not routes:
        if any(
            g.position == source.position
            and (not g.lines or ref.line in g.lines)
            and (g.holder is None or g.holder == scope.holder)
            for g in graph.gaps
        ):
            raise _Unresolved('unsupported')
        raise _Unresolved('missing')
    if len(routes) != 1:
        raise _Unresolved('invalid')
    (route,) = routes
    edge = route.edge
    if not any(a is edge for a in graph.abilities) or not any(
        r.edge is edge and r == route for r in graph.discover_regulations(source=edge)
    ):
        raise _Unresolved('missing')
    if price is None:
        return route, (edge,)
    _, component = _resolve(graph, price)
    if (
        not isinstance(route, regulations.Regulation)
        or route.origin_price is None
        or not any(p is component for p in graph.payment_components)
    ):
        raise _Unresolved('missing')
    if component.source_id != edge.source_id or component.payment_id != route.origin_price:
        raise _Unresolved('invalid')
    return route, (edge, component)


@_question
def discover_regulation(graph: CompiledGraph, ref: RegulationRef, *, price: Ref | None = None) -> Decision:
    """Witness an offer or restriction, optionally with its exact printed price component."""
    _, evidence = _regulation(graph, ref, price)
    return Decision('compatible', evidence)


@_question
def land_eligibility(
    graph: CompiledGraph,
    ref: RegulationRef,
    action: ProposedAction,
    card: Member,
    facts: PermissionFacts,
    *,
    charge_counters: int | None = None,
) -> Decision:
    """Test the reviewed grant on the supplied occurrence. Preserve missing rules and missing facts separately."""
    if ref.operation != 'play-land' or action.kind != ref.operation:
        raise _Unresolved('invalid')
    route, evidence = _regulation(graph, ref, None)
    if not isinstance(route, LandRegulation) or route.bound is None:
        raise _Unresolved('unsupported')
    try:
        result = route.evaluate(graph, action, card, facts, charge_counters=charge_counters)
    except (ValueError, IndexError) as exc:
        raise _Unresolved('invalid') from exc
    return Decision('unknown' if result is None else 'conditional' if result else 'incompatible', evidence)


def _bind(
    graph: CompiledGraph,
    ref: RegulationRef,
    action: regulations.Action,
    source: regulations.Source,
    price: Ref | None,
    prior: int | None,
) -> tuple[regulations.Decision, tuple[Ability, ...]]:
    route, evidence = _regulation(graph, ref, price, action)
    if not isinstance(route, regulations.Regulation):
        raise _Unresolved('unsupported')
    try:
        decision = route.bind(graph, action, source)
    except ValueError as exc:
        raise _Unresolved('invalid') from exc
    if prior is not None and (decision.limit is None or type(prior) is not int or prior < 0):
        raise _Unresolved('invalid')
    return decision, evidence


@_question
def regulation_eligibility(
    graph: CompiledGraph,
    ref: RegulationRef,
    action: regulations.Action,
    source: regulations.Source,
    *,
    prior: int | None = None,
    mana_spent: int | None = None,
    price: Ref | None = None,
) -> Decision:
    """Check this rule alone. A conditional answer consumes neither a use nor a payment."""
    decision, evidence = _bind(graph, ref, action, source, price, prior)
    if mana_spent is not None and (type(mana_spent) is not int or mana_spent < 0):
        return Decision('invalid', evidence)
    result = decision.permits(prior=prior, mana_spent=mana_spent)
    return Decision('unknown' if result is None else 'conditional' if result else 'incompatible', evidence)


def _verify_producers(
    graph: CompiledGraph,
    native: Ability,
    spell: Observation,
    units: Sequence[casting_payments.Unit],
    extras: Sequence[Observation],
) -> None:
    """Only a resolved proposal can contradict the expected mechanic.

    The reviewed face already identifies the native cast. A payment Event
    must identify its own component, including when used in lieu of mana.
    Leave competing prices and ordinary or hidden mana to the allocator.
    """

    def verify(observation: Observation, producer: Ability) -> None:
        if (
            observation.producer_key not in (None, producer.key)
            or observation.action not in (None, producer.source_id)
            or observation.cause not in (None, producer.source_id)
            or observation.facts.get('source', producer.object_id) != producer.object_id
        ):
            raise _Unresolved('invalid')

    verify(spell, native)
    components = graph.payment_components
    for payment in (*units, *extras):
        if not isinstance(payment, Observation):
            continue
        key = payment.producer_key
        if key is None or not any(a.key == key for a in graph.abilities):
            raise _Unresolved('missing')
        matches = [p for p in components if p.key == key]
        if len(matches) != 1:
            raise _Unresolved('invalid')
        verify(payment, matches[0])


@_question
def proposed_cast(
    graph: CompiledGraph,
    ref: RegulationRef,
    action: regulations.Cast,
    source: regulations.Source,
    spell: Observation,
    units: Sequence[casting_payments.Unit],
    *,
    price: Ref,
    extras: Sequence[Observation],
    timing: bool | None,
    prior: int | None = None,
    others: Sequence[tuple[regulations.Decision, int | None]] = (),
    bans: Sequence[regulations.BanEvidence] = (),
) -> Decision:
    """Test an allocation through one paid origin. Even a permitted proposal emits no Event.

    Include the other bound rules for this exact proposal and their prior counts.
    An empty extras sequence explicitly declines payment. An alternative free
    route cannot witness use of the reviewed grant. The evidence includes
    the issuer, price component and native spell being proposed. Supply the
    reviewed card's Oracle identity and face name in the pending object's
    characteristics. A local slot may identify another card in a new build.
    Origin permission still requires priority for an ordinary cast.
    """
    if (
        ref.role != 'allow-origin'
        or not isinstance(action, regulations.Cast)
        or not isinstance(price, Ref)
        or spell.event != 'spell-cast'
        or spell.completed
    ):
        return Decision('invalid')
    selected, evidence = _bind(graph, ref, action, source, price, prior)
    decisions = [selected, *(d for d, _ in others)]
    if any(d.action is not action for d in decisions):
        return Decision('invalid', evidence)
    if any(
        not route.printed_flash and not any(d.regulation.edge is route.edge for d in decisions)
        for route in graph.regulations_for(action)
    ):
        return Decision('missing', evidence)
    card = spell.objects.get(action.subject, {})
    oracle_id, face = card.get('oracle_id'), card.get('name')
    if not oracle_id or not face:
        return Decision('missing', evidence)
    _, native = _resolve(graph, Ref(oracle_id, face, 0, 'spell-cast'), ports=True)
    if native.object_id != action.subject:
        return Decision('invalid', evidence)
    evidence = (*evidence, native)
    _verify_producers(graph, native, spell, units, extras)
    counts = [(d, n) for d, n in ((selected, prior), *others) if n is not None]
    try:
        assessment = casting_payments.assess(
            graph,
            action,
            decisions,
            spell,
            units,
            timing=timing,
            prior=counts,
            extras=extras,
            bans=bans,
        )
    except ValueError:
        return Decision('invalid', evidence)
    if not any(extra.producer_key == evidence[1].key for extra in extras):
        return Decision('incompatible', evidence)
    # A flash grant can supply an alternative window, never priority.
    result = conjunction((assessment.permitted, action.priority))
    return Decision('unknown' if result is None else 'compatible' if result else 'incompatible', evidence)
