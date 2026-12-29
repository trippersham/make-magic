"""Inspect compiled facts and ask about one assignment in the production Event graph.

Positions, holder keys and local result references belong to one snapshot. Compare
sources across snapshots by their printed identity, face, revision and citations.
No expectations or alternative interpretations of Oracle text enter the join.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from typing import Literal

from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.card_extraction import EXTRA_EVENTS
from pipeline.transforms.strategy.card_rules import Endpoint
from pipeline.transforms.strategy.conditional_edges import (
    CompiledGraph,
    Gap,
    Path,
    Source,
    candidate_events,
    compile_graph,
)
from pipeline.transforms.strategy.event_evidence import Ability, AbilityKey, ActionId
from pipeline.transforms.strategy.instructions import CardRecord

__all__ = [
    'CompiledGraph',
    'Gap',
    'Interaction',
    'Selector',
    'Source',
    'check_absence',
    'compile_graph',
    'inspect_card',
    'observe',
]


def inspect_card(card: dict, record: CardRecord | None, events: set[str]) -> CompiledGraph:
    """Use exactly the same producer construction on a single printed position."""
    if record and record.oracle_id != card.get('oracle_id'):
        raise ValueError('The record belongs to another card')
    return compile_graph([card], {record.oracle_id: record} if record else {}, events)


@dataclass(frozen=True)
class Selector:
    """Scope an operation by its citation and role. Omitted qualifiers leave siblings in scope."""

    position: int
    event: str | None = None
    line: int | None = None
    trigger: str | None = None
    trigger_subject: str | None = None
    subject: str | None = None
    actor: str | None = None
    origin: str | None = None
    source_line: int | None = None
    clause: str | None = None
    occurrence: int | None = None
    mode: str | None = None
    kind: str | None = None
    oracle_id: str | None = None
    face: str | None = None
    property_name: str | None = None
    holder: AbilityKey | None = None
    grant: AbilityKey | None = None
    payment: ActionId | None = None
    action: ActionId | None = None
    roll_range: tuple[int, int | None] | None = None
    optional: bool | None = None

    def matches(self, ability: Ability, port: Endpoint | None = None) -> bool:
        """Match a primary result, or one specific port on the same action."""
        if ability.position != self.position:
            return False
        out = port or ability.output
        trigger = ability.trigger
        return all(
            want is None or want == got
            for want, got in (
                (self.event, out and out.event),
                (self.optional, ability.optional),
                (self.line, ability.line),
                (self.trigger, trigger and trigger.event),
                (self.trigger_subject, trigger and trigger.subject),
                (self.subject, out and out.subject),
                (self.actor, out and out.actor),
                (self.origin, out and out.origin),
                (self.source_line, ability.source_id.line),
                (self.clause, ability.source_clause),
                (self.occurrence, ability.occurrence),
                (self.mode, ability.mode),
                (self.kind, ability.kind),
                (self.oracle_id, ability.oracle_id),
                (self.face, ability.card),
                (self.property_name, ability.property_name),
                (self.holder, ability.holder),
                (self.grant, ability.granted_by),
                (self.payment, ability.payment_id),
                (self.action, ability.action_id),
                (self.roll_range, ability.roll_range),
            )
        )


type SelectedObject = int | tuple[Literal['token', 'linked'], AbilityKey]
type Participant = SelectedObject | Literal['you', 'opponent']


@dataclass(frozen=True)
class _Assignment:
    deck: CompiledGraph
    source: Selector
    listener: Selector
    participant: Participant
    prior_object: SelectedObject | None


@dataclass(frozen=True)
class _Search:
    deck: CompiledGraph
    query: Selector
    required: tuple[Selector, ...]


@dataclass(frozen=True)
class Interaction:
    """Only an explicit negative predicate on every route can establish incompatibility."""

    status: Literal['supported', 'incompatible', 'unknown', 'missing', 'absence']
    witnesses: tuple[Path, ...] = ()
    unresolved: tuple[Path, ...] = ()
    excluded: tuple[Path, ...] = ()
    operations: tuple[Ability, ...] = ()
    _question: _Assignment | _Search | None = field(default=None, repr=False, compare=False)

    def verify(self) -> None:
        """Replay the question on its own snapshot. A Path alone carries no verdict."""
        question = self._question
        if isinstance(question, _Assignment):
            actual = observe(
                question.deck,
                question.source,
                question.listener,
                participant=question.participant,
                prior_object=question.prior_object,
            )
        elif isinstance(question, _Search):
            actual = check_absence(question.deck, question.query, required=question.required)
        elif self.status in ('missing', 'unknown') and not self.witnesses:
            return
        else:
            raise ValueError('Missing observation question')
        if actual != self:
            raise ValueError(f'Invalid evidence for {self.status}')


def _complete(deck: CompiledGraph, results: Iterable[Ability]) -> bool:
    """Check each cited supplier once, including shared earlier alternatives."""
    pending: list[Ability | None] = list(results)
    seen: set[AbilityKey] = set()
    while pending:
        result = pending.pop()
        if result is None or result.unqualified_target:
            return False
        if result.key in seen:
            continue
        seen.add(result.key)
        if any(
            g.position == result.position
            and (g.holder is None or g.holder == result.holder)
            and (not g.lines or result.line in g.lines)
            for g in deck.gaps
        ):
            return False
        pending.extend(deck.dependencies(result))
    return True


def check_absence(deck: CompiledGraph, query: Selector, *, required: tuple[Selector, ...]) -> Interaction:
    """Search a reviewed source line, retaining independent evidence for that scope.

    A global lack of paths says nothing about the existence of an operation.
    Search the compiled action, including ports with no listeners. Only
    the event may be absent. Independent results must attest to the scope
    and any participant qualifiers on the question.
    """
    if type(query.line) is not int or type(query.position) is not int or not required or not query.event:
        return Interaction('missing')
    if query.event not in EXTRA_EVENTS and query.event not in load_assets().events:
        return Interaction('missing')
    if not any(s.position == query.position and s.fingerprint and query.line in s.lines for s in deck.sources):
        return Interaction('missing')
    question = _Search(deck, query, required)
    present = tuple(a for a, p in deck.supplies if query.matches(a, p)) or deck.select(query)
    if present:
        return Interaction('supported', operations=present, _question=question)
    scope = replace(query, event=None)
    evidence = []
    for anchor in required:
        if (anchor.position, anchor.line) != (query.position, query.line) or not (anchor.event or anchor.property_name):
            return Interaction('missing')
        rows = deck.select(anchor)
        if not rows or not all(scope.matches(a) for a in rows):
            return Interaction('missing')
        evidence.extend(rows)
    scoped = deck.select(scope)
    uncertain = not _complete(deck, scoped)
    if query.event == 'became-target':
        uncertain |= any(not a.keyword_rule and a.targets is not False for a in scoped)
    return Interaction('unknown' if uncertain else 'absence', operations=tuple(evidence), _question=question)


def observe(
    deck: CompiledGraph,
    source: Selector,
    listener: Selector,
    *,
    participant: Participant,
    prior_object: SelectedObject | None = None,
) -> Interaction:
    """Test all producer and listener alternatives for a particular object or player.

    A player or token query can also name the object that determines its controller or owner.
    Retain only the requested negative evidence during the ordinary traversal.
    An unenumerated assignment is unresolved, never a negative witness.
    """
    positions = [source.position, listener.position]
    if prior_object is not None and not isinstance(participant, (str, tuple)):
        return Interaction('missing')
    for item in (participant, prior_object):
        if isinstance(item, int):
            positions.append(item)
        elif isinstance(item, tuple):
            if item[0] == 'linked':
                maker = deck._makers.get(item[1])
                if not maker or not maker.output or not maker.output.is_battlefield_entry:
                    return Interaction('missing')
            elif not any(item == ('token', t.maker) for t in deck.tokens):
                return Interaction('missing')
        elif item not in ('you', 'opponent', None):
            return Interaction('missing')
    selected = ('printed', prior_object) if isinstance(prior_object, int) else prior_object
    # Removing one citation does not renumber the other source positions.
    cited = {source.position for source in deck.sources if source.fingerprint}
    if any(type(i) is not int or i < 0 or i not in cited for i in positions):
        return Interaction('missing')
    producers = [(a, p) for a, p in deck.supplies if source.matches(a, p)]
    targets = [a for a in deck.select(listener) if a.trigger]
    if not targets:
        return Interaction('missing')

    def applies(path: Path) -> bool:
        if path.source.position != source.position or path.target.position != listener.position:
            return False
        if selected is not None and path.prior_object != selected:
            return False
        if isinstance(participant, int):
            if path.position != participant:
                return False
        elif isinstance(participant, tuple):
            if path.participant != participant:
                return False
        elif path.player_role != participant:
            return False
        return source.matches(path.source, path.producer) and listener.matches(path.target)

    rejected: list[Path] = []
    uncertain: list[Path] = []

    def record(path: Path, result: bool | None) -> None:
        if applies(path):
            (uncertain if result is None else rejected).append(path)

    graph = deck.traverse(on_failure=record, player=participant if isinstance(participant, str) else None)
    hits = tuple(p for p in graph.paths if applies(p))
    pending = tuple(uncertain) + tuple(p for p in graph.unresolved if applies(p))
    excluded = tuple(rejected)
    question = _Assignment(deck, source, listener, participant, prior_object)
    if hits:
        return Interaction('supported', hits, pending, excluded, _question=question)
    if not producers:
        return Interaction('missing', unresolved=pending)
    pairs = [(a, p, b) for a, p in producers for b in targets if b.trigger and b.trigger.event in candidate_events(p)]
    covered = pairs and all(
        any(path.source is a and path.producer is p and path.target is b for path in excluded) for a, p, b in pairs
    )
    if (
        pending
        or not covered
        or any(i in deck.incomplete for i in positions)
        or not _complete(deck, (a for path in excluded for a in (path.source, path.target)))
    ):
        return Interaction('unknown', unresolved=pending, excluded=excluded)
    return Interaction('incompatible', excluded=excluded, _question=question)
