"""Join Event producers to listeners on the same participant, without a board or model.

The rows are static *possibilities*. An edge says what a card can supply
under the cited conditions. It never asserts that a spell resolved, an
activation was paid for, or a strategy is reachable in a particular game.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from pipeline.transforms.strategy.bindings import conjunction
from pipeline.transforms.strategy.card_extraction import EXTRA_EVENTS, card_input, fresh
from pipeline.transforms.strategy.card_rules import CardRecord, Endpoint
from pipeline.transforms.strategy.fragments import compile_fragment

# These restrictions belong to the Event regardless of which ability supplies it.
_NATIVE_EVENTS = {
    'land-enters-battlefield': 't:land',
    'creature-enters-battlefield': 't:creature',
    'artifact-enters': 't:artifact',
    'creature-attacks': 't:creature',
    'spell-cast': '-t:land',
}
_PERMANENT = '(t:land or t:creature or t:artifact or t:enchantment or t:battle or t:planeswalker)'
_EVENT_TYPES = {
    **_NATIVE_EVENTS,
    'spell-copied': '-t:land',
    'spell-on-stack': '-t:land',
    **dict.fromkeys(
        (
            'became-tapped',
            'untap',
            'permanent-enters-battlefield',
            'permanent-sacrificed',
            'permanent-leaves-battlefield',
            'permanent-dies',
        ),
        _PERMANENT,
    ),
}


@dataclass(frozen=True)
class Ability:
    """One branch on a specific holder. Two instances with the same Oracle ID stay distinct."""

    card: str
    position: int
    line: int
    branch: str
    evidence: str
    oracle_id: str | None
    trigger: Endpoint | None = None
    output: Endpoint | None = None
    conditions: tuple[str, ...] = ()

    @property
    def key(self) -> tuple[int, int, str]:
        """Identity within this deck, independent of endpoint payloads."""
        return self.position, self.line, self.branch


@dataclass(frozen=True)
class Path:
    """The subject can be a fetched land, the holder itself, a player or a new token."""

    source: Ability
    target: Ability
    event: str
    subject: str
    position: int | None
    producer: Endpoint
    listener: Endpoint


@dataclass(frozen=True)
class ConditionalGraph:
    """Keep positive evidence separate from unresolved membership and missing source data."""

    paths: tuple[Path, ...] = ()
    unresolved: tuple[Path, ...] = ()
    incomplete: tuple[int, ...] = ()
    abilities: tuple[Ability, ...] = ()

    def downstream(self, path: Path) -> tuple[Path, ...]:
        """Follow the very same branch, even when its holder has other outputs."""
        return tuple(next_path for next_path in self.paths if next_path.source.key == path.target.key)


@dataclass
class Observation:
    """One bound Event. The caller chooses the listener for each branch independently.

    A supplied occurrence can carry characteristics at resolution or additional
    participant slots. The static deck walk only supplies facts it can establish.
    """

    event: str
    facts: dict[str, Any]
    objects: dict[str, dict]
    resolution: dict[str, dict] | None = None

    def check(self, port: Endpoint, *, holder: str, producer: bool = False) -> bool | None:
        """Return True only when all predicates hold on the same subject."""
        if port.event != self.event:
            return False
        facts = {**self.facts, 'listener': holder}
        obj = facts.get('object')
        results: list[bool | None] = []
        if port.subject in ('self', 'other'):
            owner = facts.get('source') if producer else holder
            known = all(isinstance(v, str) and v.strip() for v in (obj, owner))
            results.append((obj == owner) == (port.subject == 'self') if known else None)
        for key, required in (
            ('actor', port.actor),
            ('origin', port.origin),
            ('ordinal', port.ordinal),
            ('token', port.token),
        ):
            if required is None or required == 'either':
                continue
            actual = facts.get(key)
            results.append(actual == required if type(required) is type(actual) else None)
        snapshot = self.resolution if port.snapshot == 'resolution' else self.objects
        subject = (snapshot or {}).get(obj, {}) if isinstance(obj, str) else {}
        results.append(compile_fragment(port.fragment)(subject))
        results.extend(guard.check(facts, self.objects, self.resolution) for guard in port.guards)
        return conjunction(results)


def _native(card: dict, position: int) -> Iterator[tuple[Ability, Endpoint]]:
    """Normal use of a printed object. A search or a stack copy is a different producer."""
    types = card.get('type_line') or ''
    if '//' in types or card.get('card_faces'):
        return
    for event, fragment in {**_NATIVE_EVENTS, 'permanent-enters-battlefield': _PERMANENT}.items():
        if compile_fragment(fragment)(card):
            yield (
                Ability(card['name'], position, 0, event, types, card.get('oracle_id')),
                Endpoint(
                    event=event,
                    subject='self',
                    actor='you',
                    fragment='',
                    origin='hand' if event in ('spell-cast', 'land-enters-battlefield') else None,
                ),
            )


def _subjects(end: Endpoint, owner: int, cards: list[dict]) -> Iterator[tuple[int | None, dict]]:
    if end.subject == 'deck':
        yield from enumerate(cards)
    elif end.subject == 'self':
        yield owner, cards[owner]
    elif end.subject == 'created':
        yield (
            None,
            {
                'name': end.token_type,
                'type_line': end.token_type,
                'power': end.token_power,
                'toughness': end.token_toughness,
                'colors': end.token_colors,
                'cmc': 0,
            },
        )
    elif end.subject == 'player':
        yield None, {'name': end.actor}


def candidate_events(output: Endpoint) -> tuple[str, ...]:
    """Project an Event to possible listeners. Their base types filter the same subject."""
    if output.event in ('spell-cast', 'spell-copied'):
        return output.event, 'spell-on-stack'
    if output.event == 'token-created':
        return (
            output.event,
            'permanent-enters-battlefield',
            'creature-enters-battlefield',
            'artifact-enters',
            'land-enters-battlefield',
        )
    return (output.event,)


def _qualifies(path: Path, subject: dict[str, Any], cards: list[dict]) -> bool | None:
    """Use one witness for both ends. Either denotes a domain of possible actors."""
    out, need = path.producer, path.listener
    if (out.subject == 'player') != (need.subject == 'player'):
        return False
    if path.event in ('spell-cast', 'spell-copied', 'spell-on-stack') and '{X}' in (subject.get('mana_cost') or ''):
        subject = {**subject, 'cmc': None}
    base = compile_fragment(_EVENT_TYPES.get(path.event, ''))(subject)
    if base is False:
        return False
    key = str(path.position) if path.position is not None else out.subject
    source, listener = str(path.source.position), str(path.target.position)
    objects = {source: cards[path.source.position], listener: cards[path.target.position], key: subject}

    def witness(actor: str) -> bool | None:
        facts = {
            'actor': actor,
            'origin': out.origin,
            'token': out.subject == 'created',
            'ordinal': out.ordinal,
            'object': key,
            'source': source,
        }
        producer = Observation(out.event, facts, objects)
        # Creating the first token does not make it the first creature to enter.
        if out.event != path.event:
            facts = {**facts, 'ordinal': None, 'origin': None}
        observed = Observation(path.event, facts, objects)
        return conjunction(
            (base, producer.check(out, holder=listener, producer=True), observed.check(need, holder=listener))
        )

    if out.actor != 'either':
        return witness(out.actor)
    if need.actor != 'either':
        return witness(need.actor)
    outcomes = (witness('you'), witness('opponent'))
    return True if True in outcomes else None if None in outcomes else False


def conditional_graph(cards: list[dict], records: dict[str, CardRecord], events: set[str]) -> ConditionalGraph:
    """Bind cached abilities to deck positions, then join only matching Event buckets."""
    if not any(c.get('oracle_id') in records for c in cards):
        return ConditionalGraph(incomplete=tuple(range(len(cards))))

    supplies: list[tuple[Ability, Endpoint]] = []
    consumers: dict[str, list[tuple[Ability, Endpoint]]] = defaultdict(list)
    abilities = []
    incomplete = []
    for pos, card in enumerate(cards):
        if not card.get('name'):
            incomplete.append(pos)
            continue
        supplies.extend(_native(card, pos))
        record = records.get(card.get('oracle_id', ''))
        if record is None or not fresh(record, card_input(card)):
            incomplete.append(pos)
            continue
        extraction = record.extraction
        extraction.validate_source(record.lines, events | EXTRA_EVENTS)
        # Without a selected face, a back-face ability cannot speak for the front.
        if card.get('card_faces') or '//' in (card.get('type_line') or ''):
            incomplete.append(pos)
            continue
        if extraction.unsupported:
            incomplete.append(pos)
        for branch in extraction.branches:
            ref = Ability(
                card['name'],
                pos,
                branch.line,
                branch.branch,
                record.lines[branch.line - 1],
                record.oracle_id,
                branch.trigger,
                branch.output,
                tuple(branch.conditions),
            )
            abilities.append(ref)
            if branch.trigger:
                consumers[branch.trigger.event].append((ref, branch.trigger))
            if branch.output:
                supplies.append((ref, branch.output))

    paths = []
    unresolved = []
    for source, out in supplies:
        relevant = [event for event in candidate_events(out) if event in consumers]
        if not relevant:
            continue
        for pos, subject in _subjects(out, source.position, cards):
            for event in relevant:
                for target, need in consumers.get(event, ()):
                    path = Path(source, target, event, subject.get('name', ''), pos, out, need)
                    result = _qualifies(path, subject, cards)
                    if result is True:
                        paths.append(path)
                    elif result is None:
                        unresolved.append(path)
    return ConditionalGraph(tuple(paths), tuple(unresolved), tuple(incomplete), tuple(abilities))
