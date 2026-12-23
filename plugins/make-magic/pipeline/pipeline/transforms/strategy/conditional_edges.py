"""Join Event producers to listeners on the same participant, without a board or model.

The rows are static *possibilities*. An edge says what a card can supply
under the cited conditions. It never asserts that a spell resolved, an
activation was paid for, or a strategy is reachable in a particular game.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Any

from pipeline.transforms.strategy.bindings import conjunction
from pipeline.transforms.strategy.branch_coverage import counter_kind
from pipeline.transforms.strategy.card_extraction import EXTRA_EVENTS, card_input, fresh
from pipeline.transforms.strategy.card_rules import CardRecord, Endpoint
from pipeline.transforms.strategy.enablement import Enablement, enablements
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
    relation: str | None = None

    @property
    def binds_input(self) -> bool:
        """A selected spell is the implicit original unless the branch selects independently."""
        if self.relation:
            return self.relation != 'independent'
        return bool(
            self.trigger
            and self.trigger.event in ('spell-on-stack', 'spell-cast', 'spell-copied')
            and self.output
            and self.output.event == 'spell-copied'
            and self.output.subject == 'deck'
        )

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
    support: Ability | None = None
    origin_support: Ability | None = None

    @property
    def participant(self) -> tuple | None:
        if self.position is not None:
            return ('printed', self.position)
        if self.producer.subject == 'created':
            return ('token', self.source.key)
        if self.support and self.support.output and self.support.output.event == 'token-created':
            return ('token', self.support.key)
        return None

    @property
    def conditions(self) -> tuple[str, ...]:
        """Additional prerequisites travel with a possible interaction."""
        extra = ()
        if self.origin_support:
            extra = (
                *self.origin_support.conditions,
                f'Apply {self.origin_support.card} ({self.origin_support.branch}) in the source zone.',
            )
        if self.support:
            extra = (*extra, *self.support.conditions, f'Apply {self.support.card} ({self.support.branch}) first.')
        if self.event == 'permanent-dies' and self.producer.event == 'permanent-sacrificed':
            extra += ('The sacrificed creature must reach the graveyard.',)
        return (*self.source.conditions, *extra, *self.target.conditions)


@dataclass(frozen=True)
class ConditionalGraph:
    """Keep positive evidence separate from unresolved membership and missing source data."""

    paths: tuple[Path, ...] = ()
    unresolved: tuple[Path, ...] = ()
    incomplete: tuple[int, ...] = ()
    abilities: tuple[Ability, ...] = ()
    enablements: tuple[Enablement, ...] = ()

    @cached_property
    def _outgoing(self) -> dict[tuple[int, int, str], list[Path]]:
        index = defaultdict(list)
        for path in self.paths:
            index[path.source.key].append(path)
        return dict(index)

    def downstream(self, path: Path) -> tuple[Path, ...]:
        """Follow the very same branch, even when its holder has other outputs."""
        # A copy has its own stack occurrence, but inherits the selected
        # card's position as provenance. Two copies of Opt in a deck differ.
        return tuple(
            step
            for step in self._outgoing.get(path.target.key, ())
            if not path.target.binds_input or (path.participant is not None and step.participant == path.participant)
        )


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
    if output.event == 'permanent-sacrificed':
        return output.event, 'permanent-dies'
    if output.event in ('creature-enters-battlefield', 'land-enters-battlefield', 'artifact-enters'):
        return output.event, 'permanent-enters-battlefield'
    if output.event == 'token-created':
        return (
            output.event,
            'permanent-enters-battlefield',
            'creature-enters-battlefield',
            'artifact-enters',
            'land-enters-battlefield',
        )
    return (output.event,)


def _occurrence(path: Path, subject: dict) -> dict:
    """Facts explicitly supplied by the instruction, never an assumed board state."""
    text = path.source.evidence.lower()
    if path.event == 'counter-placed':
        return {'counter_kind': counter_kind(text)}
    if path.event == 'draw-a-card' and path.source.trigger and path.source.trigger.event == 'combat-damage-dealt':
        return {'first_in_own_draw_step': False}
    if path.event == 'permanent-enters-battlefield':
        if 'onto the battlefield untapped' in text:
            return {'tapped': False}
        if 'onto the battlefield tapped' in text or 'create a tapped ' in text:
            return {'tapped': True}
        if any(
            line.lower() in ('this land enters tapped.', 'this artifact enters tapped.', 'this creature enters tapped.')
            for line in (subject.get('oracle_text') or '').splitlines()
        ):
            return {'tapped': True}
    return {}


def _qualifies(path: Path, subject: dict[str, Any], cards: list[dict]) -> bool | None:
    """Use one witness for both ends. Either denotes a domain of possible actors."""
    out, need = path.producer, path.listener
    if (out.subject == 'player') != (need.subject == 'player'):
        return False
    if path.event in ('spell-cast', 'spell-copied', 'spell-on-stack') and '{X}' in (subject.get('mana_cost') or ''):
        subject = {**subject, 'cmc': None}
    base = conjunction(
        (
            compile_fragment(_EVENT_TYPES.get(out.event, ''))(subject),
            compile_fragment(_EVENT_TYPES.get(path.event, ''))(subject),
        )
    )
    if path.event == 'permanent-dies' and out.event == 'permanent-sacrificed':
        base = conjunction((base, compile_fragment('t:creature')(subject)))
    if base is False:
        return False
    trigger = path.source.trigger
    if (
        out.origin == 'graveyard'
        and path.position == path.source.position
        and trigger
        and trigger.subject == 'self'
        and trigger.event
        in ('permanent-enters-battlefield', 'creature-enters-battlefield', 'land-enters-battlefield', 'artifact-enters')
    ):
        # Having entered does not put this object back into the graveyard.
        # Reuse needs evidence of another move, even when types match.
        base = None
    token = out.subject == 'created' or (out.subject == 'deck' and path.position is None)
    key = str(path.position) if path.position is not None else out.subject
    source, listener = str(path.source.position), str(path.target.position)
    objects = {source: cards[path.source.position], listener: cards[path.target.position], key: subject}

    def witness(actor: str) -> bool | None:
        facts = {
            'actor': actor,
            'origin': out.origin,
            'token': token,
            'ordinal': out.ordinal,
            'object': key,
            'source': source,
        }

        def apply_support(ability: Ability, zone: str | None) -> bool | None:
            port = ability.output
            if not port:
                return False
            participant = str(ability.position)
            context = Observation(
                port.event,
                {**facts, 'source': participant, 'origin': zone, 'ordinal': port.ordinal},
                {**objects, participant: cards[ability.position]},
            )
            return context.check(port, holder=listener, producer=True)

        effective = objects
        if path.support and path.support.output:
            grant = path.support.output
            if grant.granted_type:
                line = subject['type_line']
                line += (' ' if '—' in line else ' — ') + grant.granted_type
                effective = {**objects, key: {**subject, 'type_line': line}}
        # A type at entry does not qualify a library search unless we have
        # separate evidence that the same grant applies there as well.
        producer = Observation(out.event, facts, effective if path.origin_support else objects)
        if out.event != path.event:
            origin = (
                out.origin if path.event == 'permanent-enters-battlefield' and out.event != 'token-created' else None
            )
            facts = {**facts, 'ordinal': None, 'origin': origin}
        facts = {**facts, **_occurrence(path, subject)}
        support = True
        if path.support:
            zone = 'battlefield' if path.support.output and path.support.output.granted_type else None
            support = apply_support(path.support, zone)
        before = apply_support(path.origin_support, out.origin) if path.origin_support else True
        observed = Observation(path.event, facts, effective)
        return conjunction(
            (
                base,
                support,
                before,
                producer.check(out, holder=listener, producer=True),
                observed.check(need, holder=listener),
            )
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
                branch.relation,
            )
            abilities.append(ref)
            if branch.trigger:
                consumers[branch.trigger.event].append((ref, branch.trigger))
            if branch.output:
                supplies.append((ref, branch.output))

    paths = []
    unresolved = []
    tokens = [ref for ref, port in supplies if port.event == 'token-created' and port.subject == 'created']
    grants = [ref for ref, port in supplies if port.event == 'type-granted' and not ref.trigger]
    for source, out in supplies:
        relevant = [
            event
            for event in candidate_events(out)
            if event in consumers and (source.line or event != 'permanent-enters-battlefield' or event == out.event)
        ]
        if not relevant:
            continue
        for pos, subject, support in _participants(source, out, cards, tokens):
            for event in relevant:
                for target, need in consumers[event]:
                    path = Path(source, target, event, subject.get('name', ''), pos, out, need, support)
                    result = _qualifies(path, subject, cards)
                    if result is True:
                        paths.append(path)
                        continue
                    if result is None:
                        unresolved.append(path)
                    if grants and event == 'land-enters-battlefield' and pos is not None:
                        paths.extend(_granted_entries(path, subject, cards, grants))
    bound = tuple(paths)
    refs = tuple(abilities)
    return ConditionalGraph(bound, tuple(unresolved), tuple(incomplete), refs, enablements(refs, bound, cards))


def _granted_entries(path: Path, subject: dict, cards: list[dict], grants: list[Ability]) -> Iterator[Path]:
    """Try conditional entry, then require an additional witness for a restricted search."""
    if not compile_fragment('t:land')(subject):
        return
    for grant in grants:
        alternative = replace(path, support=grant)
        if _qualifies(alternative, subject, cards) is True:
            yield alternative
            continue
        if path.producer.origin in ('library', 'graveyard', 'hand', 'exile'):
            for prior in grants:
                if _same_grant(prior, grant):
                    both = replace(alternative, origin_support=prior)
                    if _qualifies(both, subject, cards) is True:
                        yield both


def _same_grant(prior: Ability, grant: Ability) -> bool:
    """An unscoped grant covers the battlefield only."""
    return bool(
        prior.output
        and grant.output
        and prior.key != grant.key
        and (prior.position, prior.line) == (grant.position, grant.line)
        and prior.output.granted_type == grant.output.granted_type
        and (prior.output.origin or any('origin' in g.bind for g in prior.output.guards))
    )


def _participants(
    source: Ability, out: Endpoint, cards: list[dict], tokens: list[Ability]
) -> Iterator[tuple[int | None, dict, Ability | None]]:
    """A token can be used on the battlefield, never as a card in a library or a spell."""
    for pos, subject in _subjects(out, source.position, cards):
        yield pos, subject, None
    token_use = out.event == 'permanent-sacrificed' or (
        source.relation == 'same' and out.event in ('untap', 'became-tapped', 'counter-placed')
    )
    if token_use and out.subject == 'deck' and out.origin in (None, 'battlefield'):
        for maker in tokens:
            if maker.output and (maker.position, maker.line) != (source.position, source.line):
                for _, subject in _subjects(maker.output, maker.position, cards):
                    yield None, subject, maker
