"""Conditional support for repeating a tap or adding to an existing counter."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from pipeline.transforms.strategy.fragments import compile_fragment

if TYPE_CHECKING:
    from pipeline.transforms.strategy.conditional_edges import Ability, Path


@dataclass(frozen=True)
class Enablement:
    """Keep support outside the Event walk. The branches retain their own costs and prerequisites."""

    kind: Literal['untap-reuse', 'proliferate']
    source: Ability
    target: Ability
    subject: str
    position: int
    tap_role: Literal['cost', 'effect'] | None = None
    tap_path: Path | None = None
    counter_type: str | None = None
    uses: tuple[Ability, ...] = ()

    @property
    def conditions(self) -> tuple[str, ...]:
        """Keep separate payments even if both abilities print the same cost."""
        if self.kind == 'untap-reuse':
            return (
                *self.source.conditions,
                'Untap the same permanent and pay all tap ability costs again.',
                *self.target.conditions,
            )
        return (
            *self.target.conditions,
            *self.source.conditions,
            f'Choose this permanent while it still has at least one {self.counter_type} counter.',
        )


def _controllers(ability: Ability, position: int, cards: list[dict], tap: Path | None = None) -> set[str]:
    """Intersect possible controllers across actions. A guard can narrow an 'either' endpoint."""
    from pipeline.transforms.strategy.conditional_edges import Observation

    out = ability.output
    if not out or out.subject not in ('self', 'deck'):
        return set()
    obj, source = str(position), str(ability.position)
    objects = {obj: cards[position], source: cards[ability.position]}
    holder = ''
    if tap:
        holder = str(tap.target.position)
        objects[holder] = cards[tap.target.position]
    facts = {'object': obj, 'source': source, 'token': False, 'origin': out.origin, 'ordinal': out.ordinal}
    result = set()
    for actor in ('you', 'opponent'):
        obs = Observation(out.event, {**facts, 'actor': actor}, objects)
        if obs.check(out, holder=holder, producer=True) is True and (
            not tap or obs.check(tap.listener, holder=holder) is True
        ):
            result.add(actor)
    return result


def _untaps(ability: Ability) -> bool:
    """Require an untap instruction or cost, excluding restrictions on the untap step."""
    text = ability.evidence.lower()
    if '{q}:' in text:
        return True
    match = re.search(r'(?:^|[,:.] |tap or )untap (this|target|another|all|enchanted)\b', text)
    return bool(match and ability.output and (match[1] != 'this' or ability.output.subject == 'self'))


def _tap_role(path: Path) -> Literal['cost', 'effect'] | None:
    """An activated tap effect can repeat too. It does not pay for an ability on the tapped object."""
    cost, colon, effect = path.source.evidence.lower().partition(':')
    if not colon or path.source.trigger:
        return None
    if path.producer.subject == 'self':
        return 'cost' if '{t}' in cost and '"' not in cost else None
    if path.producer.subject == 'deck':
        # Resetting the selected creature does not untap an independent
        # source that paid {T}. A granted ability has the creature as payer.
        if '{t}' in cost and 'creature has "' not in cost and path.source.position != path.position:
            return None
        if re.search(r'\btap an untapped ', cost) or ('{t}' in cost and 'creature has "' in cost):
            return 'cost'
        if effect.strip().startswith(('tap enchanted ', 'tap target ', 'you may tap or untap ')):
            return 'effect'
    return None


# Only explicit placements on the source qualify. A move, generic counter,
# reminder about proliferate or a mere threshold gives no evidence of a seed.
_COUNTER = r'(charge|eon|age|\+1/\+1|-1/-1) counters?'
_HOLDER = r'this (artifact|creature|land|enchantment|planeswalker|battle)'
_PUT = re.compile(r'(?:^|[,:.] )(?:you may )?put (?:an?|one|two|x) ' + _COUNTER + ' on ' + _HOLDER + r'\b')
_ENTER = re.compile(_HOLDER + r' enters with (?:an?|one|two|x) ' + _COUNTER + r' on it\b')


def _seed(ability: Ability, cards: list[dict]) -> str | None:
    """Require both a self output and a matching printed recipient."""
    if not ability.output or ability.output.subject != 'self':
        return None
    text = ability.evidence.lower()
    placements = _PUT.findall(text) + [(kind, holder) for holder, kind in _ENTER.findall(text)]
    if len(placements) != 1:
        return None
    kind, holder = placements[0]
    if compile_fragment(f't:{holder}')(cards[ability.position]) and _controllers(ability, ability.position, cards):
        return kind
    return None


def _uses(ability: Ability, kind: str) -> bool:
    """Cite explicit uses only. Sharing a line with a mana ability does not make a tap a payoff."""
    if not ability.output:
        return False
    event = ability.output.event
    text = ability.evidence.lower()
    cost, _, effect = text.partition(':')
    if event == 'game-end':
        return f'or more {kind} counters on it, you win the game' in text and text.startswith('when this ')
    remove = any(f'remove {article} {kind} counter from this ' in cost for article in ('a', 'an'))
    if event == 'extra-turn':
        return remove and 'take an extra turn' in effect
    if event == 'mana-produced' and 'add ' in effect:
        return (
            remove or f'for each {kind} counter on this ' in effect or f'number of {kind} counters on this ' in effect
        )
    return False


def enablements(abilities: tuple[Ability, ...], paths: tuple[Path, ...], cards: list[dict]) -> tuple[Enablement, ...]:
    """Report a possible second tap and support for an already present counter, never a trigger or loop."""
    outputs: dict[str, list[Ability]] = defaultdict(list)
    holders: dict[int, list[Ability]] = defaultdict(list)
    for ability in abilities:
        if ability.output:
            outputs[ability.output.event].append(ability)
            holders[ability.position].append(ability)

    rows = []
    resets = [a for a in outputs['untap'] if _untaps(a)]
    if resets:
        for path in paths:
            if path.position is None or path.event != 'became-tapped' or path.producer.event != path.event:
                continue
            if not (role := _tap_role(path)):
                continue
            actors = _controllers(path.source, path.position, cards, path)
            for reset in resets:
                if actors & _controllers(reset, path.position, cards):
                    rows.append(Enablement('untap-reuse', reset, path.source, path.subject, path.position, role, path))

    # A player output with guards needs facts outside the printed counter recipient.
    sources = [
        a
        for a in outputs['proliferate']
        if a.output and not a.output.guards and re.search(r'(?:^|[,:.] )(?:you may )?proliferate\.', a.evidence, re.I)
    ]
    if sources:
        for seed in outputs['counter-placed']:
            if kind := _seed(seed, cards):
                uses = tuple(a for a in holders[seed.position] if _uses(a, kind))
                for source in sources:
                    rows.append(
                        Enablement('proliferate', source, seed, seed.card, seed.position, counter_type=kind, uses=uses)
                    )
    return tuple(rows)
