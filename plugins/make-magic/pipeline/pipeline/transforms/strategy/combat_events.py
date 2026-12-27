"""Derive player combat Events from the individual observations of one declaration or damage step.

The host supplies a shared occurrence identity, independent of the printed
ability, action, ordinal and amount. No static card or phase implies one.
CR 508.3b, 510.2, 510.4, 603.2c and 700.1.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction
from pipeline.transforms.strategy.fragments import compile_fragment
from pipeline.transforms.strategy.typed_guards import PredicateContext

if TYPE_CHECKING:
    from pipeline.transforms.strategy.card_rules import Endpoint
    from pipeline.transforms.strategy.event_evidence import Ability, Observation

COMBAT_GROUPS = {'player-is-attacked': 'creature-attacks', 'player-takes-combat-damage': 'combat-damage-dealt'}
COMBAT_PROJECTIONS = {member: group for group, member in COMBAT_GROUPS.items()}


@dataclass(frozen=True)
class CombatTrigger:
    """One trigger on the selected branch. Members retain the unprojected cause, roles and snapshots."""

    edge: Ability
    occurrence: str
    player: str | None
    members: tuple[Observation, ...]

    @property
    def key(self) -> tuple:
        """Two results on the same printed trigger share one occurrence."""
        port = self.edge.trigger
        assert port
        first = self.members[0]
        source = (
            None
            if port.event in COMBAT_GROUPS
            else first.facts['object' if first.event == 'creature-attacks' else 'dealer']
        )
        target = first.facts['attack_target' if first.event == 'creature-attacks' else 'object']
        return self.edge.source_id, port.event, self.occurrence, target, source

    def context(self) -> PredicateContext:
        """A single qualifying member proves the shared defender for a resolution selection."""
        if self.edge.trigger and self.edge.trigger.event == 'player-takes-combat-damage':
            raise ValueError('A player damage group cannot supply a single triggering hit')
        return PredicateContext({}, {}, action=self.edge.source_id, trigger=self.members[0].context())


@dataclass(frozen=True)
class CombatMatches:
    """Only proven triggers count. Missing evidence can leave additional members unresolved."""

    triggers: tuple[CombatTrigger, ...]
    unresolved: tuple[Observation, ...]


def _identity(value: object) -> str | None:
    if not isinstance(value, str) or not value.strip() or value in ('either', 'player', 'opponent'):
        return None
    return value


def member_evidence(port: Endpoint, member: Observation) -> tuple[bool | None, dict]:
    """Project the roles of one member. The ordinary Observation checks its listener guards."""
    facts = member.facts
    tests: list[bool | None] = [True if _identity(facts.get('occurrence')) else None]
    if member.event == 'creature-attacks':
        source = _identity(facts.get('object'))
        controller = _identity(facts.get('object_controller'))
        destination = _identity(facts.get('attack_target'))
        kind = facts.get('attack_target_kind')
        tests.extend(
            (
                True if source and controller and destination and kind else None,
                compile_fragment('t:creature')(member.objects.get(source, {}) if source else {}),
            )
        )
        if 'declared' in facts:
            tests.append(compare_values('eq', facts['declared'], True))
        if kind == 'player':
            tests.append(compare_values('ne', controller, destination))
            if facts.get('actor') == 'you' and facts.get('attack_target_actor') is not None:
                tests.append(compare_values('eq', facts['attack_target_actor'], 'opponent'))
        if port.event == 'player-is-attacked':
            tests.append(compare_values('eq', kind, 'player'))
            # An attack's actor controls the creature. On the player Event
            # actor is the defender's side. Keep the attacking roles separate.
            facts = dict(
                facts,
                object=destination,
                attacker=source,
                attacker_actor=facts.get('actor'),
                actor=facts.get('attack_target_actor'),
            )
    else:
        source = _identity(facts.get('dealer'))
        recipient = _identity(facts.get('object'))
        controller = facts.get('dealer_controller')
        known = isinstance(controller, str) and controller.strip() and controller != 'either'
        tests.append(True if source and recipient and known else None)
        if port.subject == 'player':
            tests.append(compare_values('eq', facts.get('victim_type'), 'player'))
        if 'combat' in facts:
            tests.append(compare_values('eq', facts['combat'], True))
        if facts.get('amount') is not None:
            tests.append(compare_values('gt', facts['amount'], 0))
    return conjunction(tests), facts


def combat_triggers(edge: Ability, observations: Sequence[Observation]) -> CombatMatches:
    """Count concrete members or group those members by occurrence and player.

    Each Observation supplies a nonempty string occurrence in its facts.
    Attacks bind object, object_controller, attack_target and attack_target_kind.
    The attacker's side is actor and the defender's side is attack_target_actor.
    Damage binds dealer, dealer_controller, object (victim), victim_type and
    the victim's side as actor. Amount is independent of trigger cardinality.
    """
    port = edge.trigger
    if not port or (port.event not in COMBAT_GROUPS and port.event not in COMBAT_PROJECTIONS):
        raise ValueError('Expected an attack or combat damage listener')
    groups: dict[tuple[str, str | None, str | None], list[Observation]] = {}
    seen: dict[tuple[str, str, str | None], Observation] = {}
    controllers: dict[tuple[str, str], str] = {}
    unresolved = []
    for member in observations:
        if member.event != COMBAT_GROUPS.get(port.event, port.event):
            continue
        if member.action is not None and member.action != edge.source_id:
            continue
        attack = member.event == 'creature-attacks'
        facts = member.facts
        occurrence = _identity(facts.get('occurrence'))
        source = _identity(facts.get('object' if attack else 'dealer'))
        target = _identity(facts.get('attack_target' if attack else 'object'))
        if occurrence and source and (attack or target):
            controller = facts.get('object_controller' if attack else 'dealer_controller')
            if controller and controller != 'either':
                prior = controllers.setdefault((occurrence, source), controller)
                if compare_values('ne', prior, controller) is True:
                    raise ValueError('Contradictory controllers for one combat source')
            key = occurrence, source, None if attack else target
            if key in seen:
                if seen[key] != member:
                    raise ValueError('Contradictory combat evidence for one member')
                continue
            seen[key] = member
        eligible = member.check(port, holder=edge.object_id)
        if port.event not in COMBAT_GROUPS:
            # Ordinary single-Event checks also support partial observations.
            # Counting one such trigger needs the member's concrete identity.
            eligible = conjunction((eligible, member_evidence(port, member)[0]))
        if eligible is None:
            unresolved.append(member)
        elif eligible:
            assert occurrence and source
            groups.setdefault((occurrence, target, None if port.event in COMBAT_GROUPS else source), []).append(member)
    triggers = []
    for (occurrence, target, _), members in groups.items():
        kind = 'attack_target_kind' if members[0].event == 'creature-attacks' else 'victim_type'
        player = target if members[0].facts.get(kind) == 'player' else None
        triggers.append(CombatTrigger(edge, occurrence, player, tuple(members)))
    return CombatMatches(tuple(triggers), tuple(unresolved))
