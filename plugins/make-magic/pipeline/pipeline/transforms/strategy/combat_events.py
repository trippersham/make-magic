"""Bind attackers, blockers and damage to supplied combat occurrences.

The host supplies a shared occurrence identity, independent of the printed
ability, action, ordinal and amount. No static card or phase implies one.
CR 508.3b, 510.2, 510.4, 603.2c and 700.1.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pipeline.transforms.strategy.cel_predicates import adjust, compare_values, conjunction
from pipeline.transforms.strategy.fragments import PERMANENT, _number, compile_fragment
from pipeline.transforms.strategy.typed_guards import PredicateContext

if TYPE_CHECKING:
    from pipeline.transforms.strategy.card_rules import Endpoint
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.event_evidence import Ability, Observation
    from pipeline.transforms.strategy.participant_assignments import Member

COMBAT_GROUPS = {'player-is-attacked': 'creature-attacks', 'player-takes-combat-damage': 'combat-damage-dealt'}
ATTACK_EVENTS = {'creature-attacks', 'creature-unblocked'}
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
            None if port.event in COMBAT_GROUPS else first.facts['object' if first.event in ATTACK_EVENTS else 'dealer']
        )
        target = first.facts['attack_target' if first.event in ATTACK_EVENTS else 'object']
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


def flying_prohibition(attacker: dict, blocker: dict) -> bool | None:
    """CR 702.9b. Use both effective snapshots of the proposed pair at declaration."""
    return conjunction((compile_fragment('kw:flying')(attacker), compile_fragment('-kw:flying -kw:reach')(blocker)))


def attack_evidence(facts: dict, *, declaration: bool | None) -> bool | None:
    """Keep the attacked seat separate from its relationship to the attacker.

    CR 508.4. Entry attacking is never a declaration. Partial observations
    need not name a seat, but an identified player cannot be both sides.
    """
    tests = []
    if declaration is not None and 'declared' in facts:
        tests.append(compare_values('eq', facts['declared'], declaration))
    if facts.get('attack_target_kind') == 'player':
        controller = _identity(facts.get('object_controller'))
        target = _identity(facts.get('attack_target'))
        side = facts.get('attack_target_actor')
        if controller and target:
            tests.append(compare_values('ne', controller, target))
        if facts.get('actor') == 'you':
            if target == 'you':
                return False
            if side is not None:
                tests.append(compare_values('eq', side, 'opponent'))
        if side is not None and facts.get('attack_target') in ('you', 'opponent'):
            tests.append(compare_values('eq', side, facts['attack_target']))
    return conjunction(tests)


def member_evidence(port: Endpoint, member: Observation) -> tuple[bool | None, dict]:
    """Project the roles of one member. The ordinary Observation checks its listener guards."""
    facts = member.facts
    tests: list[bool | None] = [True if _identity(facts.get('occurrence')) else None]
    if member.event in ATTACK_EVENTS:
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
        unblocked = member.event == 'creature-unblocked'
        tests.append(attack_evidence(facts, declaration=None if unblocked else True))
        if unblocked:
            # CR 509. A blocker removed after declaration still counted.
            tests.extend(
                (
                    compare_values('eq', facts.get('attacking'), True),
                    compare_values('eq', facts.get('declared_blockers'), 0, strict=True),
                    compare_values('eq', facts.get('blocked', False), False),
                )
            )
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


def listener_present(edge: Ability, occurrence: Observation) -> bool | None:
    """Check an explicit source snapshot at the hit, independently of the dealer."""
    from pipeline.transforms.strategy.ability_contract import TriggeredAbility
    from pipeline.transforms.strategy.ability_events import SourcePresence

    source = occurrence.objects.get(edge.object_id, {})
    if 'zone' not in source:
        return True  # No source-location restriction in this query.
    conditions = [rule for rule in edge.restrictions if isinstance(rule, SourcePresence)]
    if conditions:
        return conjunction(rule.matches(source['zone']) for rule in conditions)
    # CR 113.6. An ordinary permanent's own damage trigger functions on the
    # battlefield. A delayed trigger is independent of the creating source.
    if (
        isinstance(edge.declaration, TriggeredAbility)
        and edge.declaration.created_by is None
        and not (edge.command_source or edge.granted_by)
        and compile_fragment(PERMANENT)(source) is True
    ):
        return compare_values('eq', source['zone'], 'battlefield')
    return True


def combat_triggers(edge: Ability, observations: Sequence[Observation]) -> CombatMatches:
    """Count concrete members or group those members by occurrence and player.

    Each Observation supplies a nonempty string occurrence in its facts.
    Attacks bind object, object_controller, attack_target and attack_target_kind.
    The attacker's side is actor and the defender's side is attack_target_actor.
    For creature-unblocked, supply attacking=true and a declared_blockers
    count for this attacker at blocker declaration. Use the combat identity
    as occurrence. Entry attacking and ordinary declaration can both qualify.
    Damage binds dealer, dealer_controller, object (victim), victim_type and
    the victim's side as actor. Amount is independent of trigger cardinality.
    """
    port = edge.trigger
    if not port or port.event not in {*COMBAT_GROUPS, *COMBAT_PROJECTIONS, 'creature-unblocked'}:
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
        attack = member.event in ATTACK_EVENTS
        if not attack and (member.pending_damage or (member.producer_key and not member.completed)):
            continue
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
        if not attack:
            from pipeline.transforms.strategy.damage_rules import hit_evidence

            eligible = conjunction((eligible, hit_evidence(member), listener_present(edge, member)))
        if port.event in COMBAT_PROJECTIONS:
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
        kind = 'attack_target_kind' if members[0].event in ATTACK_EVENTS else 'victim_type'
        player = target if members[0].facts.get(kind) == 'player' else None
        triggers.append(CombatTrigger(edge, occurrence, player, tuple(members)))
    return CombatMatches(tuple(triggers), tuple(unresolved))


@dataclass(frozen=True)
class EntryEvidence:
    """A permanent can enter even if it cannot attack the original player."""

    enters: bool | None
    attacking: bool | None
    defender: str | None
    attacker: str | None
    combat: str | None

    def matches(self, trigger: CombatTrigger) -> bool | None:
        """A conditional entry alone cannot certify a later unblocked occurrence."""
        member = trigger.members[0]
        if member.event != 'creature-unblocked':
            return False
        return conjunction(
            (
                self.attacking,
                compare_values('eq', self.attacker, member.facts.get('object')),
                compare_values('eq', self.defender, trigger.player),
                compare_values('eq', self.combat, trigger.occurrence),
                compare_values('eq', member.facts.get('declared', False), False),
            )
        )


def attacking_entry(graph: CompiledGraph, edge: Ability, entrant: Member, entry: Observation | None) -> EntryEvidence:
    """Check the named selection and both endpoints without manufacturing a declaration.

    Without an observation the destination stays symbolic. A caller checking
    an occurrence must supply the attack on entry.trigger and the entrant's
    actual destination and declared flag. Only that attack binds the player.
    """
    from pipeline.transforms.strategy import ability_events as ev
    from pipeline.transforms.strategy.conditional_edges import event_accepts
    from pipeline.transforms.strategy.event_evidence import Observation
    from pipeline.transforms.strategy.participant_assignments import _member_card, selected_target
    from pipeline.transforms.strategy.player_bindings import trigger_player

    result = edge.printed_result
    if not (
        isinstance(result, ev.AttackingEntryResult)
        and isinstance(result.subject, ev.Ref)
        and isinstance(result.subject.origin, str)
        and edge.trigger
        and edge.output
        and edge.result_index is not None
    ):
        raise ValueError('Expected an entry attacking the triggering player destination')
    selected = graph.participants(edge, {result.subject.origin: (entrant,)}, actor='you').possible
    # An observed entry needs its own characteristics. A symbolic query may
    # use the selected card only when the selection uses the objects snapshot.
    objects = {}
    current = entrant.resolution
    if entry is not None:
        current = (entry.resolution or {}).get(entrant.identity) if entrant.identity else None
    elif entrant.identity:
        objects[entrant.identity] = _member_card(graph, entrant)
        if current is None and edge.output.snapshot == 'objects':
            current = objects[entrant.identity]
    entry_type = event_accepts(edge.output.event, current or {})
    # CR 506.3. A noncreature or a battle can enter without attacking.
    can_attack = compile_fragment('t:creature -t:battle')(current or {})
    if entry is None:
        # Test the required relation, without inventing a particular seat,
        # an occurrence ID, a blocker count or a resolution snapshot.
        source = edge.object_id
        trigger = Observation(
            'creature-attacks',
            {
                'object': source,
                'actor': 'you',
                'object_controller': 'you',
                'attack_target_kind': 'player',
                'attack_target_actor': 'opponent',
                'declared': True,
            },
            {source: edge.subject(list(graph.cards), graph._subjects)},
        )
        facts = {
            'object': entrant.identity,
            'actor': 'you',
            'source': source,
            'object_owner': entrant.owner,
            'origin': entrant.zone,
            'token': entrant.token,
            'tapped': edge.tapped,
            'declared': False,
        }
        snapshot = {entrant.identity: entrant.resolution} if entrant.identity and entrant.resolution else None
        candidate = Observation(edge.output.event, facts, objects, snapshot, trigger=trigger)
        enters = conjunction(
            (
                selected,
                entry_type,
                trigger.check(edge.trigger, holder=source),
                candidate.check(edge.output, holder=source, producer=True),
            )
        )
        return EntryEvidence(enters, conjunction((enters, can_attack)), None, entrant.identity, None)

    valid, defender = trigger_player(edge, entry.context(), damage=False)
    facts = entry.facts
    checks = [
        selected,
        entry_type,
        valid,
        entry.check(edge.output, holder=edge.object_id, producer=True),
        compare_values('eq', facts.get('object'), entrant.identity),
        compare_values('eq', facts.get('source'), edge.object_id),
        compare_values('eq', facts.get('destination', 'battlefield'), 'battlefield'),
    ]
    if proof := entry.participants:
        # The proposed entrant can qualify without being the card actually chosen.
        # Replay the named use on this edge, including the attack controller.
        checks.extend((selected_target(graph, edge, entry), proof.chooser(entry)))
        for chosen in proof.assignments.get(result.subject.origin, ()):
            if chosen.identity == entrant.identity and chosen.position is not None and entrant.position is not None:
                checks.append(compare_values('eq', chosen.position, entrant.position, strict=True))
    if entry.cause is not None:
        checks.append(entry.cause == edge.source_id)
    if edge.tapped is not None and 'tapped' in facts:
        checks.append(compare_values('eq', facts['tapped'], edge.tapped))
    enters = conjunction(checks)
    attacking = conjunction(
        (
            enters,
            can_attack,
            compare_values('eq', facts.get('actor'), 'you'),
            compare_values('eq', facts.get('object_controller', facts.get('actor')), 'you'),
            compare_values('eq', facts.get('defender_present', True), True),
            compare_values('eq', facts.get('attacking', True), True),
            compare_values('eq', facts.get('declared'), False),
            compare_values('eq', facts.get('attack_target_kind', 'player'), 'player'),
            compare_values('eq', facts.get('attack_target_actor', 'opponent'), 'opponent'),
            compare_values('eq', _identity(facts.get('attack_target')), defender),
        )
    )
    combat = _identity(entry.trigger.facts.get('occurrence')) if entry.trigger else None
    return EntryEvidence(enters, attacking, defender if valid else None, entrant.identity, combat)


def _combat_threshold(dealer: dict, victim: dict) -> int | None:
    """CR 702.2c, 702.19b. Compare one offer against a supplied creature snapshot.

    The mark belongs to this recipient before the hit. Missing marks, effective
    keywords or variable toughness cannot establish an ordinary lethal amount.
    A separate concurrent assignment needs an explicit residual instead.
    """
    if compile_fragment('t:creature')(victim) is not True:
        return None
    marked = victim.get('marked')
    toughness = _number(victim.get('toughness'), 'toughness')
    if type(marked) is not int or not 0 <= marked < 1 << 63:
        return None
    # Fragment numbers read printed strings through a double. Above the
    # exact integer range (53 bits), rounding could change the comparison.
    if toughness is None or not toughness.is_integer() or not 0 < toughness < 1 << 53:
        return None
    remaining = adjust(int(toughness), -marked)
    if remaining <= 1:
        return remaining
    touch = compile_fragment('kw:deathtouch')(dealer)
    return None if touch is None else 1 if touch else remaining


def trample_assignment(
    graph: CompiledGraph,
    edge: Ability,
    attack: Observation,
    *,
    available: int | None,
    lethal: dict[str, int | None],
    assigned: dict[str, int],
) -> bool | None:
    """CR 702.19a-b, f. Check a split before damage prevention or replacement.

    Supply all current blockers and their remaining lethal thresholds, including
    simultaneous assignments from other creatures. For a single assignment,
    an explicit prior mark and current blocker toughness can witness the
    comparison directly. A controller may leave all the damage on blockers.
    """
    if not any(edge is member for member in graph.abilities):
        raise ValueError('A trample assignment needs an admitted property')
    if edge.property_name != 'trample' or attack.event != 'creature-attacks':
        return False
    facts = attack.facts
    target = _identity(facts.get('attack_target'))
    kind = facts.get('attack_target_kind')
    if (
        any(type(amount) is not int or amount < 0 for amount in assigned.values())
        or any(n is not None and (type(n) is not int or n < 0) for n in lethal.values())
        or any(not _identity(key) or key == edge.object_id for key in (*assigned, *lethal))
        or target in lethal
        or target == edge.object_id
    ):
        return False
    checks = [
        attack_evidence(facts, declaration=None),
        compare_values('eq', _identity(facts.get('object')), edge.object_id),
        compare_values('eq', facts.get('attacking'), True, strict=True),
        compare_values('eq', available, sum(assigned.values()), strict=True),
    ]
    recipients = assigned.keys() - lethal.keys()
    if recipients:
        if len(recipients) != 1:
            return False
        (recipient,) = recipients
        checks.append(compare_values('eq', recipient, target))
        checks.append(None if kind is None else kind in ('player', 'planeswalker', 'battle'))
        if assigned[recipient]:
            for obj, amount in lethal.items():
                if amount is None:
                    amount = _combat_threshold(attack.objects.get(edge.object_id, {}), attack.objects.get(obj, {}))
                checks.append(compare_values('gte', assigned.get(obj, 0), amount))
    return conjunction(checks)


def attack_declaration(attack: Observation, matches: CombatMatches) -> bool | None:
    """Use the same declaration evidence at resolution and during pending checks."""
    kind = attack.facts.get('attack_target_kind')
    return conjunction(
        (
            None if matches.unresolved else bool(matches.triggers),
            None if kind is None else kind in ('player', 'planeswalker', 'battle'),
            compare_values('eq', attack.facts.get('declared'), True),
            compare_values('eq', attack.facts.get('attacking', True), True),
        )
    )


def attack_order(
    graph: CompiledGraph, order: Sequence[tuple[Ability, Observation]] | None, *, chooser: str | None
) -> bool | None:
    """CR 603.3a-b. Check relative stack order for one controller's self-attack triggers.

    Multiple results from one trigger don't create a second ordering choice.
    Different attackers can share a declaration step. Each must independently
    witness the same chooser then, even if control later changes.
    """
    if order is None:
        return None
    if len(order) < 2 or len({edge.source_id for edge, _ in order}) != len(order):
        return False
    combat = _identity(order[0][1].facts.get('occurrence'))
    checks: list[bool | None] = []
    declarations: dict[str, tuple] = {}
    for edge, attack in order:
        port = edge.trigger
        if edge.kind != 'triggered' or not port or port.subject != 'self' or port.event != 'creature-attacks':
            return False
        # The declaration is shared, listener-specific action stamps and later
        # resolution snapshots need not be. Each listener checks its own port.
        declaration = tuple(
            attack.facts.get(name) for name in ('object_controller', 'attack_target', 'attack_target_kind')
        )
        if edge.object_id and declarations.setdefault(edge.object_id, declaration) != declaration:
            return False
        # A supplied declaration snapshot can corroborate or disprove the
        # attacking seat. A later resolution image cannot change that seat.
        body = attack.objects.get(edge.object_id, {})
        for name, expected in (('controller', attack.facts.get('object_controller')), ('zone', 'battlefield')):
            if name in body:
                checks.append(compare_values('eq', body[name], expected))
        matches = graph.combat_triggers(edge, [attack])
        checks.extend(
            (
                attack_declaration(attack, matches),
                compare_values('eq', _identity(attack.facts.get('occurrence')), combat),
                compare_values('eq', _identity(chooser), _identity(attack.facts.get('object_controller'))),
            )
        )
    return conjunction(checks)
