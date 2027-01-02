"""The Ring's emblem uses a supplied count and current designation (CR 701.54a-e).

The temptation and the creature choice are separate results. Neither supplies
a later combat, continued designation, or the outcome of a delayed sacrifice.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from pipeline.transforms.strategy.ability_contract import Selecting
from pipeline.transforms.strategy.ability_selection import is_targeting
from pipeline.transforms.strategy.cel_predicates import adjust, compare_values, conjunction
from pipeline.transforms.strategy.combat_events import _identity, attack_evidence
from pipeline.transforms.strategy.damage_rules import hit_evidence
from pipeline.transforms.strategy.event_evidence import Ability, Observation
from pipeline.transforms.strategy.fragments import compile_fragment
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.participant_assignments import Member, selected_target
from pipeline.transforms.strategy.typed_guards import _characteristic

if TYPE_CHECKING:
    from pipeline.transforms.strategy.ability_restrictions import RestrictionFacts
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph


@dataclass(frozen=True)
class RingTrigger:
    """Ordered proposed effects. A delayed result belongs to the triggering combat."""

    ring: RingBearer
    triggered: bool | None
    effects: tuple[Observation, ...] | None = ()
    step: Literal['end-of-combat'] | None = None


def _control(controller: object, player: str | None) -> bool | None:
    if controller in ('you', 'opponent'):
        return controller == 'you'
    return compare_values('eq', _identity(controller), player)


def _battlefield(member: Member) -> bool | None:
    body = member.resolution or {}
    return conjunction(
        (
            member.kind == 'object' and member.identity not in ('you', 'opponent', 'player'),
            compare_values('eq', member.zone, 'battlefield'),
            compare_values('eq', body.get('zone', 'battlefield'), 'battlefield'),
        )
    )


def _controlled(member: Member, player: str | None) -> bool | None:
    """Check current control independently of the election. An owner cannot stand in for a controller."""
    body = member.resolution or {}
    return conjunction(
        (
            _battlefield(member),
            compare_values('ne', _identity(member.identity), player),
            _control(member.controller, player),
            _control(body['controller'], player) if 'controller' in body else True,
        )
    )


@dataclass(frozen=True)
class RingBearer:
    """One selection route and its supplied status at the time of the inquiry."""

    source: Ability
    choice: Ability | None
    player: str | None
    bearer: str | None
    level: int | None
    designated: bool | None
    tempted: bool | None
    chosen: bool | None

    def _current(self, subject: Member, minimum: int) -> bool | None:
        return conjunction(
            (
                self.chosen,
                compare_values('eq', self.designated, True),
                compare_values('gte', self.level, minimum),
                compare_values('eq', _identity(subject.identity), self.bearer),
                _controlled(subject, self.player),
            )
        )

    def legendary(self, subject: Member) -> bool | None:
        """Check the emblem's supertype grant alone. It makes no legend-rule choice."""
        return self._current(subject, 1)

    def prohibits_block(self, attacker: Member, blocker: Member) -> bool | None:
        """Use the two effective creature powers at declaration, independently of any targeting."""
        body, guard = attacker.resolution or {}, blocker.resolution or {}
        creature = compile_fragment('t:creature')
        return conjunction(
            (
                self._current(attacker, 1),
                _battlefield(blocker),
                compare_values('ne', _identity(blocker.identity), _identity(attacker.identity)),
                creature(body),
                creature(guard),
                compare_values(
                    'gt', _characteristic('power', guard.get('power')), _characteristic('power', body.get('power'))
                ),
            )
        )

    def trigger(self, incoming: Observation, *, opponents: tuple[str, ...] | None = None) -> RingTrigger:
        """Check one completed declaration, blocker pair or hit. Supply opponents only to enumerate losses."""
        event, facts = incoming.event, incoming.facts
        minimum = {'creature-attacks': 2, 'creature-becomes-blocked': 3, 'combat-damage-dealt': 4}.get(event)
        if not minimum or not incoming.completed or incoming.pending_damage:
            return RingTrigger(self, False)
        combat = _identity(facts.get('occurrence'))
        hit = event == 'combat-damage-dealt'
        subject = _identity(facts.get('dealer' if hit else 'object'))
        controller = facts.get('dealer_controller' if hit else 'object_controller')
        body = incoming.objects.get(subject or '', {})
        member = Member(subject, 'object', controller=controller, zone='battlefield', resolution=body)
        creature = compile_fragment('t:creature')
        checks = [self._current(member, minimum), True if combat else None, creature(body)]

        def effect(name: str, **values: object) -> Observation:
            return Observation(name, dict(values, occurrence=combat), incoming.objects, trigger=incoming)

        if hit:
            checks.extend((hit_evidence(incoming), compare_values('eq', facts.get('victim_type'), 'player')))
            if 'dealer_controller_id' in facts:
                checks.append(compare_values('eq', facts['dealer_controller_id'], self.player))
            valid = conjunction(checks)
            if not valid:
                return RingTrigger(self, valid)
            if opponents is None:
                return RingTrigger(self, True, None)
            if len(set(opponents)) != len(opponents) or any(
                not _identity(p) or p in ('you', self.player) or p in incoming.objects for p in opponents
            ):
                raise ValueError('Supply distinct opposing players')
            losses = tuple(effect('life-loss-drain', actor='opponent', object=p, amount=3) for p in opponents)
            return RingTrigger(self, True, losses)

        checks.extend(
            (compare_values('eq', facts.get('attacking'), True), compare_values('eq', facts.get('actor'), 'you'))
        )
        if event == 'creature-attacks':
            declaration = dict(facts, object_controller=self.player) if controller == 'you' else facts
            checks.extend(
                (attack_evidence(declaration, declaration=True), compare_values('eq', facts.get('declared'), True))
            )
            valid = conjunction(checks)
            if not valid:
                return RingTrigger(self, valid)
            # The discard is from this player's hand. Nothing identifies a particular card.
            draw = effect('draw-a-card', actor='you', object=self.player, amount=1)
            discard = effect('discard', actor='you', origin='hand', origin_player=self.player, amount=1)
            return RingTrigger(self, True, (draw, discard))

        # CR 509.3d. An effect making the bearer blocked without a blocking creature is insufficient.
        other = _identity(facts.get('second', facts.get('other')))
        seat = _identity(facts.get('second_controller'))
        blocker = incoming.objects.get(other or '', {})
        checks.extend(
            (
                compare_values('eq', facts.get('blocking'), True),
                compare_values('eq', facts.get('other', other), other),
                compare_values('ne', other, subject),
                seat != 'you' and seat not in incoming.objects,
                compare_values('ne', seat, self.player),
                compare_values('eq', blocker.get('controller', seat), seat),
                compare_values('eq', blocker.get('zone', 'battlefield'), 'battlefield'),
                creature(blocker),
            )
        )
        valid = conjunction(checks)
        if not valid:
            return RingTrigger(self, valid)
        sacrifice = effect(
            'permanent-sacrificed', actor='opponent', object=other, object_controller=seat, origin='battlefield'
        )
        return RingTrigger(self, True, (sacrifice,), 'end-of-combat')


def _temptation(
    graph: CompiledGraph,
    source: Ability,
    proposal: Observation,
    player: str | None,
    restrictions: RestrictionFacts | None,
) -> bool | None:
    """Resolve the original route before binding a different, untargeted creature."""
    from pipeline.transforms.strategy.ability_restrictions import ChapterCrossing

    outcome = graph.replace_pending(source, proposal, ())
    proof = proposal.participants
    controller = proposal.facts.get('source_controller', proof.actor if proof else None)
    checks = [outcome.permitted, compare_values('eq', player, _identity(controller))]
    if proof:
        checks.extend(
            (
                compare_values('eq', player, proof.actor),
                proof.edge.source_id == source.source_id,
                proof.edge.action_id == source.action_id,
                any(edge is proof.edge for edge in graph.abilities),
            )
        )
    if graph.requires(source):
        # An offered result does not by itself prove success of a prerequisite.
        checks.append(None)
    if isinstance(source.declaration, Selecting):
        # An explicit empty group is evidence. A missing assignment cannot
        # establish that a targeted action resolves under CR 608.2b.
        slots = (s for s in source.declaration.targets if s.mode in (None, source.mode) and is_targeting(s))
        if any(not proof or slot.id not in proof.assignments for slot in slots):
            checks.append(None)
        if proof and not CANONICAL:
            # The canonical pending binder already replays this selection.
            checks.append(selected_target(graph, source, proposal))
    if source.trigger:
        incoming = proposal.trigger
        if incoming is None:
            checks.append(None)
        else:
            checks.extend(
                (
                    incoming.completed,
                    incoming.action in (None, source.source_id),
                    incoming.check(source.trigger, holder=source.object_id),
                )
            )
            if any(isinstance(rule, ChapterCrossing) for rule in source.restrictions):
                # CR 715.2b. The same positive placement must account for the crossing.
                amount = incoming.facts.get('amount')
                checks.append(compare_values('gt', amount, 0, strict=True))
                if restrictions and restrictions.lore_before is not None and type(amount) is int:
                    checks.append(
                        compare_values('eq', adjust(restrictions.lore_before, amount), restrictions.lore_after)
                    )
            if source.trigger.subject == 'self':
                checks.append(_control(incoming.facts.get('object_controller'), player))
    if restrictions:
        checks.append(graph.check_restrictions(source, restrictions).possible)
        checks.append(compare_values('eq', restrictions.controller, player))
    elif source.restrictions:
        checks.append(None)
    return conjunction(checks)


def bind(
    graph: CompiledGraph,
    source: Ability,
    proposal: Observation,
    selected: Member | None,
    *,
    level: int | None,
    designated: bool | None,
    restrictions: RestrictionFacts | None,
) -> RingBearer:
    """Bind the tempted player before checking the shared, untargeted choice on this very route."""
    if not source.output or source.output.event != 'ring-tempts' or source.output.actor != 'you':
        raise ValueError('Expected a temptation of the controlling player')
    if level is not None and (type(level) is not int or level < 0):
        raise ValueError('Supply a nonnegative temptation count')
    player = _identity(proposal.facts.get('object'))
    tempted = _temptation(graph, source, proposal, player, restrictions)
    choice = next(
        (
            edge
            for edge in graph.abilities
            if edge.output and edge.output.event == 'ring-bearer-chosen' and graph.derived_from(edge) is source
        ),
        None,
    )
    identity = _identity(selected.identity) if selected else None
    eligible: bool | None = None
    if selected and choice and identity:
        facts: dict[str, object] = {
            'actor': proposal.facts.get('actor'),
            'object': identity,
            'origin': selected.zone,
            'object_controller': selected.controller,
            'source_controller': player,
        }
        if selected.token is not None:
            facts['token'] = selected.token
        request = Observation(
            'ring-bearer-chosen', facts, {identity: selected.resolution or {}}, trigger=proposal.trigger
        )
        eligible = conjunction((_controlled(selected, player), graph.bind_pending(choice, request)[0]))
    return RingBearer(source, choice, player, identity, level, designated, tempted, conjunction((tempted, eligible)))
