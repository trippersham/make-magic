"""Evaluate one proposed participant assignment on its actual graph action.

The caller supplies identities and known occurrence facts. This consumer checks
static compatibility; it never searches subsets, supplies a board, pays a cost,
or turns the size of a deck search into an exhaustive set of game objects.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from copy import deepcopy
from dataclasses import dataclass, field, replace
from fractions import Fraction
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy import ability_participants as p
from pipeline.transforms.strategy import cel_predicates as cel
from pipeline.transforms.strategy.attachment_rules import AttachmentRules, unshrouded
from pipeline.transforms.strategy.card_rules import Endpoint, RedirectToSource
from pipeline.transforms.strategy.cel_predicates import compare_values, covers, disjoint, if_possible, number
from pipeline.transforms.strategy.cel_predicates import conjunction as _all
from pipeline.transforms.strategy.cel_predicates import disjunction as _any
from pipeline.transforms.strategy.combat_events import _identity
from pipeline.transforms.strategy.fragments import compile_fragment, object_fragment
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.joint_selection import JointParticipant, operands
from pipeline.transforms.strategy.joint_selection import evaluate as evaluate_joint
from pipeline.transforms.strategy.library_selection import evaluate_library
from pipeline.transforms.strategy.player_bindings import (
    attack_destination_guard,
    attacking,
    trigger_player,
    trigger_witness,
)
from pipeline.transforms.strategy.typed_guards import PredicateContext, supply

if TYPE_CHECKING:
    from pipeline.transforms.strategy.action_values import ActionValues
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.event_evidence import Ability, Observation
    from pipeline.transforms.strategy.regulations import Source


@dataclass(frozen=True)
class Member:
    """One proposed occurrence; position supplies characteristics, never object identity."""

    identity: str | None
    kind: Literal['object', 'player', 'spell', 'ability']
    position: int | None = None
    controller: str | None = None
    owner: str | None = None
    zone: str | None = None
    token: bool | None = None
    facts: Mapping[str, Any] = field(default_factory=dict)
    resolution: dict | None = None


@dataclass(frozen=True)
class CandidatePool:
    """Completeness is supplied evidence, not inferred from the available deck positions.

    Groups can include an empty controller/owner partition. Unknown group identity
    or an incomplete pool cannot prove that an obligatory selection is empty.
    """

    members: tuple[Member, ...]
    complete: bool = False
    groups: tuple[str, ...] = ()
    # When known, supply the affected players in APNAP or chosen team order (CR 121.2c-d).
    turn_order: tuple[str, ...] | None = None


@dataclass(frozen=True)
class StackPayment:
    """Evidence for a single offer on one target of one resolving action."""

    action: str
    target: str
    payment: str
    payer: str
    paid: bool


@dataclass(frozen=True)
class ParticipantEvidence:
    """Inputs for replaying one selection against the occurrence that uses it."""

    edge: Ability
    assignments: Mapping[str, tuple[Member, ...]]
    pools: Mapping[str, CandidatePool]
    actor: str
    affiliations: Source | None = None
    stack_payment: StackPayment | None = None
    # Only an accepted assignment can bind an occurrence. Replacing the group loses that binding.
    _action: ActionValues | None = field(init=False, default=None, repr=False, compare=False)

    # The group belongs to one combat trigger. A reconstructed player list
    # supplies neither that occurrence nor its resolution attackers.
    _attack: tuple[tuple, CandidatePool] | None = field(init=False, default=None, repr=False, compare=False)

    def matches_announcement(self, announcement: object) -> bool:
        """Intrinsic selections bind one announcement through allocation and resolution."""
        from pipeline.transforms.strategy.action_values import ActionValues

        if self._action is announcement:
            return True
        return not any(isinstance(use, ActionValues) and use.intrinsic_choices for use in (self._action, announcement))

    def chooser(self, pending: Observation) -> bool | None:
        """A self entry or attack supplies its controller before any later control change."""
        incoming, trigger = pending.trigger, self.edge.trigger
        if not incoming or not trigger or trigger.subject != 'self':
            return True
        if trigger.event != 'creature-attacks' and not trigger.is_battlefield_entry:
            return True
        facts = incoming.facts
        controller = facts.get('object_controller')
        if self.actor in ('you', 'opponent'):
            side = controller if controller in ('you', 'opponent') else facts.get('actor')
            return compare_values('eq', self.actor, side)
        return _side(facts.get('actor'), controller, self.actor)

    def amount(self, graph: CompiledGraph, edge: Ability, pending: Observation) -> tuple[bool | None, int | None]:
        if edge is not self.edge or edge.result_index is None:
            return False, None
        # A selection can supply the magnitude without proving the occurrence
        # that makes a triggered result possible. Require both on this edge.
        if edge.trigger:
            from pipeline.transforms.strategy.ability_resolution import _DAMAGE

            incoming = pending.trigger
            if incoming is None:
                return None, None
            if edge.trigger.event in _DAMAGE:
                eligible = graph.damage_listener(edge, incoming)
            else:
                eligible = incoming.check(edge.trigger, holder=edge.object_id)
            if eligible is not True:
                return eligible, None
        from pipeline.transforms.strategy.ability_selection import collection, population_test

        result = edge.printed_result
        if result and (origin := collection(result)):
            pool = self.pools.get(origin)
            if pool is None or origin not in self.assignments:
                return None, None
            chooser = self.chooser(pending)
            if chooser is not True:
                return chooser, None
            proposal = graph.participants(
                edge, self.assignments, pools=self.pools, actor=self.actor, affiliations=self.affiliations
            )
            if proposal.possible is not True:
                return proposal.possible, None
            population = Population(edge, origin, self.actor, 'resolution', pool, pending.trigger, self.affiliations)
            try:
                proof = graph.population_value(edge, population, actor=self.actor, trigger=pending.trigger)
            except ValueError:
                return False, None
            if population_test(result):
                return proof.applies, edge.quantity
            return (None if proof.amount is None else True), proof.amount
        recipient = _identity(pending.facts.get('object'))
        if not recipient:
            return None, None
        subject = getattr(edge.printed_result, 'subject', None)
        uses = None
        if isinstance(subject, p.Ref) and subject.origin in self.assignments:
            uses = {(edge.result_index, 'subject'): (recipient,)}
        proof = graph.participants(
            edge, self.assignments, pools=self.pools, actor=self.actor, context=pending.context(), uses=uses
        )
        if isinstance(result, ev.CountedResult) and ev.is_selected_value(result.quantity):
            # Selecting the empty prefix is legal. No card can provide a
            # positive amount if the pool is known to be exhausted.
            name = result.quantity.origin
            if (pool := self.pools.get(name)) and pool.complete and not pool.members:
                return False, None
        if proof.possible is not True or proof.quantity is None:
            return (False if proof.possible is False else None), None
        return True, proof.quantity


@dataclass(frozen=True)
class AssignmentResult:
    """Keep proven participants and per-owner library prefixes when a binding stays unknown."""

    possible: bool | None
    participants: Mapping[str, bool | None]
    reasons: tuple[str, ...] = ()
    library_groups: Mapping[str, Mapping[str, bool | None]] = field(default_factory=dict)
    quantity: int | None = None
    shuffled: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    draw_order: tuple[str, ...] | None = None
    evidence: ParticipantEvidence | None = field(default=None, repr=False, compare=False)

    def individual_draws(self) -> Iterator[str]:
        """CR 121.2. One opportunity per card, independent of any preceding movement count."""
        if self.possible is not True or self.draw_order is None or self.quantity is None:
            raise ValueError('Need the players, order and draw count')
        for player in self.draw_order:
            for _ in range(self.quantity):
                yield player


def _side(
    wanted: p.Side | None, actual: str | None, actor: str | None, affiliations: Source | None = None
) -> bool | None:
    if wanted in (None, 'either'):
        return True
    if not actual or not actor or actual == 'either' or actor == 'either':
        return None
    if wanted == 'opponent' and affiliations is not None:
        return affiliations.opponent(actual) if _identity(actual) else None
    return compare_values('eq' if wanted == 'you' else 'ne', actual, actor)


def _chapter_actor(
    edge: Ability, context: PredicateContext | None, actor: str | None, *, evidence: ParticipantEvidence | None = None
) -> bool | None:
    """CR 603.3a. The controller at the crossing owns the chapter, independently of who placed lore."""
    from pipeline.transforms.strategy.ability_restrictions import ChapterCrossing

    if not context or not context.trigger or not any(isinstance(r, ChapterCrossing) for r in edge.restrictions):
        return True
    if evidence is not None and evidence.edge is not edge:
        return False
    witness = trigger_witness(edge, context)
    if not witness or not edge.trigger:
        return False
    return _all(
        (
            witness.check(edge.trigger, holder=edge.object_id),
            _side('you', _identity(witness.facts.get('object_controller')), _identity(actor)),
        )
    )


def _reflexive_actor(
    graph: CompiledGraph, edge: Ability, context: PredicateContext | None, actor: str | None
) -> bool | None:
    """Use the controller of the creating activation, even when the moved card belongs to someone else."""
    if not (
        context
        and (incoming := context.trigger)
        and edge.trigger_from
        and isinstance(edge.declaration, ac.TriggeredAbility)
        and edge.declaration.created_by
    ):
        return True
    creators = graph.dependency_roles(edge)['trigger']
    if not creators or any(c is None for c in creators):
        return None
    if not all(c and c.kind == 'activated' for c in creators):
        return True
    if incoming.completed_key is None:
        return None
    creator = next((c for c in creators if c and c.key == incoming.completed_key), None)
    if not creator or any(ref not in (None, creator.source_id) for ref in (incoming.action, incoming.cause)):
        return False
    return _all(
        (
            compare_values('eq', incoming.facts.get('source'), creator.object_id),
            _side('you', _identity(incoming.facts.get('source_controller')), actor),
        )
    )


def _compatible_sides(context: PredicateContext | None, actor: str | None) -> bool:
    """Check each supplied hit against the participant actor, without requiring a seat for a side."""
    from pipeline.transforms.strategy.ability_resolution import _DAMAGE

    if not _identity(actor):
        return True
    while context:
        if context.event in _DAMAGE:
            facts = context.facts
            controller = _identity(facts.get('dealer_controller_id'))
            if controller and _side(facts.get('dealer_controller'), controller, actor) is False:
                return False
            if facts.get('victim_type') == 'player':
                victim = _identity(facts.get('object'))
                # Like 'opponent', a 'you' recipient names a side, not a seat.
                if victim and victim != 'you' and _side(facts.get('actor'), victim, actor) is False:
                    return False
        context = context.trigger
    return True


def _member_face(graph: CompiledGraph, member: Member) -> tuple[str | None, dict]:
    """A known derived occurrence uses its own characteristics, never its maker's."""
    for holder, card in graph._subjects.items():
        maker = graph._makers.get(holder)
        prefix = 'linked' if maker and maker.output and maker.output.is_battlefield_entry else 'token'
        if member.identity == f'{prefix}:{holder}':
            return member.identity, card
    if member.position is None:
        return None, {}
    if not 0 <= member.position < len(graph._cards):
        raise IndexError('Participant position outside this graph')
    if member.zone in ('library', 'hand', 'graveyard', 'command', 'sideboard'):
        return str(member.position), graph.card_at_rest(member.position)
    return str(member.position), graph._cards[member.position]


def _member_card(graph: CompiledGraph, member: Member) -> dict:
    return _member_face(graph, member)[1]


def _eligible(
    graph: CompiledGraph,
    edge: Ability,
    option: Any,
    member: Member,
    assignments: Mapping[str, tuple[Member, ...]],
    actor: str | None,
    context: PredicateContext | None,
    *,
    affiliations: Source | None = None,
    target_rules: AttachmentRules | None = None,
    retargeting: bool = False,
    at_resolution: bool = False,
    at_selection: bool = False,
    stack_identity: str | None = None,
) -> bool | None:
    if option.kind != member.kind:
        return False
    if not member.identity or (member.kind in ('ability', 'spell') and _identity(member.identity) is None):
        return None
    if isinstance(option, p.Player):
        side = _side(option.player, member.identity, actor, affiliations)
        return _all((side, None)) if any(isinstance(g, p.UnresolvedGuard) for g in option.guards) else side
    facts = {**(context.facts if context else {}), **member.facts, 'object': member.identity}
    # A candidate cannot choose the action occurrence that checks it.
    for key in ('cast_id', 'activation_id', 'actor'):
        if context and key in context.facts:
            facts[key] = context.facts[key]
        elif key != 'actor':
            facts.pop(key, None)
    # Exact identities belong to the occurrence, independent of printed card position.
    facts.update(object_controller=member.controller, object_owner=member.owner)
    if CANONICAL and member.kind == 'object':
        # CEL aliases and structural filters must read the same member. The
        # enclosing Event and sibling candidates cannot lend it an identity.
        facts.update(controller=member.controller, owner=member.owner, token=member.token, zone=member.zone)
        if getattr(option, 'destination', None) == 'battlefield' or context is None:
            facts['origin'] = member.zone
    objects = dict(context.objects) if context else {}
    holder, candidate = _member_face(graph, member)
    if at_selection and member.identity in objects:
        # Selection sees the supplied view of this occurrence. Copying later
        # uses its own definition, never temporary characteristics from here.
        candidate = objects[member.identity]
    if retargeting and member.resolution is not None:
        # A newly selected target must be legal now. An incomplete
        # snapshot cannot borrow missing properties from its printed face.
        objects[member.identity] = member.resolution
    elif candidate:
        objects[member.identity] = candidate
    # The checked holder owns source characteristics, including custom tokens.
    # A caller context cannot substitute an unrelated source or the maker.
    try:
        source = edge.subject(list(graph._cards), graph._subjects)
    except KeyError:
        source = {}
    source_id = edge.object_id
    if member.kind in ('spell', 'ability'):
        facts['kind'] = member.kind
        if isinstance(edge.declaration, ac.SpellAbility):
            # On the stack the resolving spell is an occurrence, not a deck position.
            source_id = _identity(stack_identity)
        elif source_id == member.identity:
            # A holder key can coincide with an unrelated stack ID. Keep the
            # candidate snapshot and leave an ambiguous source read unresolved.
            if context and context.facts.get('source') == source_id and not candidate:
                objects.pop(source_id, None)
            source_id = None
    if source_id is not None:
        objects[source_id] = source
    facts['source'] = source_id
    if actor is not None:
        facts['actor'] = actor
    resolution = dict(context.resolution or {}) if context else {}
    if member.resolution is not None:
        resolution[member.identity] = member.resolution
    if at_resolution:
        # The holder may itself be the target. Its printing cannot replace current evidence.
        objects[member.identity] = resolution.get(member.identity, {})
    bound = PredicateContext(
        facts,
        objects,
        resolution,
        context.cause if context else None,
        edge.source_id,
        context.trigger if context else None,
        event=context.event if context else None,
        announcement=context.announcement if context else None,
    )
    tests: list[bool | None] = []
    if target_rules and holder and member.kind == 'object' and member.zone == 'battlefield':
        # Use the face that supplied the selector's characteristics. Translate
        # named seats to the targeting action's frame only when both are known.
        same = _side('you', member.controller, actor)
        proof = graph.copies.get(holder)
        tests.append(
            None
            if proof and not proof.supported(graph)
            else target_rules.target_legal(
                holder,
                source=source,
                controller='you',
                object_controller='either' if same is None else 'you' if same else 'opponent',
            )
        )
    controller = option.controller
    if isinstance(controller, p.Ref):
        trigger = context.trigger if context else None
        if controller.origin == 'trigger' and controller.role == 'destination' and not controller.via and trigger:
            tests.append(compare_values('eq', member.controller, trigger.facts.get('attack_target')))
            tests.append(compare_values('eq', trigger.facts.get('attack_target_kind'), 'player'))
        elif isinstance(controller.origin, str) and controller.origin in assignments:
            choices = assignments[controller.origin]
            tests.append(
                _any(
                    [
                        compare_values('eq', member.controller, player.identity) if player.kind == 'player' else False
                        for player in choices
                    ]
                )
            )
        else:
            tests.append(None)
    else:
        tests.append(_side(controller, member.controller, actor, affiliations))
    fragment = object_fragment(option.fragment) if member.kind == 'object' else option.fragment
    snapshot = resolution if getattr(option, 'snapshot', 'objects') == 'resolution' else objects
    tests.append(compile_fragment(fragment)(snapshot.get(member.identity, {})))
    zone = getattr(option, 'zone', None)
    # Stack responses can produce a change on a battlefield object.
    # Its zone has no bearing on the action selected for the response.
    if member.kind in ('ability', 'spell') and (edge.response or (edge.output and edge.output.origin == 'stack')):
        zone = zone or 'stack'
        if member.kind == 'ability':
            tests.append(stack_ability(member.facts))
    if zone is not None:
        tests.append(None if member.zone is None else member.zone == zone)
    token = getattr(option, 'token', None)
    if token is not None:
        tests.append(None if member.token is None else member.token is token)
    tests.extend(g.as_guard().check(facts, objects, resolution, context=bound) for g in option.guards)
    return _all(tests)


def _library_supplier(graph: CompiledGraph, edge: Ability, role: str, name: str) -> bool | None:
    """Only the target selector on this route supplies the earlier controller."""
    for source in graph.dependency_roles(edge).get(role, ()):
        if (
            source
            and source.selection_id == name
            and source.action_id == edge.action_id
            and source.route_index == edge.route_index
            and source.mode in (None, edge.mode)
            and source.output
            and source.output.event == 'became-target'
            and source.output.origin == 'battlefield'
            and graph._available(source)
        ):
            return True
    return None


def _exile_selection(
    graph: CompiledGraph, edge: Ability, pending: Observation, evidence: ParticipantEvidence
) -> bool | None:
    """A named exile rules out other selections. Selection alone never proves a successful move."""
    from pipeline.transforms.strategy.ability_selection import is_targeting

    sources = graph.dependency_roles(edge).get('subject', ())
    if len(sources) != 1:
        return True
    source = sources[0]
    if source is None:
        return None
    if not source.result_port('card-exiled') or not isinstance(source.declaration, ac.Selecting):
        return True
    ref = _participant_ref(source.printed_result, 'subject')
    if not isinstance(ref, p.Ref) or ref.via or not isinstance(ref.origin, str):
        return True
    slot = next((s for s in source.declaration.targets if s.id == ref.origin and is_targeting(s)), None)
    if not slot:
        return True
    if evidence.edge is not source:
        return False
    selected = evidence.assignments.get(slot.id)
    if selected is None:
        return None
    identity = _identity(pending.facts.get('object'))
    return (
        _any(_all((compare_values('eq', identity, member.identity), member.token is not True)) for member in selected)
        if selected
        else False
    )


def _resolving_targets(
    graph: CompiledGraph, edge: Ability, pending: Observation, evidence: ParticipantEvidence
) -> bool | None:
    """CR 608.2b. A sibling result may resolve if at least one selected target remains legal."""
    from pipeline.transforms.strategy.ability_selection import is_targeting

    action = edge.declaration
    if not isinstance(action, ac.Selecting):
        return True
    slots = [s for s in action.targets if s.mode in (None, edge.mode) and is_targeting(s)]
    if not slots:
        return True
    source = evidence.edge
    if (
        (source is not edge and not isinstance(action, ac.SpellAbility))
        or source.action_id != edge.action_id
        or source.declaration is not action
        or source.route_index != edge.route_index
        or source.mode != edge.mode
        or not any(source is a for a in graph.abilities)
    ):
        return False
    targets = [named_participant(s) for s in slots]
    if isinstance(edge.printed_result, ev.InvestigateResult):
        # X is bound separately. A local operation need not supply a resolution.
        return True if pending.resolution is None else _surviving_target(graph, source, pending, evidence, targets)
    # ParticipantEvidence can also be supplied directly. An empty group
    # permits resolution only when the original choice allowed zero targets.
    selected = graph.participants(
        source,
        evidence.assignments,
        pools=evidence.pools,
        actor=evidence.actor,
        context=pending.context(),
        stack_identity=_identity(pending.facts.get('stack_identity')),
    )
    return _all((selected.possible, _surviving_target(graph, source, pending, evidence, targets)))


def _surviving_target(
    graph: CompiledGraph,
    edge: Ability,
    pending: Observation,
    evidence: ParticipantEvidence,
    targets: list[p.NamedSlot],
) -> bool | None:
    # CR 608.2b. Choosing no targets differs from losing every one.
    remaining: list[bool | None] = []
    for target in targets:
        members = evidence.assignments.get(target.id)
        if members is None:
            remaining.append(None)
            continue
        for chosen in members:
            if chosen.kind == 'player':
                remaining.append(True)
                continue
            current = (pending.resolution or {}).get(chosen.identity or '', {})
            valid = _current_target(graph, edge, pending, evidence, target, chosen)
            if 'zone' in current:
                valid = _all((valid, compare_values('eq', chosen.zone, current['zone'])))
            remaining.append(valid)
    return _any(remaining) if remaining else True


def fixed_group_port(edge: Ability, pending: Observation, port: Endpoint) -> Endpoint:
    """Leave result checks on the occurrence, check group membership on its assignment.

    Lowering projects the named selection onto each use so an unbound port can
    be discovered. With a complete assignment, selected_target checks the
    entire group and this member. A later change of status cannot reselect it.
    """
    action, result = edge.declaration, edge.printed_result
    if not (
        isinstance(pending.participants, ParticipantEvidence)
        and pending.participants.edge is edge
        and isinstance(action, ac.Selecting)
        and isinstance(result, (ev.ObjectResult, ev.GrantResult, ev.StatChangeResult))
        and isinstance(result.subject, p.Ref)
        and result.subject.role in (None, 'subject')
        and not result.subject.via
    ):
        return port
    for slot in action.targets:
        if not (
            isinstance(slot, p.NamedParticipant)
            and slot.id == result.subject.origin
            and slot.mode in (None, edge.mode)
            and not slot.targeting
            and slot.count.kind == 'each'
            and all(option.kind == 'object' for option in slot.options)
        ):
            continue
        # The compiler prepends one disjunction for an alternative
        # selection. Independent result guards follow that disjunction.
        if len(slot.options) > 1:
            if port.guards and port.guards[0].any_of:
                return port.model_copy(update={'guards': port.guards[1:]})
        else:
            projected = [g.as_guard() for g in slot.options[0].guards]
            if projected and port.guards[: len(projected)] == projected:
                return port.model_copy(update={'guards': port.guards[len(projected) :]})
    return port


def _uses_attack(group: p.Player) -> bool:
    """Only the admitted attack comparison calls for combat evidence."""
    return any(g.as_guard().same_constraints(attack_destination_guard()) for g in group.guards)


def attacking_recipient(graph: CompiledGraph, edge: Ability, pending: Observation) -> bool | None:
    """Check the same combat and resolution assignment for a guarded player reward."""
    from pipeline.transforms.strategy.ability_resolution import player_group

    evidence = pending.participants
    result = edge.printed_result
    if not evidence or not isinstance(edge.declaration, ac.Selecting) or not result or edge.result_index is None:
        return None
    group = player_group(edge.declaration, result)
    if not group or not _uses_attack(group):
        return None
    if evidence.edge is not edge:
        return False
    token = isinstance(result, ev.TokenResult)
    role = 'controller' if token else 'subject'
    seat = _identity(pending.facts.get('object_controller' if token else 'object'))
    if not seat:
        return None
    checks: list[bool | None] = []
    if 'source_controller' in pending.facts:
        checks.append(compare_values('eq', _identity(pending.facts['source_controller']), evidence.actor))
    attackers = None
    if evidence._attack and pending.trigger:
        key, attackers = evidence._attack
        matches = graph.combat_triggers(edge, [pending.trigger])
        checks.append(None if matches.unresolved else any(t.key == key for t in matches.triggers))
    else:
        checks.append(None)
    proposal = graph.participants(
        edge,
        evidence.assignments,
        pools=evidence.pools,
        actor=evidence.actor,
        context=pending.context(),
        attackers=attackers,
        uses={(edge.result_index, role): (seat,)},
    )
    return _all((*checks, proposal.possible))


def selected_target(graph: CompiledGraph, edge: Ability, pending: Observation) -> bool | None:
    """Bind the proposed result to the chosen occurrences. Only targets need a legality recheck."""
    from pipeline.transforms.strategy.ability_resolution import player_group
    from pipeline.transforms.strategy.ability_selection import is_targeting

    evidence = pending.participants
    action, result = edge.declaration, edge.printed_result
    if not isinstance(evidence, ParticipantEvidence) or not isinstance(action, ac.Selecting):
        return True
    # Check the receipt before replaying names that may belong to another mode.
    if isinstance(action, ac.SpellAbility) and not evidence.matches_announcement(pending.announcement):
        return False if pending.announcement is not None else None
    if edge.unresolved_actor and isinstance(result, (ev.TokenResult, ev.CountedResult)):
        group = player_group(action, result)
        if group and _uses_attack(group):
            # Both roles are checked by attacking_recipient during pending binding.
            return True
    # A local replacement of a counter's graveyard move uses the very
    # spell chosen for the counter. Check feasibility, without manufacturing
    # a completed counter or applying the replacement a second time.
    replacement = edge.replacement
    if (
        replacement
        and replacement.role == 'replacement'
        and replacement.pending
        and replacement.pending.event == 'card-enters-graveyard'
        and replacement.pending.origin == 'stack'
    ):
        cause = next(
            (a for a in graph.dependency_roles(edge).get('after', ()) if a and a.key == replacement.source), None
        )
        if not cause or not cause.output:
            return None
        if evidence.edge is not cause:
            return False
        return graph.bind_pending(cause, replace(pending, event=cause.output.event, producer_key=cause.key))[0]
    if isinstance(result, ev.EntryResult) and edge.output and edge.output.origin == 'exile' and edge.from_results:
        return _exile_selection(graph, edge, pending, evidence)
    if isinstance(action, ac.SpellAbility) and isinstance(result, (ev.SpellCopy, ev.InvestigateResult)):
        return _resolving_targets(graph, edge, pending, evidence)
    slots = {s.id: s for s in action.targets if s.mode in (None, edge.mode)}

    # CR 608.2b. An untargeted result shares the resolution of its action.
    # An empty legal choice differs from a chosen group that lost every target.
    targets = [named_participant(s) for s in slots.values() if is_targeting(s)]

    # Controller evidence alone does not assert a target assignment.
    independent = (
        isinstance(result, (ev.PlayerResult, ev.CountedResult))
        and (isinstance(result.subject, p.Player) or p.is_unguarded_you(result.subject))
    ) or (isinstance(result, ev.TokenResult) and isinstance(result.subject, p.Object))
    if independent and any(s.id in evidence.assignments for s in targets):
        actor_check = _chapter_actor(edge, pending.context(), evidence.actor, evidence=evidence)
        return _all((actor_check, _resolving_targets(graph, edge, pending, evidence)))

    def object_choice(reference: object) -> bool:
        if not isinstance(reference, p.Ref) or not isinstance(reference.origin, str):
            return False
        choice = slots.get(reference.origin)
        return (
            reference.via is None
            and reference.role in (None, 'subject')
            and isinstance(choice, p.NamedParticipant)
            and not choice.targeting
            and all(option.kind == 'object' for option in choice.options)
        )

    role = 'recipient' if isinstance(result, (ev.DamageResult, ev.AttachmentResult)) else 'subject'
    redirect = isinstance(edge.response, RedirectToSource)
    if isinstance(result, ev.ResponseOnly) and (result.response.operation == 'counter' or redirect):
        role = 'action'
    ref = _participant_ref(result, role)
    if not isinstance(ref, p.Ref) or ref.via or not isinstance(ref.origin, str):
        return _chapter_actor(edge, pending.context(), evidence.actor, evidence=evidence)
    slot = slots.get(ref.origin)
    if slot is None:
        if ref.origin == 'self' and targets and not edge.payment_component:
            # CR 608.2b. A result on self still shares the action's target
            # assignment. Choosing no targets differs from losing every one.
            if evidence.edge is not edge:
                return False
            possible = graph.participants(
                edge,
                evidence.assignments,
                pools=evidence.pools,
                actor=evidence.actor,
                context=pending.context(),
                stack_identity=_identity(pending.facts.get('stack_identity')),
            ).possible
            tests = [possible, evidence.chooser(pending), _surviving_target(graph, edge, pending, evidence, targets)]
            if edge.trigger and edge.trigger.subject == 'self' and edge.trigger.is_battlefield_entry:
                tests.append(pending.trigger.check(edge.trigger, holder=edge.object_id) if pending.trigger else None)
            return _all(tests)
        return _chapter_actor(edge, pending.context(), evidence.actor, evidence=evidence)
    if isinstance(slot, p.LibraryParticipant) and isinstance(slot.count.owner, p.LibraryOwner) and edge.player_link:
        if evidence.edge is not edge:
            return False
        owner = slot.count.owner
        return _library_supplier(graph, edge, owner.via, owner.origin)
    targeted = is_targeting(slot)
    if isinstance(result, ev.AttachmentResult):
        # A targeted bearer can still receive an untargeted Equipment choice.
        if not ((targeted or object_choice(ref)) and object_choice(result.source)):
            return _chapter_actor(edge, pending.context(), evidence.actor, evidence=evidence)
    elif not targeted and not (
        (
            (
                isinstance(result, (ev.EntryResult, ev.ObjectResult, ev.GrantResult, ev.StatChangeResult))
                or (CANONICAL and isinstance(result, ev.ReturnToPlay))
            )
            and object_choice(ref)
        )
        # A draw may use one member of an assigned group. A matching name
        # alone cannot prove the group's resolution guards.
        or (isinstance(result, ev.CountedResult) and result.event == 'draw-a-card' and player_group(action, result))
    ):
        return _chapter_actor(edge, pending.context(), evidence.actor, evidence=evidence)
    if evidence.edge is not edge:
        return False
    identity = _identity(pending.facts.get('object'))
    if redirect:
        # The event object is the new target. The selected spell is the
        # targeting source, but a selected ability is distinct from its holder.
        identity = _identity(pending.facts.get('selected_object'))
        if any(m.kind == 'spell' for m in evidence.assignments.get(ref.origin, ())):
            source = _identity(pending.facts.get('targeting_source'))
            if source and identity and source != identity:
                return False
            identity = identity or source
    if not identity or edge.result_index is None:
        return None
    uses: dict[tuple[int, str], tuple[str, ...]] = {(edge.result_index, role): (identity,)}
    if isinstance(result, ev.AttachmentResult):
        # Checking both uses together also checks this specific pair's attachment restrictions.
        attachment = _identity(pending.facts.get('attachment'))
        if not attachment:
            return None
        uses[edge.result_index, 'source'] = (attachment,)
    context = pending.context()
    if isinstance(slot, p.NamedParticipant) and slot.count.kind == 'each' and object_choice(ref):
        # A missing member property stays unknown. The later Event cannot
        # supply it to the original group, including the other candidates.
        context = replace(context, facts={})
    possible = graph.participants(
        edge,
        evidence.assignments,
        pools=evidence.pools,
        actor=evidence.actor,
        context=context,
        stack_identity=_identity(pending.facts.get('stack_identity')),
        uses=uses,
    ).possible
    if not targeted:
        if CANONICAL and targets and isinstance(result, (ev.EntryResult, ev.ReturnToPlay)):
            # CR 608.2b. A land selected for entry is not a target, but
            # losing every chosen target prevents the whole spell from resolving.
            return _all((possible, _surviving_target(graph, edge, pending, evidence, targets)))
        return possible
    member = next((m for m in evidence.assignments.get(ref.origin, ()) if m.identity == identity), None)
    if member and member.kind == 'spell' and edge.output and edge.output.origin == 'stack':
        checks = [possible]
        if pending.event == 'card-enters-graveyard':
            # CR 701.6a. Control of a spell does not determine its owner's graveyard.
            checks.append(_same_owner(pending, member, evidence.actor))
            for field in ('actor', 'zone_owner'):
                if field in pending.facts:
                    owner = pending.facts[field]
                    checks.append(
                        _side(owner, member.owner, evidence.actor)
                        if owner in ('you', 'opponent')
                        else compare_values('eq', owner, member.owner)
                    )
        if member.resolution is not None or identity in (pending.resolution or {}):
            checks.append(_current_target(graph, edge, pending, evidence, named_participant(slot), member))
        return _all(checks)
    if (
        member
        and member.kind == 'player'
        and edge.trigger
        and edge.trigger.subject == 'self'
        and edge.trigger.is_battlefield_entry
    ):
        # The selected player and the controller choosing that player can differ.
        heard = pending.trigger.check(edge.trigger, holder=edge.object_id) if pending.trigger else None
        # The trigger's relative 'you' binds the chooser when the incoming
        # entry has no distinct seat. A concrete controller still has to agree.
        incoming = pending.trigger.facts if pending.trigger else {}
        chooser = evidence.chooser(pending)
        if chooser is None and incoming.get('actor') == 'you' and 'object_controller' not in incoming:
            chooser = True if _identity(evidence.actor) and evidence.actor != 'either' else None
        return _all((possible, heard, chooser))
    if not member or member.kind != 'object':
        return possible
    checks = [possible, evidence.chooser(pending), _same_owner(pending, member, evidence.actor)]
    if isinstance(result, ev.PlacementResult) and 'placer' in pending.facts:
        # Lowering admits only the acting player as placer. The target
        # controller and the source's current controller can both differ.
        checks.append(_side('you', pending.facts['placer'], evidence.actor))
    # CR 608.2b. A supplied current image can rule out a once-legal
    # target. A move's resulting image is not a new target selection.
    if not isinstance(result, ev.ReturnToPlay) and (
        member.resolution is not None
        or identity in (pending.resolution or {})
        or (isinstance(result, ev.ObjectResult) and result.event == 'card-exiled' and pending.trigger is not None)
    ):
        checks.append(_current_target(graph, edge, pending, evidence, named_participant(slot), member))
    return _all(checks)


def _same_owner(pending: Observation, member: Member, actor: str | None) -> bool | None:
    """Control can change. Ownership of the selected object cannot."""

    def matches(owner: object) -> bool | None:
        if owner in ('you', 'opponent'):
            return _side(owner, member.owner, actor)
        return True if owner is None else compare_values('eq', owner, member.owner)

    return _all(matches(pending.facts.get(name)) for name in ('object_owner', 'owner'))


def _participant_ref(result: object, role: str) -> object:
    if role == 'controller' and isinstance(result, ev.TokenResult) and isinstance(result.subject, p.LinkedToken):
        return result.subject.controller
    if (
        CANONICAL
        and role == 'action'
        and isinstance(result, ev.ResponseOnly)
        and result.response.operation == 'counter'
    ):
        return getattr(result.response, 'action', None)
    return getattr(result, role, None)


def exile_target(graph: CompiledGraph, edge: Ability, pending: Observation) -> bool | None:
    """Replay an X-sized target group before using one member in a pending move."""
    from pipeline.transforms.strategy.ability_selection import count_references, is_targeting
    from pipeline.transforms.strategy.action_values import ActionValues

    action, result = edge.declaration, edge.printed_result
    if not isinstance(action, ac.Selecting) or not isinstance(result, (ev.ObjectResult, ev.ReturnToZone)):
        return True
    ref = result.subject
    if not isinstance(ref, p.Ref) or ref.via:
        return True
    slot = next((s for s in action.targets if s.id == ref.origin and s.mode in (None, edge.mode)), None)
    if not slot or not is_targeting(slot) or not any(value.origin == 'action' for value in count_references(slot)):
        return True

    evidence, use = pending.participants, pending.announcement
    if (
        not isinstance(evidence, ParticipantEvidence)
        or not isinstance(use, ActionValues)
        or evidence._action is not use
    ):
        return None
    if evidence.edge is not edge:
        return False
    identity = _identity(pending.facts.get('object'))
    if not identity or edge.result_index is None or not _identity(evidence.actor):
        return None
    if use.identity_field == 'cast_id' and pending.facts.get('caster') not in (None, use.actor):
        return False
    allowed = graph.participants(
        edge,
        evidence.assignments,
        pools=evidence.pools,
        actor=evidence.actor,
        context=pending.context(),
        uses={(edge.result_index, 'subject'): (identity,)},
    ).possible
    if allowed is not True:
        return allowed
    member = next(m for m in evidence.assignments[slot.id] if m.identity == identity)
    return _current_target(graph, edge, pending, evidence, named_participant(slot), member)


def returned_tapped(graph: CompiledGraph, edge: Ability, pending: Observation) -> bool | None:
    """CR 110.5b. Apply the selected card's own entry state before replacements."""
    result, proof = edge.printed_result, pending.participants
    if (
        not isinstance(result, ev.ReturnToPlay)
        or not isinstance(result.subject, p.Ref)
        or not proof
        or proof.edge is not edge
    ):
        return None
    name = result.subject.origin
    if not isinstance(name, str):
        return None
    members = [m for m in proof.assignments.get(name, ()) if m.identity == pending.facts.get('object')]
    if len(members) != 1 or (position := members[0].position) is None or position in graph.incomplete:
        return None
    for rule in graph.abilities:
        if rule.object_id != str(position) or not isinstance(rule.declaration, ac.StaticAbility):
            continue
        entry = rule.printed_result
        if isinstance(entry, ev.EntryResult) and ev.own_tapped_entry(entry):
            if isinstance(entry.tapped, ev.TappedWhen):
                from pipeline.transforms.strategy.replacement_rules import conditional_tapped

                return conditional_tapped(graph, rule, pending, entry.tapped)
            if (
                rule.optional
                or rule.conditions
                or rule.requires
                or not rule.output
                or rule.output.guards
                or isinstance(entry, ev.EntryState)
            ):
                return None
            return True
    return False


def return_target(
    graph: CompiledGraph, edge: Ability, pending: Observation, *, for_payment: bool = False
) -> bool | None:
    """Bind one proposed return to its selected occurrence, even when several cards were chosen."""
    trigger, result, action = edge.trigger, edge.printed_result, edge.declaration
    if (
        not isinstance(action, ac.Selecting)
        or not isinstance(result, ev.ReturnToPlay)
        or not isinstance(result.subject, p.Ref)
        or not isinstance(result.subject.origin, str)
        or result.subject.via
    ):
        return True
    self_cast = (
        trigger is not None
        and (trigger.event, trigger.subject, trigger.actor) == ('spell-cast', 'self', 'you')
        and isinstance(action, ac.TriggeredAbility)
        and isinstance(result, ev.ControlledReturnToPlay)
        and edge.single_target
    )
    evidence = pending.participants
    # A self-cast requires the caster and target together. Other routes can
    # be inspected without a selection, but must honor one when supplied.
    if not self_cast and (not CANONICAL or evidence is None):
        return True
    slots = {s.id: s for s in action.targets if s.mode in (None, edge.mode)}
    slot = slots.get(result.subject.origin)
    if not slot or not (target := named_participant(slot)).targeting:
        return True

    tests: list[bool | None] = []
    incoming = pending.trigger if self_cast else None
    if self_cast:
        tests.append(incoming.check(trigger, holder=edge.object_id) if incoming and trigger else None)
    if incoming:
        tests.append(incoming.action in (None, edge.source_id))
        # The action names the listener. Both producer citations must identify
        # a single cast of the triggering spell.
        if incoming.cause is not None or incoming.producer_key is not None:
            tests.append(
                any(
                    cast.object_id == edge.object_id
                    and incoming.cause in (None, cast.source_id)
                    and incoming.producer_key in (None, cast.key)
                    for cast, port in graph.supplies
                    if port.event == 'spell-cast' and port.subject == 'self'
                )
            )
        for key in ('cast_id', 'caster'):
            if pending.facts.get(key) is not None:
                tests.append(compare_values('eq', pending.facts[key], incoming.facts.get(key)))

    if not evidence or edge.result_index is None:
        return _all((*tests, None))
    if evidence.edge is not edge or (set(evidence.assignments) | set(evidence.pools)) - slots.keys():
        return False
    # A side can contradict the self-cast without naming an opposing seat.
    if evidence.actor == 'opponent':
        return False
    actor = _identity(evidence.actor)
    if not actor:
        return _all((*tests, None))
    # A concrete selection needs the caster's seat, independently of entry control.
    if self_cast and actor != 'you':
        caster = incoming.facts.get('caster') if incoming else None
        tests.append(compare_values('eq', actor, _identity(caster)))
    selected = evidence.assignments.get(target.id)
    if selected is None:
        return _all((*tests, None))
    if self_cast and len(selected) != 1:
        return False
    if for_payment:
        # CR 608.2b. A resolution price may be offered if any target remains
        # legal. An optional empty choice or another target group needs a
        # separate check and cannot be ruled out by this one group.
        from pipeline.transforms.strategy.ability_selection import is_targeting

        if any(is_targeting(s) and s.id != target.id for s in slots.values()):
            return True
        assigned = graph.participants(
            edge, evidence.assignments, pools=evidence.pools, actor=actor, context=pending.context()
        )
        tests.append(assigned.participants.get(target.id))
        if selected:
            tests.append(_any(_current_target(graph, edge, pending, evidence, target, m) for m in selected))
        return _all(tests)
    identity = _identity(pending.facts.get('object'))
    if not identity:
        tests.append(None)
    assignment = graph.participants(
        edge,
        evidence.assignments,
        pools=evidence.pools,
        actor=actor,
        context=pending.context(),
        uses={(edge.result_index, 'subject'): (identity,)} if identity else None,
    )
    tests.append(assignment.possible)
    # A sole target still supplies owner evidence when the proposed identity is missing.
    member = selected[0] if len(selected) == 1 else next((m for m in selected if m.identity == identity), None)
    if member is None:
        return _all((*tests, None))
    tests.append(_same_owner(pending, member, actor))
    tests.append(_current_target(graph, edge, pending, evidence, target, member))
    return _all(tests)


def token_controller(edge: Ability, pending: Observation) -> bool | None:
    """CR 111.2. For ordinary creation, check both the owner and initial controller against the creator."""
    actor = pending.facts.get('actor')
    evidence = pending.participants
    if evidence and evidence.edge is not edge:
        # A single selection may feed both a move and an independent
        # creation on the same action. Never join two separate casts.
        use = pending.announcement
        if not use or evidence._action is not use or evidence.edge.declaration is not edge.declaration:
            return False
    source = _identity(evidence.actor) if evidence else None
    if source == 'you':
        source = None

    def creator(value: object) -> bool | None:
        if value is None:
            return True
        if value in ('you', 'opponent'):
            if actor in ('you', 'opponent'):
                return actor == value
            return _side(value, _identity(actor), source)
        if actor in ('you', 'opponent'):
            return _side(actor, _identity(value), source)
        return compare_values('eq', _identity(value), _identity(actor))

    # CR 603.10a. A self-death trigger belongs to the controller just
    # before the move, even when the token's original maker is still present.
    trigger = edge.trigger
    hit = pending.trigger
    if trigger and trigger.event == 'permanent-dies' and trigger.subject == 'self' and hit and source:
        destination = True
        if hit.event == 'permanent-sacrificed':
            destination = compare_values('eq', hit.facts.get('destination'), 'graveyard')
            hit = replace(hit, event='permanent-dies')
        prior = _identity(hit.facts.get('object_controller_before_move'))
        history = _all(
            (
                destination,
                hit.check(trigger, holder=edge.object_id),
                compare_values('eq', source, prior if prior != 'you' else None),
            )
        )
    else:
        history = True
    values = [pending.facts.get(name) for name in ('object_controller', 'object_owner', 'owner')]
    seats = [value for value in values if value is not None and value not in ('you', 'opponent')]
    return _all([history, *(creator(v) for v in values), *(compare_values('eq', v, seats[0]) for v in seats[1:])])


def selected_token(
    graph: CompiledGraph, edge: Ability, pending: Observation, ref: p.Ref, *, creature: bool = False
) -> bool | None:
    """Bind a copy to the surviving original on this branch, independent of the new token."""
    evidence = pending.participants
    if not evidence:
        return None
    action = edge.declaration
    if evidence.edge is not edge or not isinstance(ref.origin, str) or not isinstance(action, ac.Selecting):
        return False
    slots = {s.id: s for s in action.targets if s.mode in (None, edge.mode)}
    slot = slots.get(ref.origin)
    if not isinstance(slot, p.NamedParticipant) or (evidence.assignments.keys() | evidence.pools.keys()) - slots.keys():
        return False
    selected = evidence.assignments.get(ref.origin)
    if selected is None:
        return None
    if len(selected) != 1:
        return False
    member = selected[0]
    assignment = graph.participants(
        edge, evidence.assignments, pools=evidence.pools, actor=evidence.actor, context=pending.context()
    )
    current = member
    checks = [assignment.possible]
    if creature:
        # A creature-copy receipt needs a creature at resolution even if the
        # selector also admits other permanents. The original can change hands.
        from pipeline.transforms.strategy.entrant_copy import copy_details

        image = {**(pending.resolution or {}).get(member.identity or '', {}), **(member.resolution or {})}
        token = _identity(pending.facts.get('object'))
        checks.append(compile_fragment('t:creature')(image))
        checks.append(copy_details(image, pending.objects.get(token) if token else None))
        if 'controller' in image:
            current = replace(member, controller=image['controller'])
    return _all(
        (
            *checks,
            _current_target(graph, edge, pending, evidence, slot, current),
            compare_values('ne', member.identity, pending.facts.get('object')),
            compare_values('eq', member.identity, pending.facts.get('original', member.identity)),
        )
    )


def linked_token_target(graph: CompiledGraph, edge: Ability, pending: Observation) -> bool | None:
    """CR 608.2b. Recheck the sole target supplying the creator, independent of the move."""
    from pipeline.transforms.strategy.ability_selection import is_targeting, slot_bounds

    action = edge.declaration
    if not isinstance(action, ac.Selecting):
        return None
    slots = [s for s in action.targets if s.mode in (None, edge.mode) and is_targeting(s)]
    # Only a single ungrouped target can discharge this check on its own.
    if len(slots) != 1 or slot_bounds(slots[0])[1] != 1:
        return True
    slot = named_participant(slots[0])
    suppliers = graph.dependency_roles(edge).get('controller-before-move', ())
    if slot.group_by:
        return True
    if not any(s and s.selection_id == slot.id and any(s is a for a in graph.abilities) for s in suppliers):
        return None
    evidence = pending.participants
    if not evidence:
        return None
    if evidence.edge is not edge:
        return False
    selected = evidence.assignments.get(slot.id)
    if selected is None:
        return None
    if len(selected) != 1:
        return False  # Declining an optional target leaves no creator.
    member = selected[0]
    context = pending.context()
    original = graph.participants(
        edge, evidence.assignments, pools=evidence.pools, actor=evidence.actor, context=context
    )
    tests = [original.possible, compare_values('ne', member.identity, pending.facts.get('object'))]
    if edge.trigger and pending.trigger:
        tests.append(pending.trigger.check(edge.trigger, holder=edge.object_id))
    # Selection uses the original controller. Both eligibility and creation
    # use the controller immediately before the attempted move.
    image = {**(pending.resolution or {}).get(member.identity or '', {}), **(member.resolution or {})}
    if 'controller' in image:
        member = replace(member, controller=image['controller'])
    actor = pending.facts.get('actor')
    if actor in ('you', 'opponent'):
        tests.append(_side(actor, member.controller, evidence.actor))
    else:
        tests.append(compare_values('eq', actor, member.controller))
    # Multiple opponents can satisfy the same side. Only the selected
    # permanent's controller can create this token.
    for field_name in ('object_controller', 'object_owner', 'owner'):
        value = pending.facts.get(field_name)
        if value is not None and value not in ('you', 'opponent'):
            tests.append(compare_values('eq', _identity(value), _identity(member.controller)))
    tests.append(_current_target(graph, edge, pending, evidence, slot, member))
    return _all(tests)


def _current_target(
    graph: CompiledGraph,
    edge: Ability,
    pending: Observation,
    evidence: ParticipantEvidence,
    slot: p.NamedSlot,
    member: Member,
) -> bool | None:
    """Recheck the affected participant at resolution, independent of its siblings."""
    return current_target(graph, edge, pending.context(), evidence.assignments, evidence.actor, slot, member)


def current_target(
    graph: CompiledGraph,
    edge: Ability,
    context: PredicateContext,
    assignments: Mapping[str, tuple[Member, ...]],
    actor: str | None,
    slot: p.NamedSlot,
    member: Member,
) -> bool | None:
    """Check the same assigned target under the supplied resolution snapshot."""
    # Both inputs describe the same occurrence. Reject contradictory fields
    # before either snapshot can mask the other.
    supplied = (context.resolution or {}).get(member.identity or '')
    if supplied is None and member.resolution is None:
        return None
    local = member.resolution or {}
    if supplied and any(local[k] != supplied[k] for k in local.keys() & supplied.keys()):
        return False
    image = {**(supplied or {}), **local}
    # A return supplies a post-move battlefield image. Its destination
    # cannot replace the zone in which the card was selected.
    zone = image.get('zone', member.zone)
    if isinstance(edge.printed_result, ev.ReturnToPlay) and zone == edge.printed_result.destination:
        zone = member.zone
    current = replace(member, resolution=image, zone=zone, controller=image.get('controller', member.controller))
    eligible = _any(
        _eligible(graph, edge, option, current, assignments, actor, context, at_resolution=True)
        for option in slot.options
    )
    if slot.targeting and member.kind == 'object' and zone == 'battlefield':
        return _all((eligible, unshrouded(image)))
    return eligible


def _scalar(amount: p.CountOperand, scalars: Mapping[tuple[str, str], int]) -> int | None:
    value = amount if isinstance(amount, int) else scalars.get((amount.origin, amount.property))
    if type(value) is not int or value < 0:
        return None
    return cel.adjust(value, amount.plus) if isinstance(amount, p.Offset) else value


def _count(
    count: p.Count,
    selected: tuple[Member, ...],
    pool: CandidatePool | None,
    scalars: Mapping[tuple[str, str], int],
    graph: CompiledGraph,
    context: PredicateContext | None,
) -> bool | None:
    size = len(selected)
    if isinstance(count, p.ManaValueBudget):
        limit = _scalar(count.maximum, scalars)
        values = []
        for member in selected:
            if count.snapshot == 'resolution':
                card = member.resolution or (
                    (context.resolution or {}).get(member.identity or '', {}) if context else {}
                )
            else:
                card = _member_card(graph, member)
            value = card.get('cmc')
            values.append(value if number(value) and value >= 0 else None)
        if limit is None:
            return None
        # Preserve the exact sum before comparing it with the integral budget.
        known = sum((Fraction(value) for value in values if value is not None), Fraction())
        accepted = compare_values('lte', known.numerator, limit * known.denominator)
        if accepted is False:
            return False
        return None if None in values else accepted
    if isinstance(count, p.CountRange):
        return _all([compare_values('gte', size, count.minimum), compare_values('lte', size, count.maximum)])
    if isinstance(count, p.BoundedCount):
        wanted = _scalar(count.amount, scalars)
        if wanted is None:
            return None
        return compare_values('eq' if count.kind == 'exact' else 'lte', size, wanted)
    if isinstance(count, p.PossibleCount):
        return if_possible(size, count.amount, len(pool.members) if pool else 0, complete=bool(pool and pool.complete))
    if count.kind == 'any':
        return True
    # Each known eligible member is required, even if the search is incomplete.
    if pool is None:
        return None
    return _all(
        [covers((s.identity for s in selected), (m.identity for m in pool.members)), True if pool.complete else None]
    )


def named_participant(slot: p.Declaration) -> p.NamedSlot:
    """Use one evaluator for old slots; preserve their authored numeric bounds exactly."""
    if isinstance(slot, p.NamedSlot):
        return slot
    from pipeline.transforms.strategy.ability_selection import slot_options

    options = slot_options(slot)
    eligible = [o.model_dump(exclude={'id', 'minimum', 'maximum', 'mode', 'distinct_from'}) for o in options]
    return p.NamedParticipant.model_validate(
        {
            'id': slot.id,
            'eligible': {'one_of': slot.model_dump()['one_of']} if isinstance(slot, p.Alternatives) else eligible[0],
            'count': {'kind': 'range', 'minimum': slot.minimum, 'maximum': slot.maximum},
            'targeting': True,
            'mode': slot.mode,
            'distinct_from': slot.distinct_from,
            'group_by': None,
        }
    )


def _group_count(
    decl: p.NamedSlot,
    selected: tuple[Member, ...],
    pool: CandidatePool | None,
    scalars: Mapping[tuple[str, str], int],
    graph: CompiledGraph,
    context: PredicateContext | None,
    assignments: Mapping[str, tuple[Member, ...]],
) -> bool | None:
    if not decl.group_by:
        return _count(decl.count, selected, pool, scalars, graph, context)
    group = decl.group_by
    selected_groups = {getattr(m, group) for m in selected}
    pool_groups = {getattr(m, group) for m in pool.members} if pool else set()
    known = (selected_groups | pool_groups | set(pool.groups if pool else ())) - {None}
    # A declared list of players supplies the exact partitions, including
    # those with no objects. It does not prove the available object pool.
    complete_groups = False
    if group == 'controller' and len(decl.options) == 1:
        supplier = getattr(decl.options[0], 'controller', None)
        if isinstance(supplier, p.Ref) and isinstance(supplier.origin, str) and supplier.origin in assignments:
            players = assignments[supplier.origin]
            if all(m.kind == 'player' and m.identity is not None for m in players):
                complete_groups = True
                known = {m.identity for m in players if m.identity is not None}
                if None in selected_groups:
                    return None
    tests = []
    for identity in known:
        members = tuple(m for m in selected if getattr(m, group) == identity)
        local = (
            CandidatePool(
                tuple(m for m in pool.members if getattr(m, group) == identity),
                complete=pool.complete and None not in pool_groups,
            )
            if pool
            else None
        )
        tests.append(_count(decl.count, members, local, scalars, graph, context))
    if None in selected_groups or None in pool_groups:
        tests.append(None)
    # An upper bound admits empty unobserved partitions. Exact/each counts need
    # a complete partition domain to prove no required player was omitted.
    optional = isinstance(decl.count, p.UnboundedCount) and decl.count.kind == 'any'
    optional |= isinstance(decl.count, p.BoundedCount) and decl.count.kind == 'up-to'
    optional |= isinstance(decl.count, p.CountRange) and decl.count.minimum == 0
    optional |= isinstance(decl.count, p.ManaValueBudget)
    if not optional and not complete_groups and (pool is None or not pool.complete):
        tests.append(None)
    return _all(tests)


def _attachment_uses(
    graph: CompiledGraph,
    rules: AttachmentRules,
    action: ac.Ability,
    slots: Mapping[str, p.NamedSlot],
    assignments: Mapping[str, tuple[Member, ...]],
    uses: Mapping[tuple[int, str], tuple[str, ...]],
    context: PredicateContext | None,
) -> list[bool | None]:
    """Check each proposed attachment independently of choosing the shared recipient."""
    members = {member.identity: member for group in assignments.values() for member in group if member.identity}
    tests: list[bool | None] = []

    def card(member: Member, ref: object) -> dict | None:
        origin = ref.origin if isinstance(ref, p.Ref) and isinstance(ref.origin, str) else None
        decl = slots.get(origin) if origin else None
        snapshot = (context.resolution or {}).get(member.identity or '') if context else None
        if member.resolution is not None:
            # A member and an Event image describe one occurrence at resolution.
            # Neither can restore an ability the other explicitly rules out.
            local = member.resolution
            if snapshot and any(snapshot[key] != local[key] for key in snapshot.keys() & local.keys()):
                tests.append(False)
            snapshot = {**(snapshot or {}), **local}
        if decl and any(getattr(option, 'snapshot', None) == 'resolution' for option in decl.options):
            return snapshot
        return snapshot if snapshot is not None else _member_card(graph, member)

    def canonical(member: Member) -> str:
        if graph.is_token_identity(member.identity):
            return member.identity or ''
        return str(member.position) if member.position is not None else member.identity or ''

    for ordinal, result in enumerate(action.effects):
        if not isinstance(result, ev.AttachmentResult):
            continue
        sources, recipients = uses.get((ordinal, 'source')), uses.get((ordinal, 'recipient'))
        if sources is None and recipients is None:
            continue
        if sources is None or recipients is None:
            tests.append(None)
            continue
        if not sources:
            continue
        if len(recipients) == 1:
            recipients = recipients * len(sources)
        if len(sources) != len(recipients):
            tests.append(False)
            continue
        for source_id, recipient_id in zip(sources, recipients, strict=True):
            source, recipient = members.get(source_id), members.get(recipient_id)
            if source is None or recipient is None:
                tests.append(None)
                continue
            if source_id == recipient_id:
                tests.append(False)
                continue
            attachment, target = card(source, result.source), card(recipient, result.recipient)
            if attachment is None or target is None:
                tests.append(None)
                continue
            left, right = canonical(source), canonical(recipient)
            if left == right:
                # Two occurrences can share one printed position. That position
                # alone cannot establish which attachment restrictions apply.
                tests.append(None)
                continue
            relative = (
                None
                if not source.controller or not recipient.controller
                else ('you' if source.controller == recipient.controller else 'opponent')
            )
            if compile_fragment('t:aura')(attachment) is True and recipient.token is None:
                tests.append(None)
                continue
            tests.append(
                rules.legal(
                    left,
                    attachment,
                    None if recipient.kind == 'player' else target,
                    recipient_id=right,
                    actor=relative,
                    token=recipient.token is True,
                    printed=_member_card(graph, source)
                    if source.resolution is not None or (context and source_id in (context.resolution or {}))
                    else None,
                )
            )
    return tests


def found_reference(result: object) -> p.Ref | None:
    """A direct use of the found card preserves its identity through reveals and moves."""
    ref = _participant_ref(result, 'subject')
    return ref if isinstance(ref, p.Ref) and ref.role == 'found' and ref.via is None else None


def _found_subject(
    graph: CompiledGraph,
    edge: Ability,
    uses: Mapping[tuple[int, str], tuple[str, ...]],
    context: PredicateContext | None,
) -> bool | None:
    """Compare the named search group with its direct use.

    The compiler exports the search's found role. A single receipt cannot
    establish the group. Only an explicit empty list establishes zero members.
    """
    ref = found_reference(edge.printed_result)
    sources = graph.dependency_roles(edge).get('subject', ())
    if not ref or edge.result_index is None or len(sources) != 1:
        return None
    search = sources[0]
    if (
        not search
        or search.declaration is not edge.declaration
        or search.action_id != edge.action_id
        or search.route_index != edge.route_index
        or search.result_index is None
        or not isinstance(result := search.printed_result, ev.SearchResult)
        or result.result_id != ref.origin
        or not result.found
        or result.maximum is None
    ):
        return None
    found = uses.get((search.result_index, 'found'))
    placed = uses.get((edge.result_index, 'subject'))
    if found is None or placed is None:
        return None
    checks = [compare_values('lte', len(found), result.maximum, strict=True)]
    selected = tuple(map(_identity, found))
    entrants = tuple(map(_identity, placed))
    for group in (selected, entrants):
        known = [item for item in group if item is not None]
        checks.append(len(known) == len(set(known)))
    if isinstance(result, ev.JointSearchResult):
        resolution = context.resolution if context else None
        cards = [(resolution or {}).get(key, {}) if key else {} for key in selected]
        eligible = compile_fragment(object_fragment(result.found.fragment))
        checks.extend(eligible(card) for card in cards)
        if len(cards) == 2:
            checks.append(evaluate_joint(result.joint_condition, cards[0], cards[1]))
    return _all((*checks, covers(selected, entrants), covers(entrants, selected)))


def _library_alias(
    graph: CompiledGraph, edge: Ability, ordinal: int, result: str, slots: Mapping[str, p.NamedSlot]
) -> str | None:
    """Trace a later use to one admitted library move, without authorizing the use."""
    if edge.action_id is None:
        return None
    matches = [
        prior.selection_id
        for prior in graph.abilities
        if prior.action_id == edge.action_id
        and prior.route_index == edge.route_index
        and prior.mode in (None, edge.mode)
        and prior.result_index is not None
        and prior.result_index < ordinal
        and prior.selection_id is not None
        and prior.selection_id in slots
        and isinstance(slots[prior.selection_id].count, p.LibraryCount)
        and prior.output
        and prior.output.origin == 'library'
        and getattr(prior.printed_result, 'result_id', None) == result
    ]
    return matches[0] if len(matches) == 1 else None


def stack_ability(facts: Mapping[str, Any]) -> bool:
    """A stack object may omit its subtype. Static and mana abilities cannot be stack objects."""
    return (
        facts.get('ability_kind') in (None, 'activated', 'triggered', 'delayed')
        and facts.get('mana_ability') is not True
    )


def stack_target(stack_identity: str | None, member: Member) -> bool | None:
    """CR 115.5 compares exact stack occurrences, never an ability's source permanent."""
    if member.kind not in ('spell', 'ability'):
        return True
    if member.kind == 'ability' and not stack_ability(member.facts):
        return False
    distinct = compare_values('ne', _identity(stack_identity), _identity(member.identity))
    # CR 601.2h-i, 602.2 and 117.1. A response requires the original
    # action to have finished paying. A copy need not have been cast or
    # activated. The response has its own independent costs.
    facts = member.facts
    if CANONICAL and member.kind == 'spell' and facts.get('copy') is not True and 'paid' in facts:
        paid = compare_values('eq', facts['paid'], True, strict=True)
        same = compare_values('eq', facts.get('cast_id'), member.identity)
        return _all((distinct, paid, same))
    if (
        CANONICAL
        and member.kind == 'ability'
        and facts.get('ability_kind') == 'activated'
        and facts.get('copy') is not True
        and 'paid' in facts
    ):
        return _all((distinct, compare_values('eq', facts['paid'], True, strict=True)))
    return distinct


def _independent_stack_group(edge: Ability, slots: Mapping[str, p.NamedSlot]) -> str | None:
    """An exhaustive group resolves alone only in the absence of shared choices and dependencies."""
    result = edge.printed_result
    if not (
        edge.output
        and edge.output.origin == 'stack'
        and isinstance(result, (ev.CounterResult, ev.ObjectResult))
        and isinstance(result.subject, p.Ref)
        and isinstance(result.subject.origin, str)
        and result.subject.origin in slots
        and not (result.after or result.check or result.requires or result.subject.via)
    ):
        return None
    for slot in slots.values():
        if not (
            isinstance(slot, p.NamedParticipant)
            and slot.count.kind == 'each'
            and not (slot.targeting or slot.group_by or slot.distinct_from)
            and isinstance(slot.eligible, (p.Spell, p.AbilityParticipant))
            and not isinstance(slot.eligible.controller, p.Ref)
        ):
            return None
    return result.subject.origin


def _consistent_stack(
    edge: Ability,
    stack_identity: str | None,
    assignments: Mapping[str, tuple[Member, ...]],
    pools: Mapping[str, CandidatePool],
) -> bool | None:
    """Keep one kind per occurrence and one known printing per spell across all stack evidence."""
    from pipeline.transforms.strategy.provision_copies import stack_member

    kinds: dict[str, set[str]] = {'spell': set(), 'ability': set()}
    printings: dict[str, int] = {}
    acting = stack_member(edge, stack_identity)
    for group in ((acting,), *assignments.values(), *(pool.members for pool in pools.values())):
        for member in group:
            if member.kind in kinds and (identity := _identity(member.identity)):
                kinds[member.kind].add(identity)
                if (
                    member.kind == 'spell'
                    and member.position is not None
                    and printings.setdefault(identity, member.position) != member.position
                ):
                    return False
    return disjoint(kinds['spell'], kinds['ability'])


@dataclass(frozen=True)
class PriorTargets:
    """Selection-time evidence. Recheck it on the same admitted action and mode."""

    assignments: Mapping[str, tuple[Member, ...]]
    stack_identity: str | None
    actor: str | None
    context: PredicateContext | None = None


def evaluate_participants(
    graph: CompiledGraph,
    edge: Ability,
    assignments: Mapping[str, tuple[Member, ...]],
    *,
    pools: Mapping[str, CandidatePool] | None = None,
    attackers: CandidatePool | None = None,
    scalars: Mapping[tuple[str, str], int] | None = None,
    uses: Mapping[tuple[int, str], tuple[str, ...]] | None = None,
    actor: str | None = None,
    affiliations: Source | None = None,
    context: PredicateContext | None = None,
    stack_identity: str | None = None,
    prior: PriorTargets | None = None,
) -> AssignmentResult:
    """Check declarations and supplied role uses on one actual action and mode.

    Scalar keys are (announcement|result, supplier). Uses are (zero-based result
    index, role) -> occurrence identities. A supplied use must preserve the named
    binding; it may select members of a declared group but cannot replace them.
    For a direct placement, supply both the search's found identities and the
    entry's subject identities. Joint searches also check resolution cards. Bind each
    proposed member separately for library eligibility and a receipt.
    Attackers are proposed occurrences at resolution. One attacker must
    supply both the selected controller and the triggering player destination.
    Missing assignments remain unknown. Unknown or out-of-scope names are errors.
    This result describes the participant constraints, not complete effect legality.
    """
    if not any(candidate is edge for candidate in graph.abilities):
        raise ValueError('The ability must belong to this graph')
    action = edge.declaration
    if not isinstance(action, ac.Selecting):
        return AssignmentResult(None, {}, ('No participant declaration on this ability',))
    from pipeline.transforms.strategy.ability_selection import selected_slots
    from pipeline.transforms.strategy.action_values import ActionValues

    announcement = context.announcement if context else None
    proposal = (
        announcement
        if CANONICAL and isinstance(action, ac.SpellAbility) and isinstance(announcement, ActionValues)
        else None
    )
    modes = proposal.modes if proposal and proposal.intrinsic_choices and proposal.owns(graph, edge) else ()
    selected_declarations = selected_slots(action, edge.mode, modes)
    slots = {s.id: named_participant(s) for s in selected_declarations}
    if len(slots) != len(selected_declarations):
        raise ValueError('Duplicate participant declaration')
    if (set(assignments) | set(pools or {})) - slots.keys():
        raise ValueError('Unknown or out-of-scope participant declaration')
    approved = None
    if prior is not None:
        approved = graph.participants(
            edge, prior.assignments, stack_identity=prior.stack_identity, actor=prior.actor, context=prior.context
        )
    results: dict[str, bool | None] = {}
    reasons: list[str] = []
    library_groups: dict[str, Mapping[str, bool | None]] = {}
    pools, scalars = pools or {}, dict(scalars or {})
    # A loose scalar is never proof of an action occurrence or a computed X.
    scalars.pop(('action', 'chosen_x'), None)
    scalars.pop(('action', 'effective_x'), None)
    use = None
    cast_valid: bool | None = True
    if CANONICAL and isinstance(action, ac.SpellAbility):
        scalars.pop(('payment', 'action'), None)
        if proposal and proposal.intrinsic_choices and context:
            facts = context.facts
            cast_valid = _all(
                (
                    proposal.owns(graph, edge),
                    context.action == edge.source_id,
                    compare_values('eq', facts.get('cast_id'), proposal.identity),
                    actor in (None, proposal.actor),
                    facts.get('caster') in (None, proposal.actor),
                    context.event is not None or facts.get('actor') in (None, proposal.actor),
                    context.event != 'spell-cast'
                    or (
                        facts.get('actor') in (None, 'you', proposal.actor)
                        and facts.get('object', edge.object_id) == edge.object_id
                        and facts.get('source', edge.object_id) == edge.object_id
                    ),
                    stack_identity in (None, proposal.identity),
                    proposal.modes_allowed,
                )
            )
            if cast_valid is True and proposal.kicker_count is not None:
                scalars['payment', 'action'] = proposal.kicker_count
        elif isinstance(action.choices, ac.ConditionalChoices):
            cast_valid = None
    if context and context.announcement is not None:
        evidence = context.announcement
        scalars.pop(('announcement', 'X'), None)
        if context.action != edge.source_id or (
            isinstance(evidence, ActionValues)
            and (not evidence.owns(graph, edge) or actor not in (None, evidence.actor))
        ):
            context = replace(context, announcement=None)
        else:
            if isinstance(evidence, ActionValues) and actor == evidence.actor:
                use = evidence
            names = frozenset(('announcement.X', 'action.chosen_x', 'action.effective_x'))
            for name, value in supply(names, context).items():
                if type(value) is int:
                    origin, prop = name.split('.')
                    scalars[origin, prop] = value

    entry_valid = None
    entry_groups: set[str] = set()
    if CANONICAL and isinstance(action, ac.TriggeredAbility):
        from pipeline.transforms.strategy.ability_selection import target_needs_resolved_x
        from pipeline.transforms.strategy.action_values import entry_values

        entry_groups = {slot.id for slot in slots.values() if target_needs_resolved_x(slot, triggered=True)}
        # A fixed target needs no X to be legal. Retain the cast for the damage it receives.
        result = edge.printed_result
        if entry_groups or (isinstance(result, ev.DamageResult) and result.x_factor is not None):
            entry_valid, use = entry_values(graph, edge, context, actor)

    rules = AttachmentRules(
        graph.abilities,
        missing_enchant=graph._missing_enchant,
        shrouded_tokens=(t.maker for t in graph.tokens if not t.unresolved_rule and 'shroud' in t.keywords),
    )

    def eligible(member: Member, slot: p.NamedSlot, player: str | None) -> bool | None:
        """Use the same trigger binding for proposals and for the pool counted by each."""
        allowed = _any(
            _eligible(
                graph,
                edge,
                o,
                member,
                assignments,
                actor,
                context,
                affiliations=affiliations,
                target_rules=rules if slot.targeting else None,
                retargeting=prior is not None,
                stack_identity=stack_identity,
            )
            for o in slot.options
        )
        if (
            affiliations is None
            and isinstance(slot.eligible, p.Object)
            and slot.eligible.controller == 'opponent'
            and printed
            and allowed is True
        ):
            from pipeline.transforms.strategy.ability_selection import collection

            # A different controller may be a teammate. Do not require this member without a roster.
            if collection(printed) == slot.id:
                return None
        if edge.response and context and slot.targeting:
            from pipeline.transforms.strategy.target_responses import protected_target

            allowed = _all((allowed, protected_target(edge, member, actor, context)))
        # CR 601.2a precedes target choice. Another copy at the same deck position is legal.
        if (
            slot.targeting
            and member.zone == 'graveyard'
            and isinstance(edge.declaration, ac.SpellAbility)
            and member.identity is not None
            and member.identity in (edge.object_id, stack_identity)
        ):
            return False
        if slot.targeting and (distinct := stack_target(stack_identity, member)) is not True:
            return _all((allowed, distinct))
        if isinstance(slot.eligible, p.Player):
            if 'trigger' in slot.distinct_from:
                return _all((allowed, compare_values('ne', member.identity, player)))
            if _uses_attack(slot.eligible):
                return _all((allowed, attacking(member.identity, player, attackers)))
        return allowed

    def effective(member: Member, snapshot: str) -> dict:
        """Match eligibility precedence. A resolution read cannot borrow the printed face."""
        if not member.identity:
            return {}
        if snapshot == 'resolution' or (prior is not None and member.resolution is not None):
            if member.resolution is not None:
                return member.resolution
            return (context.resolution or {}).get(member.identity, {}) if context else {}
        return _member_card(graph, member) or (context.objects.get(member.identity, {}) if context else {})

    def library_card(member: Member) -> dict:
        """Use supplied occurrence characteristics without borrowing the source card."""
        return (
            _member_card(graph, member)
            or (context.objects.get(member.identity or '', {}) if context else {})
            or member.resolution
            or {}
        )

    printed = edge.printed_result
    group = None
    if prior is None and all(index == edge.result_index for index, _ in uses or {}):
        group = _independent_stack_group(edge, slots)
    role_tests: list[bool | None] = [
        cast_valid,
        _compatible_sides(context, actor),
        _chapter_actor(edge, context, actor),
    ]
    if affiliations is not None:
        role_tests.extend(
            (
                compare_values('eq', affiliations.holder, edge.object_id),
                compare_values('eq', affiliations.controller, actor),
            )
        )
    role_tests.append(_reflexive_actor(graph, edge, context, actor))
    retained_slots: set[str] = set()
    for name, decl in slots.items():
        if group is not None and name != group:
            continue
        selected = assignments.get(name)
        if isinstance(decl, p.LibraryParticipant) and isinstance(owner := decl.count.owner, p.LibraryOwner):
            # The target supplies both operations. Its own move does not consume the prefix.
            if edge.selection_id == name and edge.player_link:
                role_tests.append(_library_supplier(graph, edge, owner.via, owner.origin))
            elif (
                isinstance(printed, ev.ObjectResult)
                and isinstance(printed.subject, p.Ref)
                and not printed.subject.via
                and printed.subject.origin == owner.origin
                and owner.origin in slots
                and slots[owner.origin].targeting
            ):
                role_tests.append(_library_supplier(graph, edge, 'subject', owner.origin))
                if (
                    name not in assignments
                    and name not in pools
                    and prior is None
                    and edge.result_index is not None
                    and uses
                    and len(uses) == 1
                    and len(subjects := uses.get((edge.result_index, 'subject'), ())) == 1
                    and _identity(subjects[0])
                ):
                    continue
        if selected is None:
            results[name] = None
            reasons.append(f'Missing participant assignment {name}')
            continue
        ids = [m.identity for m in selected]
        tests: list[bool | None] = [None if None in ids else len(set(ids)) == len(ids)]
        player = None
        if isinstance(decl.eligible, p.Player) and ('trigger' in decl.distinct_from or _uses_attack(decl.eligible)):
            exclude_victim = 'trigger' in decl.distinct_from
            valid, player = trigger_player(edge, context, damage=exclude_victim)
            tests.append(valid)
            if exclude_victim and edge.trigger:
                tests.append(_side(edge.trigger.actor, player, actor, affiliations))
        retained = set()
        if prior is not None and approved is not None:
            # CR 115.7d-f. Only replacements are selected again. Keep the
            # original count and enforce cross-slot exclusions on the final set.
            previous = prior.assignments.get(name)
            tests.append(approved.participants.get(name))
            if previous is not None:
                tests.append(len(previous) == len(selected))
                if not decl.targeting:
                    tests.append(previous == selected)
                else:
                    for before, after in zip(previous, selected, strict=False):
                        if _identity(before.identity) is None or _identity(after.identity) is None:
                            tests.append(None)
                        elif before.identity == after.identity:
                            retained.add(after.identity)
                            tests.extend((before.kind == after.kind, stack_target(stack_identity, after)))
                            if before.position is not None and after.position is not None:
                                tests.append(before.position == after.position)
                        else:
                            tests.append(eligible(after, decl, player))
        elif not isinstance(decl, p.LibraryParticipant):
            tests.extend(eligible(m, decl, player) for m in selected)
        pool = pools.get(name)
        # An exhaustive candidate pool must itself have established eligibility.
        # Ineligible or unknown members cannot prove absence or a known zero.
        if pool and not isinstance(decl, p.LibraryParticipant):
            statuses = [(m, eligible(m, decl, player)) for m in pool.members]
            pool = replace(
                pool,
                members=tuple(m for m, ok in statuses if ok is True),
                complete=pool.complete is True and all(ok is not None for _, ok in statuses),
            )
            known_ids = {m.identity for m in pool.members}
            if len(known_ids) != len(pool.members):
                raise ValueError('Candidate pool repeats an occurrence identity')
            # A proposal cannot change the known controller of the same object
            # in this selection. Other copies may share its deck position.
            controllers = {
                m.identity: _identity(m.controller) for m in pool.members if m.kind == 'object' and m.identity
            }
            for m in selected:
                if (
                    m.kind == 'object'
                    and m.identity
                    and m.identity not in retained
                    and compare_values('ne', controllers.get(m.identity), _identity(m.controller)) is True
                ):
                    tests.append(False)
            if pool.complete:
                tests.append(compare_values('lte', len(selected), len(pool.members)))
                tests.append(covers((c.identity for c in pool.members), ids))
            elif isinstance(decl.count, p.PossibleCount) and _all(tests) is True:
                # A proven choice also witnesses availability in its own partition.
                extra = tuple(m for m in selected if m.identity not in known_ids)
                pool = replace(pool, members=pool.members + extra)
        if isinstance(decl, p.LibraryParticipant):
            status, groups = evaluate_library(
                decl.count,
                selected,
                pool,
                actor=actor,
                assignments=assignments,
                slots=slots,
                results=results,
                eligible=lambda m, decl=decl, player=player: eligible(m, decl, player),
                card=library_card,
            )
            library_groups[name] = groups
            tests.append(status)
        elif prior is None:
            bounds = scalars
            if name in entry_groups and use and use.effective_x is not None:
                # Targets lock when the trigger goes on the stack, after the cast's X modifiers.
                bounds = {('action', key): use.effective_x for key in ('chosen_x', 'effective_x')}
            valid_count = _group_count(decl, selected, pool, bounds, graph, context, assignments)
            if isinstance(decl, p.ConditionalTarget):
                changed = decl.model_copy(update={'count': decl.change.count})
                alternative = _group_count(changed, selected, pool, bounds, graph, context, assignments)
                # An election matters only when the two bounds give different answers.
                if alternative is not valid_count:
                    applies = decl.change.applies(
                        proposal.kicker_count if proposal and cast_valid is True else None,
                        proposal.controls_commander if proposal and cast_valid is True else None,
                    )
                    valid_count = None if applies is None else alternative if applies else valid_count
            tests.append(valid_count)
        role = 'recipient' if isinstance(printed, (ev.DamageResult, ev.AttachmentResult)) else 'subject'
        reference = getattr(printed, role, None)
        if edge.template and isinstance(reference, p.Ref) and reference.origin == name:
            # An empty choice can resolve the instruction, but cannot produce a copy.
            # Identical copiable values from another maker do not identify this template.
            tests.append(len(selected) == 1)
            tests.extend(compare_values('eq', m.identity, f'token:{edge.template}') for m in selected)
        if edge.output and (
            (isinstance(reference, p.Ref) and reference.origin == name and not reference.via)
            or edge.selection_id == name
        ):
            expected = (
                'player'
                if edge.output.subject == 'player'
                else 'spell'
                if isinstance(printed, (ev.SpellResult, ev.CounterSpell, ev.CounterUnlessPaid))
                or (isinstance(printed, ev.ObjectResult) and all(o.kind == 'spell' for o in decl.options))
                else 'ability'
                if isinstance(printed, ev.CounterAbility)
                else 'object'
            )
            proposed = (uses or {}).get((edge.result_index, role)) if edge.result_index is not None else None
            # An empty use cannot make a player-only group supply an object edge.
            if isinstance(printed, ev.CounterEither):
                members = [m.identity for m in selected if m.kind in ('ability', 'spell')]
                # The original assignment proves the stack zone for retained targets.
                tests.extend(compare_values('eq', m.zone, 'stack') for m in selected if m.identity not in retained)
            else:
                members = [m.identity for m in selected if m.kind == expected]
            if selected:
                tests.append(bool(members))
            if proposed is not None:
                tests.append(covers(members, proposed))
        for other in decl.distinct_from:
            if other == 'self':
                tests.extend(compare_values('ne', m.identity, edge.object_id) for m in selected)
            elif other == 'trigger' and isinstance(decl.eligible, p.Player):
                continue
            elif other == 'trigger' and edge.trigger:
                observed = context.trigger.facts.get('object') if context and context.trigger else None
                tests.extend(compare_values('ne', m.identity, observed) for m in selected)
            elif other not in slots:
                raise ValueError('Unavailable earlier participant declaration')
            elif other not in assignments:
                tests.append(None)
            else:
                excluded = [m.identity for m in assignments[other]]
                tests.append(disjoint(ids, excluded))
        # A joint restriction applies to a new selection on either side.
        # The approved assignment already checked a pair kept in its original slots.
        if len(selected) == 1 and retained:
            retained_slots.add(name)
        if isinstance(decl, JointParticipant) and not (name in retained_slots and decl.joint_with in retained_slots):
            left = assignments.get(decl.joint_with, ())
            if len(left) == len(selected) == 1:
                snapshot, _ = operands(decl.joint_condition)

                tests.append(
                    evaluate_joint(decl.joint_condition, effective(left[0], snapshot), effective(selected[0], snapshot))
                )
        if name in entry_groups:
            # Even an empty set of partitions needs the cast that supplied its bound.
            tests.append(entry_valid)
        results[name] = _all(tests)
        if results[name] is not True:
            reasons.append(f'Participant {name} is {"incompatible" if results[name] is False else "unresolved"}')
    if approved is not None:
        role_tests.append(approved.possible)
    if edge.output and edge.output.origin == 'stack':
        role_tests.append(_consistent_stack(edge, stack_identity, assignments, pools))
    pair_uses = dict(uses or {})
    for (ordinal, role), proposed in (uses or {}).items():
        if not 0 <= ordinal < len(action.effects):
            raise ValueError('Unknown result for participant use')
        result = action.effects[ordinal]
        if result.mode not in (None, edge.mode):
            raise ValueError('Participant use crosses modes')
        if CANONICAL and role == 'found' and isinstance(result, ev.SearchResult) and result.found:
            # The supplier has no Ref. Check it together with the consuming subject.
            if not (
                edge.result_index is not None
                and (edge.result_index, 'subject') in pair_uses
                and (direct := found_reference(printed)) is not None
                and direct.origin == result.result_id
            ):
                role_tests.append(None)
            continue
        ref = _participant_ref(result, role)
        if not isinstance(ref, p.Ref):
            raise ValueError('The result role has no participant reference')
        if ref.via or not isinstance(ref.origin, str):
            role_tests.append(None)
            continue
        name = ref.origin
        if CANONICAL and ordinal == edge.result_index and role == 'subject' and ref.role == 'found':
            role_tests.append(_found_subject(graph, edge, pair_uses, context))
            continue
        if (
            name == 'trigger'
            and ref.role == 'destination'
            and isinstance(result, (ev.AttackingEntryResult, ev.LifeTotalResult))
        ):
            if ordinal != edge.result_index or len(proposed) != 1:
                return AssignmentResult(False, results, ('Expected one destination on the admitted result',))
            valid, defender = trigger_player(edge, context, damage=False)
            role_tests.extend((valid, compare_values('eq', _identity(proposed[0]), defender)))
            continue
        if name not in slots and ordinal == edge.result_index and ref.role in (None, 'subject'):
            from pipeline.transforms.strategy.provision_auras import linked_return, returned_subject

            move = linked_return(graph, edge)
            if move and move.printed_result and name == move.printed_result.result_id:
                # A named return is outside the local slots. Check only its requested
                # identity here, leaving any independent pair proposal intact.
                if role == 'recipient' and (ordinal, 'source') not in pair_uses:
                    pair_uses.pop((ordinal, role))
                role_tests.append(len(proposed) == 1 and returned_subject(move, context, proposed[0]))
                continue
        if name not in slots and role == 'subject' and ref.role in (None, 'subject'):
            alias = _library_alias(graph, edge, ordinal, name, slots)
            if alias:
                name = alias
        if name not in slots:
            role_tests.append(None)
            continue
        # One role can use a subset of the selection, once per occurrence.
        # A different role or result may use the same participants again.
        role_tests.append(len(set(proposed)) == len(proposed))
        selected = assignments.get(name)
        if selected is None:
            role_tests.append(None)
        else:
            role_tests.append(covers((m.identity for m in selected), proposed))
            if CANONICAL and role == 'subject':
                origin = 'graveyard' if isinstance(result, ev.ReturnToZone) else None
                if isinstance(result, (ev.EntryResult, ev.ReturnToPlay)):
                    origin = ev.entry_origin(result)
                    if not origin and ordinal == edge.result_index and edge.output:
                        # The same printed result can supply distinct routes from a shared selection.
                        origin = edge.output.origin
                if origin:
                    role_tests.extend(
                        compare_values('eq', member.zone, origin) for member in selected if member.identity in proposed
                    )
            if isinstance(result, ev.CounterResult):
                # Protection does not remove a member from an exhaustive selection.
                pool = pools.get(name)
                members = (*selected, *pool.members) if pool else selected
                blocked = (m.identity for m in members if m.facts.get('counterable') is False)
                role_tests.append(disjoint(blocked, proposed))
    shuffled: dict[str, tuple[str, ...]] = {}
    draw_order = None
    if isinstance(printed, ev.ShuffleInto):
        # The subject, not the nonempty object partitions, supplies all libraries (CR 701.24d).
        assert isinstance(printed.subject, p.Ref) and isinstance(printed.subject.origin, str)
        players = assignments.get(printed.subject.origin)
        if players is not None:
            owners = {_identity(m.identity) for m in players}
            cards = [m for name in printed.groups for m in assignments.get(name, ())]
            ids = [_identity(m.identity) for m in cards]
            role_tests.append(None if None in ids or None in owners else len(set(ids)) == len(ids))
            role_tests.extend(None if _identity(m.owner) is None else m.owner in owners for m in cards)
            shuffled = {
                owner: tuple(m.identity for m in cards if m.owner == owner and m.identity is not None)
                for owner in owners
                if owner is not None
            }
    if (
        isinstance(printed, ev.CountedResult)
        and printed.event == 'draw-a-card'
        and isinstance(printed.subject, p.Ref)
        and isinstance(name := printed.subject.origin, str)
        and not printed.subject.via
        and name in assignments
        and (pool := pools.get(name)) is not None
        and pool.turn_order is not None
    ):
        draw_order = pool.turn_order
        role_tests.append(
            len(set(draw_order)) == len(draw_order) and set(draw_order) == {m.identity for m in assignments[name]}
        )
    role_tests.extend(_attachment_uses(graph, rules, action, slots, assignments, pair_uses, context))
    if _all(role_tests) is not True:
        reasons.append(
            'Result role assignment is incompatible' if False in role_tests else 'Result role assignment is unresolved'
        )
    possible = _all([*results.values(), *role_tests])
    quantity = None
    if possible is True and isinstance(printed, ev.CountedResult) and ev.is_selected_value(printed.quantity):
        # The card's characteristics belong to the selected occurrence, not
        # to the player receiving this result or a later zone-change alias.
        chosen = assignments.get(printed.quantity.origin, ())
        if len(chosen) == 1 and (key := _identity(chosen[0].identity)):
            member = chosen[0]
            pool = pools.get(printed.quantity.origin)
            if member.position is None and pool:
                # The library prefix check has verified matching identity and rank.
                member = next((m for m in pool.members if m.identity == key and m.position is not None), member)
            facts = PredicateContext({'object': key}, {key: library_card(member)})
            name = 'candidate.objects.mana_value'
            value = supply(frozenset({name}), facts).get(name)
            if type(value) is int:
                quantity = value
    if possible is not True:
        return AssignmentResult(possible, results, tuple(reasons), library_groups)
    if draw_order is not None and isinstance(printed, ev.CountedResult) and isinstance(printed.quantity, int):
        quantity = printed.quantity
    receipt = None
    if CANONICAL and edge.unresolved_actor and attackers and actor and context and context.trigger and prior is None:
        from pipeline.transforms.strategy.ability_resolution import player_group

        players = player_group(action, printed) if printed else None
        if players and _uses_attack(players) and context.trigger.event and (witness := trigger_witness(edge, context)):
            matches = graph.combat_triggers(edge, [witness])
            if matches.triggers:
                selected_groups = MappingProxyType({name: tuple(group) for name, group in assignments.items()})
                receipt = ParticipantEvidence(edge, selected_groups, MappingProxyType(dict(pools)), actor, affiliations)
                object.__setattr__(receipt, '_attack', (matches.triggers[0].key, deepcopy(attackers)))
    elif use is not None and not uses and prior is None:
        # Keep the original group when the caller reuses its assignment mapping.
        selected_groups = MappingProxyType({name: tuple(group) for name, group in assignments.items()})
        receipt = ParticipantEvidence(edge, selected_groups, MappingProxyType(dict(pools)), use.actor, affiliations)
        object.__setattr__(receipt, '_action', use)
    return AssignmentResult(
        possible, results, tuple(reasons), library_groups, quantity, shuffled, draw_order, evidence=receipt
    )


@dataclass(frozen=True)
class Population:
    """Candidate occurrences at the operation, before it creates any new objects."""

    edge: Ability
    name: str
    actor: str
    snapshot: p.Snapshot
    pool: CandidatePool
    trigger: Observation | None = None
    affiliations: Source | None = None


@dataclass(frozen=True)
class PopulationValue:
    """Keep the qualified source and known witnesses even when the total is unknown."""

    edge: Ability
    population: Population | None
    members: tuple[str, ...]
    amount: int | None
    power: int | None = None
    toughness: int | None = None
    applies: bool | None = None


def population_value(
    graph: CompiledGraph,
    edge: Ability,
    population: Population | None,
    actor: str | None,
    trigger: Observation | None,
) -> PopulationValue:
    """Count only an exhaustive assignment on the cited action, never a deck or token definition."""
    from pipeline.transforms.strategy.ability_selection import collection, population_slot, population_test

    if not any(edge is owned for owned in graph.abilities) or not edge.output:
        raise ValueError('The result must belong to this graph')
    result = edge.printed_result
    if (
        not isinstance(result, (ev.StatChangeResult, ev.TokenResult, ev.CountedResult, ev.ManaResult, ev.EntryResult))
        or edge.output.event != result.event
    ):
        raise ValueError('Expected a population result')
    size = collection(result)
    if not size:
        if population is not None or isinstance(result, (ev.CountedResult, ev.ManaResult, ev.EntryResult)):
            raise ValueError('This result does not read a collection')
        if isinstance(result, ev.StatChangeResult):
            return PopulationValue(edge, None, (), None, result.delta.power, result.delta.toughness)
        return PopulationValue(edge, None, (), edge.quantity)
    # Fixed quantities can come from verified shared rules. Only a
    # collection needs the declared slot that supplies its members.
    if not edge.declaration:
        raise ValueError('A population requires a declared selection')
    slot = population_slot(edge.declaration, size)
    entry = isinstance(result, ev.EntryResult)
    if population is None:
        return PopulationValue(edge, None, (), None)
    same_actor = compare_values('eq', population.actor, actor)
    if (
        population.edge is not edge
        or population.name != slot.id
        or same_actor is False
        or population.snapshot != 'resolution'
        or population.trigger is not trigger
    ):
        raise ValueError('Population belongs to another result, controller or snapshot')
    if same_actor is None or actor == 'either':
        return PopulationValue(edge, population, (), None)
    if entry:
        # The static selector describes this pending entry, not a completed triggering event.
        if trigger is not None:
            raise ValueError('A static entry has no prior trigger')
        if not _identity(actor) or population.pool.complete is not True:
            return PopulationValue(edge, population, (), None)
    elif edge.trigger:
        if trigger is None:
            return PopulationValue(edge, population, (), None)
        from pipeline.transforms.strategy.ability_resolution import _DAMAGE

        matches = (
            graph.damage_listener(edge, trigger)
            if edge.trigger.event in _DAMAGE
            else trigger.check(edge.trigger, holder=edge.object_id)
        )
        if edge.trigger.subject == 'self' and edge.trigger.event == 'became-tapped':
            # The tapped holder's controller supplies the graveyard, even when the result targets another player.
            controller = trigger.facts.get('object_controller')
            if controller in ('you', 'opponent'):
                matches = _all((matches, compare_values('eq', controller, trigger.facts.get('actor'))))
            else:
                matches = _all((matches, _side(trigger.facts.get('actor'), controller, actor)))
        if not _compatible_sides(trigger.context(), actor):
            raise ValueError('Trigger contradicts the participant actor')
        if matches is False or (trigger.action is not None and trigger.action != edge.source_id):
            raise ValueError('Wrong triggering occurrence')
        if trigger.action is None or matches is None:
            return PopulationValue(edge, population, (), None)
    elif trigger is not None:
        raise ValueError('No trigger on this result')
    pool = population.pool
    ids = [m.identity for m in pool.members if m.identity]
    if len(ids) != len(set(ids)):
        raise ValueError('Candidate pool repeats an occurrence identity')
    affiliations = population.affiliations
    if entry and any(m.kind != slot.options[0].kind for m in pool.members):
        raise ValueError('The population must match the entry selection')
    if entry and isinstance(slot.eligible, p.Object) and edge.object_id in ids:
        raise ValueError('The entrant is not on the battlefield yet')
    players = isinstance(slot.eligible, p.Player)
    if players or (isinstance(slot.eligible, p.Object) and slot.eligible.controller == 'opponent'):
        # A roster identifies opponents even when some control no qualifying objects.
        opponents = affiliations.opponents if affiliations else None
        if (
            not affiliations
            or affiliations.holder != edge.object_id
            or not _identity(actor)
            or affiliations.controller != actor
            or opponents is None
            or actor in opponents
            or any(not _identity(player) for player in opponents)
            or len(set(opponents)) != len(opponents)
            or (players and covers(ids, opponents) is not True)
        ):
            return PopulationValue(edge, population, (), None)
    elif affiliations is not None:
        raise ValueError('Only opposing populations use opponent affiliations')
    if isinstance(result, ev.StatChangeResult) and (
        edge.output.subject == 'self' or (isinstance(result.subject, p.Ref) and result.subject.via)
    ):
        # A continuous effect requires its own holder on this battlefield.
        # A triggered effect can outlive its source, so it has no such premise.
        holder = next((m for m in pool.members if m.identity == edge.object_id), None)
        if holder is None:
            pool = replace(pool, complete=False)
        elif (
            holder.kind != 'object'
            or (holder.token is False and any(token.maker == edge.holder for token in graph.tokens))
            or holder.zone not in (None, 'battlefield')
            or _side('you', holder.controller, actor) is False
        ):
            raise ValueError('The modifier must use the current holder and its controller')
        elif holder.zone is None or _side('you', holder.controller, actor) is None:
            pool = replace(pool, complete=False)
        elif isinstance(result.subject, p.Ref) and result.subject.via:
            kind = 't:equipment' if result.subject.via == 'equipped' else 't:aura'
            if compile_fragment(kind)(holder.resolution or {}) is not True:
                return PopulationValue(edge, population, (), None)
    if isinstance(slot.eligible, p.Object) and slot.eligible.snapshot == 'objects':
        # Printed evidence alone cannot certify a current population. Require identical
        # membership per occurrence, even when two changes would cancel in the total.
        current = slot.eligible.model_copy(update={'snapshot': 'resolution'})
        for member in pool.members:
            printed = _eligible(graph, edge, slot.eligible, member, {}, actor, None)
            if printed is None or printed is not _eligible(graph, edge, current, member, {}, actor, None):
                return PopulationValue(edge, population, (), None)
    selected = tuple(
        m
        for m in pool.members
        if _eligible(graph, edge, slot.eligible, m, {}, actor, None, affiliations=affiliations) is True
    )
    checked = graph.participants(
        edge, {slot.id: selected}, pools={slot.id: pool}, actor=actor, affiliations=affiliations
    )
    members = tuple(m.identity for m in selected if m.identity)
    valid = checked.possible if entry else checked.participants[slot.id]
    amount = cel.population_size(members) if valid is True else None
    if amount is not None and (test := population_test(result)):
        # Only the validated pool supplies count. Never borrow an offered event scalar.
        applies = test.guard.as_guard().check({'count': amount}, {})
        if isinstance(result, ev.StatChangeResult) and applies is not None:
            return PopulationValue(
                edge,
                population,
                members,
                amount,
                result.delta.power if applies else 0,
                result.delta.toughness if applies else 0,
                applies,
            )
        return PopulationValue(edge, population, members, amount, applies=applies)
    if isinstance(result, ev.StatChangeResult) and amount is not None:
        return PopulationValue(
            edge,
            population,
            members,
            amount,
            cel.scale(amount, result.delta.power),
            cel.scale(amount, result.delta.toughness),
        )
    return PopulationValue(edge, population, members, amount)


def controller_declined(edge: Ability, pending: Observation) -> bool | None:
    """Check the controller's answer on the exact subject, including completed receipts."""
    from pipeline.transforms.strategy.replacement_rules import _same_seat

    result, evidence, facts = edge.printed_result, pending.participants, pending.facts
    if not isinstance(result, ev.CounterUnlessPaid):
        return True
    if not evidence or not (decision := evidence.stack_payment):
        return None
    if not isinstance(result.subject, p.Ref) or not isinstance(result.subject.origin, str):
        return False
    slot = result.subject.origin
    selected = evidence.assignments.get(slot, ())
    if evidence.edge is not edge or len(selected) != 1:
        return False
    member = selected[0]
    identity = _identity(facts.get('object'))
    if not identity:
        return None
    payer = _identity(decision.payer)
    checks = [
        member.kind == 'spell',
        compare_values('eq', _identity(decision.action), _identity(facts.get('stack_identity'))),
        compare_values('eq', _identity(decision.target), identity),
        compare_values('eq', _identity(member.identity), identity),
        compare_values('eq', _identity(decision.payment), result.unless_controller_pays),
        compare_values('eq', decision.paid, False, strict=True),
    ]
    if 'paid' in facts:
        checks.append(compare_values('eq', facts['paid'], False, strict=True))
    if 'payer' in facts:
        checks.append(_same_seat(payer, facts['payer']))
    # Owner and controller need not agree. Check only evidence about this
    # spell's controller, never the owner of the destination graveyard.
    snapshots: list[Mapping] = [facts, pending.objects.get(identity, {}), (pending.resolution or {}).get(identity, {})]
    pool = evidence.pools.get(slot)
    same = tuple(m for m in pool.members if m.identity == identity) if pool else ()
    for m in (member, *same):
        checks.append(_same_seat(payer, _identity(m.controller)))
        snapshots.extend((m.facts, m.resolution or {}))
    for snapshot in snapshots:
        for key in ('object_controller', 'controller'):
            if key in snapshot:
                checks.append(_same_seat(payer, _identity(snapshot[key])))
        if 'counterable' in snapshot:
            checks.append(compare_values('eq', snapshot['counterable'], True, strict=True))
    return _all(checks)


def bind_stack_subject(graph: CompiledGraph, edge: Ability, pending: Observation, facts: dict) -> bool | None:
    """Preserve the selected stack occurrence, including whether it is a physical card."""
    evidence, result = pending.participants, edge.printed_result
    if not evidence and isinstance(result, ev.CounterUnlessPaid):
        return None
    if not evidence or not isinstance(result, (ev.CounterResult, ev.ObjectResult)):
        return True
    ref = result.subject
    if not isinstance(ref, p.Ref) or ref.via or not isinstance(ref.origin, str):
        return True
    # An earlier result can supply the same spell to a local replacement.
    # Its payment and selection belong to that earlier result, not this edge.
    if not isinstance(edge.declaration, ac.Selecting) or not any(
        slot.id == ref.origin for slot in edge.declaration.targets
    ):
        return True
    if evidence.edge is not edge:
        return False
    identity = _identity(facts.get('object'))
    if not identity or edge.result_index is None:
        return None
    allowed = graph.participants(
        edge,
        evidence.assignments,
        pools=evidence.pools,
        actor=evidence.actor,
        context=pending.context(),
        stack_identity=_identity(facts.get('stack_identity')),
        uses={(edge.result_index, 'subject'): (identity,)},
    ).possible
    if allowed is not True:
        return allowed
    # A selected copy can move zones. A claim that its printing moved with it
    # must fail even if another cast of that same printing is in the pool.
    for member in evidence.assignments.get(ref.origin, ()):
        if member.identity == identity:
            for name, value in (
                ('kind', member.kind),
                ('copy', member.facts.get('copy')),
                ('is_card', member.facts.get('is_card')),
            ):
                if value is None:
                    continue
                if facts.get(name) is not None and (type(facts[name]) is not type(value) or facts[name] != value):
                    return False
                facts[name] = value
            if isinstance(result, ev.CounterUnlessPaid):
                return controller_declined(edge, pending)
            return True
    return False
