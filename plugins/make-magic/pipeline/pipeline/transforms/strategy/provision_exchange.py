"""Bind both sides of an exchange to one admitted route."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, ClassVar, Literal, Self

from pydantic import ConfigDict, Field

from pipeline.transforms.strategy import ability_participants as p
from pipeline.transforms.strategy.cel_predicates import adjust, compare_values, conjunction, disjunction
from pipeline.transforms.strategy.combat_events import _identity

if TYPE_CHECKING:
    from pipeline.transforms.strategy.ability_contract import Ability
    from pipeline.transforms.strategy.ability_provisions import BoundProvision
    from pipeline.transforms.strategy.ability_restrictions import RestrictionFacts
    from pipeline.transforms.strategy.casting_payments import Unit
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.event_evidence import Ability as Edge
    from pipeline.transforms.strategy.event_evidence import AbilityKey, Observation
    from pipeline.transforms.strategy.participant_assignments import Member
    from pipeline.transforms.strategy.typed_guards import PredicateContext


class ExchangeControl(p.Closed):
    """Exchange both targets' controllers together. Never author two independent changes."""

    model_config = ConfigDict(
        json_schema_extra={
            'examples': [
                {
                    'kind': 'exchange-control',
                    'clause': 'Exchange control of two target artifacts.',
                    'left': 'first',
                    'right': 'second',
                    'retarget': None,
                }
            ]
        }
    )
    kind: Literal['exchange-control']
    clause: p.Text = Field(description='Cite the exchange and any following target choice.')
    left: p.ResultName = Field(description='First exact-one target of the exchange.')
    right: p.ResultName = Field(description='Other exact-one target, distinct from the first.')
    retarget: p.ResultName | None = Field(
        description='Spell whose controller may reselect targets even after a failed exchange. Otherwise null.'
    )


class ExchangeLife(p.Closed):
    """Exchange life totals in one operation. Name one selection of exactly two target players."""

    model_config = ConfigDict(
        json_schema_extra={
            'examples': [
                {'kind': 'exchange-life', 'clause': 'Two target players exchange life totals.', 'players': 'pair'}
            ]
        }
    )
    kind: Literal['exchange-life']
    clause: p.Text = Field(description='Cite the reciprocal exchange of life totals.')
    players: p.ResultName = Field(description='Name the selection of exactly two players on this mode.')


def validate_joint_result(ability: Ability, index: int, source: str) -> None:
    """One citation owns both changes. Check ordinary siblings in either declaration order."""
    from pipeline.transforms.strategy import ability_events as ev
    from pipeline.transforms.strategy.provision_move import CounterMove, CounterMoveOutcome
    from pipeline.transforms.strategy.source_citations import citation_body

    result = ability.effects[index]
    if not isinstance(result, (ev.OperationResult, ev.PlacementResult, ev.CountedResult, ev.LifeTotalResult)):
        return
    for other_index, other in enumerate(ability.effects):
        if not isinstance(other, ev.OperationResult) or other.mode != result.mode:
            continue
        if (other.line or ability.line) != (result.line or ability.line):
            continue
        rule = other.operation
        if not isinstance(rule, (CounterMove, ExchangeLife, ExchangeControl)) or rule.clause not in source:
            continue
        if isinstance(result, ev.OperationResult):
            if other_index < index and result.operation.kind == rule.kind:
                previous = citation_body(rule.clause, source)
                current = citation_body(result.operation.clause, source)
                if previous in current or current in previous:
                    raise ValueError('Declare a joint operation only once per printed instruction')
        elif isinstance(rule, CounterMove) and isinstance(result, ev.PlacementResult):
            if result.event not in CounterMoveOutcome.events or result.counter_kind not in (None, rule.counter_kind):
                continue
            endpoint = rule.donor if result.event == 'counter-removed' else rule.recipient
            subject = result.subject
            if isinstance(subject, p.Player):
                continue
            if isinstance(subject, p.Ref):
                refs = [subject.origin] if isinstance(subject.origin, str) else subject.origin
                if endpoint not in refs:
                    continue
            raise ValueError('A separate removal or placement needs evidence independent of the counter move')
        elif isinstance(rule, ExchangeLife) and (
            isinstance(result, ev.LifeTotalResult)
            or (isinstance(result, ev.CountedResult) and result.event in LifeExchangeOutcome.events)
        ):
            raise ValueError('A separate life change needs evidence independent of the exchange')


def validate(rule: ExchangeControl | ExchangeLife, ability: Ability, index: int) -> None:
    """Both operands must resolve to unique, simultaneous targets on this action."""
    from pipeline.transforms.strategy import ability_contract as ac
    from pipeline.transforms.strategy.ability_selection import slot_bounds

    if not isinstance(ability, ac.Selecting):
        raise ValueError('An exchange needs a selection')
    mode = ability.effects[index].mode
    slots = [s for s in ability.targets if s.mode in (None, mode)]
    if isinstance(rule, ExchangeLife):
        if 'two target players exchange life totals' not in rule.clause.casefold():
            raise ValueError('Cite one printed life exchange on this route')
        if (
            isinstance(ability, ac.StaticAbility)
            or len(slots) != 1
            or not isinstance(slot := slots[0], p.NamedParticipant)
            or slot.id != rule.players
            or not slot.targeting
            or slot.group_by
            or not isinstance(slot.eligible, p.Player)
            or slot.eligible.player != 'either'
            or slot_bounds(slot) != (2, 2)
        ):
            raise ValueError('Life exchange needs exactly two target players on this mode')
        return
    if rule.left == rule.right:
        raise ValueError('An exchange needs two distinct selections')
    if len(slots) != 2 or {s.id for s in slots} != {rule.left, rule.right}:
        raise ValueError('Exchange needs the two targets of this mode')
    spells = set()
    for slot in slots:
        if (
            not isinstance(slot, p.NamedParticipant)
            or not slot.targeting
            or slot.group_by
            or slot_bounds(slot) != (1, 1)
            or len(slot.options) != 1
        ):
            raise ValueError('Exchange needs two individual targets')
        option = slot.options[0]
        if isinstance(option, p.Spell) and option.zone == 'stack':
            spells.add(slot.id)
        elif not isinstance(option, p.Object) or option.zone != 'battlefield' or option.destination:
            raise ValueError('Exchange needs permanent or spell targets')
    if rule.retarget is not None and rule.retarget not in spells:
        raise ValueError('Only a participating spell can receive a target choice')


type Selections = dict[str, tuple[Member, ...]]


@dataclass(frozen=True, slots=True)
class JointOutcome(ABC):
    """One proposal owns both changes. Retain its inputs to recheck a listener on a partial graph."""

    bound: BoundProvision
    selected: Selections
    actor: str | None
    stack_identity: str | None
    modifiers: tuple[Edge, ...]
    payments: tuple[Observation, ...]
    units: tuple[Unit, ...] | None
    window: RestrictionFacts | None
    permitted: bool | None = None
    applied: tuple[AbilityKey, ...] = ()
    consequences: tuple[Observation, ...] = ()

    @property
    def producer(self) -> Edge:
        return self.bound.edge

    events: ClassVar[tuple[str, str]]
    player: ClassVar[bool]

    @abstractmethod
    def replay(self, graph: CompiledGraph) -> JointOutcome:
        """Reconstruct the operation from its premises alone."""

    def matches(self, graph: CompiledGraph, listener: Edge) -> bool | None:
        """Only a complete, reproducible outcome can supply either listener."""
        from pipeline.transforms.strategy.payment_receipts import same_evidence

        need = listener.trigger
        if (
            not need
            or need.event not in self.events
            or (need.subject == 'player') != self.player
            or listener.trigger_from
        ):
            return False
        proven = self.replay(graph)
        if proven.permitted is not True:
            return proven.permitted
        if (
            self.permitted is not True
            or self.actor != proven.actor
            or not same_evidence(self.applied, proven.applied)
            or not same_evidence(proven.consequences, self.consequences)
        ):
            return False
        return disjunction(
            replace(change, action=listener.source_id).check(need, holder=listener.object_id)
            for change in proven.consequences
        )

    @property
    def use(self) -> dict[str, str | None]:
        """Tags shared by the proposed operation and each of its consequences."""
        field = 'activation_id' if self.producer.kind == 'activated' else 'cast_id'
        return {field: self.stack_identity, 'stack_identity': self.stack_identity, 'source': self.producer.object_id}

    def matches_member(self, member: Member) -> bool | None:
        """Explicit selection and resolution tags must describe this member on the same use."""
        expected = {**self.use, 'object': member.identity}
        snapshots = (member.facts, member.resolution or {})
        foreign = 'cast_id' if 'activation_id' in expected else 'activation_id'
        if any(state.get(foreign) is not None for state in snapshots):
            return False
        return conjunction(
            compare_values('eq', state[key], value)
            for state in snapshots
            for key, value in expected.items()
            if key in state
        )

    def eligible(self, graph: CompiledGraph, *, timing: bool = False) -> bool | None:
        """Check the participant assignment and the single price shared by both changes."""
        from pipeline.transforms.strategy import replacement_rules as rules
        from pipeline.transforms.strategy.ability_contract import ActivatedAbility
        from pipeline.transforms.strategy.casting_payments import assess_activation
        from pipeline.transforms.strategy.event_evidence import Observation

        edge = self.producer
        if any(not any(m is candidate for candidate in graph.modifiers) for m in self.modifiers):
            raise ValueError('Each modifier must belong to this graph')
        if not graph._available(edge) or any(not graph._available(m) for m in self.modifiers):
            return None
        proposal = graph.participants(edge, self.selected, actor=self.actor, stack_identity=self.stack_identity)
        if proposal.possible is False or not rules.distinct_modifiers(self.modifiers):
            return False
        covered = {r.clause for r in edge.restrictions if timing and r.kind == 'sorcery-timing'}
        if edge.requires or edge.after or set(edge.conditions) - covered:
            return None
        if isinstance(self.bound.declaration, ActivatedAbility):
            if not self.window or not edge.payment_id or not edge.cost:
                return None
            if edge.cost != self.bound.declaration.cost.as_cost():
                return False
            activation = Observation(
                'ability-activated',
                {
                    'activation_id': self.stack_identity,
                    'source': edge.object_id,
                    'actor': 'you',
                    'object': edge.object_id,
                },
                {},
                action=edge.source_id,
            )
            allowed = assess_activation(
                graph,
                edge,
                activation,
                self.units,
                window=self.window,
                payments=self.payments,
                modifiers=self.modifiers,
            )
            if allowed is not True:
                return allowed
        elif edge.kind == 'spell' and not edge.payment_id and not edge.restrictions:
            if self.payments or self.units is not None or self.window:
                return False
        else:
            return None
        if not _identity(self.actor) or not _identity(self.stack_identity):
            return None
        return proposal.possible

    def project(self, pending: Sequence[Observation], *, possible: bool | None = True) -> Self:
        """Check both prohibitions before applying replacements to either change."""
        from pipeline.transforms.strategy import replacement_rules as rules

        checks = [rules._prohibition(self.modifiers, change, None) for change in pending]
        allowed = conjunction((possible, *(verdict for verdict, _ in checks)))
        if allowed is not True:
            return replace(self, permitted=allowed, applied=tuple(key for _, blocked in checks for key in blocked))
        changes = [rules.apply_pending(None, change, self.modifiers) for change in pending]
        seen = tuple(change.observed for change in changes if change.observed)
        if len(seen) != 2:
            return self
        applied = tuple(key for change in changes for key in change.applied)
        return replace(self, permitted=True, applied=applied, consequences=seen)


@dataclass(frozen=True, slots=True)
class LifeExchangeOutcome(JointOutcome):
    """The two totals supply a gain and loss before any replacements."""

    events = ('lifegain', 'life-loss-drain')
    player = True

    def replay(self, graph: CompiledGraph) -> LifeExchangeOutcome:
        return resolve_life(
            self.bound,
            graph,
            self.selected,
            actor=self.actor,
            stack_identity=self.stack_identity,
            modifiers=self.modifiers,
            payments=self.payments,
            units=self.units,
            window=self.window,
        )


def resolve_life(
    bound: BoundProvision,
    graph: CompiledGraph,
    selected: Selections,
    *,
    actor: str | None,
    stack_identity: str | None,
    modifiers: Sequence[Edge],
    payments: Sequence[Observation] = (),
    units: Sequence[Unit] | None = None,
    window: RestrictionFacts | None = None,
) -> LifeExchangeOutcome:
    """CR 701.12. Read both pre-exchange totals from the selected players at resolution.

    Actor identifies the controller among the seats. Activation prices and
    their window use the controller's "you" frame. A resolving spell is a
    supplied premise. Equal life totals require neither a gain nor a loss.
    """
    from pipeline.transforms.strategy.event_evidence import Observation

    rule, edge = bound.rule, bound.edge
    if not isinstance(rule, ExchangeLife) or not bound.belongs_to(graph):
        raise ValueError('Expected an admitted life exchange on this graph')
    outcome = LifeExchangeOutcome(
        bound,
        selected,
        actor,
        stack_identity,
        tuple(modifiers),
        tuple(payments),
        tuple(units) if units is not None else None,
        window,
    )
    allowed = outcome.eligible(graph)
    if allowed is not True:
        return replace(outcome, permitted=allowed)
    same_use = conjunction(outcome.matches_member(member) for member in selected[rule.players])
    if same_use is not True:
        return replace(outcome, permitted=same_use)
    totals = []
    for member in selected[rule.players]:
        player = _identity(member.identity)
        life = (member.resolution or {}).get('life')
        if not player or type(life) is not int:
            return outcome
        totals.append((life, player))
    (low, gainer), (high, loser) = sorted(totals)
    if low == high:
        return replace(outcome, permitted=True)
    amount = adjust(high, -low)
    pending = []
    for event, player in (('lifegain', gainer), ('life-loss-drain', loser)):
        facts = dict(outcome.use, object=player, actor='you' if player == actor else 'opponent', amount=amount)
        pending.append(
            Observation(event, facts, {}, cause=edge.source_id, action=edge.source_id, producer_key=edge.key)
        )

    return outcome.project(pending)


@dataclass(frozen=True, slots=True)
class TargetChoice:
    """Keep targets with new=None or propose replacements on the same spell occurrence."""

    spell: Edge
    identity: str | None
    actor: str | None
    old: Selections
    new: Selections | None
    division: dict[str, tuple[int, ...]] | None = None
    new_division: dict[str, tuple[int, ...]] | None = None


@dataclass(frozen=True, slots=True)
class Exchange:
    """Only a successful exchange carries the pair of (occurrence, new controller) bindings."""

    bound: BoundProvision
    eligible: bool | None
    exchanged: bool | None
    controllers: tuple[tuple[str, str], tuple[str, str]] | None
    chooser: str | None
    choice_allowed: bool | None
    surviving_target: bool | None = None
    _subjects: tuple[Member, Member] | None = None

    def matches_control(self, identity: str, *, controller: str | None, owner: str | None) -> bool | None:
        """Check a claimed result of this exchange, with ownership retained from selection."""
        if self.exchanged is not True:
            return self.exchanged
        if not self.controllers or not self._subjects or not _identity(identity):
            return None
        for (subject, recipient), original in zip(self.controllers, self._subjects, strict=True):
            if identity == subject:
                return conjunction(
                    (
                        compare_values('eq', recipient, _identity(controller)),
                        compare_values('eq', _identity(original.owner), _identity(owner)),
                    )
                )
        return False

    def matches_cast_entry(self, graph: CompiledGraph, entry: Observation) -> bool | None:
        """Check the proposed ordinary entry of an exchanged permanent spell (CR 608.3).

        The cast occurrence identifies the spell. The native entry identifies
        the resulting permanent. No resolution or entry is presumed.
        """
        if not self.bound.belongs_to(graph):
            return False
        if not self._subjects:
            return self.exchanged
        spells = [m for m in self._subjects if m.kind == 'spell']
        if len(spells) != 1:
            return False
        spell = spells[0]
        if spell.position is None or not spell.identity:
            return None
        port = next(
            (
                edge
                for edge, endpoint in graph.native
                if edge.position == spell.position and endpoint.event == entry.event and endpoint.is_battlefield_entry
            ),
            None,
        )
        if port is None:
            return False
        facts = entry.facts
        face = entry.objects.get(port.object_id, {})
        return conjunction(
            (
                compare_values('eq', facts.get('origin'), 'stack'),
                compare_values('eq', facts.get('cast'), True, strict=True),
                compare_values('eq', facts.get('cast_id'), spell.identity),
                compare_values('eq', facts.get('object'), port.object_id),
                compare_values('eq', face.get('oracle_id'), graph.cards[spell.position].get('oracle_id')),
                self.matches_control(
                    spell.identity, controller=facts.get('object_controller'), owner=facts.get('object_owner')
                ),
            )
        )


def _same(before: tuple[Member, ...], after: tuple[Member, ...]) -> bool | None:
    """Neither a replacement object nor another printing can supply the resolution check."""
    if not before or not after:
        return None
    if len(before) != 1 or len(after) != 1:
        return False
    a, b = before[0], after[0]
    return conjunction(
        (
            compare_values('eq', _identity(a.identity), _identity(b.identity)),
            a.kind == b.kind,
            a.position is None or b.position is None or a.position == b.position,
            compare_values('eq', a.owner, b.owner) if a.owner and b.owner else True,
        )
    )


def _recheck(graph: CompiledGraph, edge: Edge, current: Selections, actor: str | None, stack_identity: str | None):
    """Use supplied current characteristics for ordinary filters and joint CEL alike."""
    from pipeline.transforms.strategy.typed_guards import PredicateContext

    objects = {}
    assignments = {}
    for name, group in current.items():
        members = []
        for m in group:
            if m.identity and m.resolution is not None:
                objects[m.identity] = m.resolution
                m = replace(m, position=None)
            members.append(m)
        assignments[name] = tuple(members)
    return graph.participants(
        edge, assignments, actor=actor, stack_identity=stack_identity, context=PredicateContext({}, objects, objects)
    )


def resolve(
    bound: BoundProvision,
    graph: CompiledGraph,
    selected: Selections,
    *,
    current: Selections,
    can_change: Mapping[tuple[str, str], bool | None],
    stack_identity: str | None,
    actor: str | None,
    choice: TargetChoice | None = None,
    context: PredicateContext | None = None,
) -> Exchange:
    """Check a proposed resolution without mutating game state (CR 701.12).

    Supply the same occurrences at selection and resolution. A current Member
    reasserts its printed characteristics unless it supplies a resolution snapshot.
    Transfer evidence is keyed by exact occurrence and proposed new controller.
    """
    rule = bound.rule
    if not isinstance(rule, ExchangeControl) or not bound.belongs_to(graph):
        raise ValueError('Expected an admitted exchange on this graph')
    names = (rule.left, rule.right)
    initial = graph.participants(bound.edge, selected, actor=actor, stack_identity=stack_identity, context=context)
    now = _recheck(graph, bound.edge, current, actor, stack_identity)
    same = conjunction(_same(selected.get(n, ()), current.get(n, ())) for n in names)
    left, right = (current[n][0] if current.get(n) else None for n in names)
    left_id, right_id = (_identity(selected[n][0].identity) if selected.get(n) else None for n in names)
    eligible = conjunction((initial.possible, compare_values('ne', left_id, right_id)))
    left_player, right_player = (_identity(m.controller) if m else None for m in (left, right))

    def permitted(identity: str | None, recipient: str | None) -> bool | None:
        if identity is None or recipient is None:
            return None
        fact = can_change.get((identity, recipient))
        return fact if isinstance(fact, bool) else None

    exchanged = conjunction(
        (
            eligible,
            now.possible,
            same,
            compare_values('ne', left_player, right_player),
            permitted(left_id, right_player),
            permitted(right_id, left_player),
        )
    )
    controllers = None
    if exchanged is True and left_id and right_id and left_player and right_player:
        controllers = ((left_id, right_player), (right_id, left_player))

    # A failed exchange leaves the legal spell with its current controller.
    chooser = None
    allowed = None if choice is None else False
    if name := rule.retarget:
        # A different peer is not evidence that the chosen one became illegal.
        legal = conjunction((eligible, same, now.participants[name]))
        if legal is True and exchanged is not None:
            spell = current[name][0]
            recipients = dict(controllers or ())
            chooser = recipients[spell.identity] if recipients and spell.identity else _identity(spell.controller)
            if choice:
                from pipeline.transforms.strategy.provision_copies import stack_member

                other = rule.right if name == rule.left else rule.left
                peer = current[other][0]
                # A current snapshot can omit the printing, but a new target
                # must still agree with the original occurrence.
                if peer.position is None:
                    peer = replace(peer, position=selected[other][0].position)
                if recipients and peer.identity:
                    peer = replace(peer, controller=recipients[peer.identity])
                source = stack_member(bound.edge, stack_identity)
                allowed = _choice(graph, choice, selected[name][0], chooser, source, peer)
        elif choice and legal is not False:
            allowed = None
    # CR 608.2b checks for a surviving target. The exchange itself needs both.
    surviving = conjunction((eligible, same, disjunction(now.participants[name] for name in names)))
    subjects = (selected[rule.left][0], selected[rule.right][0]) if controllers else None
    return Exchange(bound, eligible, exchanged, controllers, chooser, allowed, surviving, subjects)


def _choice(
    graph: CompiledGraph, choice: TargetChoice, spell: Member, chooser: str | None, source: Member, peer: Member
) -> bool | None:
    """CR 115.5 compares targets with the selected spell, not the exchange source."""
    from pipeline.transforms.strategy.provision_copies import check_retarget

    if not any(e is choice.spell for e in graph.abilities):
        raise ValueError('The targeted spell must belong to this graph')
    if spell.position is None:
        return None
    if spell.position != choice.spell.position:
        return False
    # A proposed replacement cannot choose a different mode. The original
    # stack occurrence supplies the election, including any explicit cast ID.
    mode = True
    if choice.spell.mode:
        mode = conjunction(
            (
                compare_values('eq', spell.facts.get('choice'), choice.spell.mode),
                compare_values('eq', spell.facts.get('cast_id', spell.identity), spell.identity),
            )
        )
        if mode is False:
            return False
    return conjunction(
        (
            compare_values('eq', _identity(choice.identity), spell.identity),
            compare_values('eq', _identity(choice.actor), chooser),
            mode,
            check_retarget(
                graph,
                choice.spell,
                original_identity=spell.identity,
                stack_identity=spell.identity,
                old=choice.old,
                new=choice.new,
                actor=chooser,
                original_actor=spell.controller,
                known=(source,),
                current_peer=peer,
                division=choice.division,
                new_division=choice.new_division,
            ),
        )
    )
