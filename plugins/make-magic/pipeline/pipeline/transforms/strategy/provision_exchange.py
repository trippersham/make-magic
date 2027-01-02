"""Bind a control exchange and its independent target choice to one admitted route."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from pydantic import ConfigDict, Field

from pipeline.transforms.strategy import ability_participants as p
from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction, disjunction
from pipeline.transforms.strategy.combat_events import _identity

if TYPE_CHECKING:
    from pipeline.transforms.strategy.ability_contract import Ability
    from pipeline.transforms.strategy.ability_provisions import BoundProvision
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.event_evidence import Ability as Edge
    from pipeline.transforms.strategy.event_evidence import Observation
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


def validate(rule: ExchangeControl, ability: Ability, index: int) -> None:
    """Both operands must resolve to unique, simultaneous targets on this action."""
    from pipeline.transforms.strategy import ability_contract as ac
    from pipeline.transforms.strategy.ability_selection import slot_bounds

    if not isinstance(ability, ac.Selecting) or rule.left == rule.right:
        raise ValueError('An exchange needs two distinct selections')
    mode = ability.effects[index].mode
    slots = [s for s in ability.targets if s.mode in (None, mode)]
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
            a.position == b.position,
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

                peer = current[rule.right if name == rule.left else rule.left][0]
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
    return conjunction(
        (
            compare_values('eq', _identity(choice.identity), spell.identity),
            compare_values('eq', _identity(choice.actor), chooser),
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
