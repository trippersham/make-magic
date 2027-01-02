"""CR 122.5. Bind a single counter to two permanent occurrences on one operation."""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from pydantic import ConfigDict, Field

from pipeline.transforms.strategy import ability_participants as p
from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction
from pipeline.transforms.strategy.combat_events import _identity
from pipeline.transforms.strategy.counter_evidence import CounterKind, balance
from pipeline.transforms.strategy.provision_exchange import JointOutcome, Selections

if TYPE_CHECKING:
    from pipeline.transforms.strategy.ability_contract import Ability
    from pipeline.transforms.strategy.ability_provisions import BoundProvision
    from pipeline.transforms.strategy.ability_restrictions import RestrictionFacts
    from pipeline.transforms.strategy.casting_payments import Unit
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.event_evidence import Ability as Edge
    from pipeline.transforms.strategy.event_evidence import Observation
    from pipeline.transforms.strategy.participant_assignments import Member


class CounterMove(p.Closed):
    """Move one printed counter as a unit. Keep separate instructions and removal prices independent."""

    model_config = ConfigDict(
        json_schema_extra={
            'examples': [
                {
                    'kind': 'move-counter',
                    'clause': 'Move a +1/+1 counter from this artifact onto target creature.',
                    'donor': 'self',
                    'recipient': 'recipient',
                    'counter_kind': '+1/+1',
                    'quantity': 1,
                }
            ]
        }
    )
    kind: Literal['move-counter']
    clause: p.Text = Field(description='Cite the printed move, including both permanents and the counter kind.')
    donor: p.ResultName = Field(description='Name one battlefield Participant or self for the activating permanent.')
    recipient: p.ResultName = Field(description='Name the other battlefield Participant or self for the activator.')
    counter_kind: CounterKind = Field(description='Printed kind shared by removal and placement, such as +1/+1.')
    quantity: p.Line = Field(le=1, description='Exactly one counter. Leave larger or variable moves unsupported.')


def validate(rule: CounterMove, ability: Ability, index: int) -> None:
    """Resolve each name in this mode. Never infer a move from two ordinary effects."""
    from pipeline.transforms.strategy import ability_contract as ac
    from pipeline.transforms.strategy.ability_selection import slot_bounds
    from pipeline.transforms.strategy.branch_coverage import counter_kind

    printed_kind = counter_kind(rule.clause)
    if printed_kind and printed_kind != rule.counter_kind:
        raise ValueError('The moved counter kind conflicts with the cited instruction')
    if not isinstance(ability, (ac.ActivatedAbility, ac.SpellAbility)):
        raise ValueError('A counter move needs an activation or spell')
    result = ability.effects[index]
    if rule.donor == rule.recipient:
        raise ValueError('A counter move needs distinct endpoints')
    slots = {slot.id: slot for slot in ability.targets if slot.mode in (None, result.mode)}
    for name in (rule.donor, rule.recipient):
        if name == 'self' and isinstance(ability, ac.ActivatedAbility):
            continue
        slot = slots.get(name)
        if (
            not isinstance(slot, p.NamedParticipant)
            or slot.group_by
            or slot_bounds(slot) != (1, 1)
            or not isinstance(slot.eligible, p.Object)
            or slot.eligible.zone != 'battlefield'
            or slot.eligible.destination
        ):
            raise ValueError('Name one battlefield permanent on this route for each counter move endpoint')


@dataclass(frozen=True, slots=True, kw_only=True)
class CounterMoveOutcome(JointOutcome):
    """The holder supplies self. Selected Participants supply all other endpoints."""

    holder: Member | None
    events = ('counter-removed', 'counter-placed')
    player = False

    def replay(self, graph: CompiledGraph) -> CounterMoveOutcome:
        return resolve(
            self.bound,
            graph,
            self.selected,
            holder=self.holder,
            stack_identity=self.stack_identity,
            modifiers=self.modifiers,
            payments=self.payments,
            units=self.units,
            window=self.window,
        )


def resolve(
    bound: BoundProvision,
    graph: CompiledGraph,
    selected: Selections,
    *,
    holder: Member | None = None,
    stack_identity: str | None,
    modifiers: Sequence[Edge],
    payments: Sequence[Observation] = (),
    units: Sequence[Unit] | None = None,
    window: RestrictionFacts | None = None,
) -> CounterMoveOutcome:
    """Check a proposed use in its controller's frame. Read stock only on the donor at resolution."""
    from pipeline.transforms.strategy import named_counters
    from pipeline.transforms.strategy.ability_contract import Selecting
    from pipeline.transforms.strategy.event_evidence import Observation
    from pipeline.transforms.strategy.participant_assignments import (
        ParticipantEvidence,
        current_target,
        named_participant,
    )
    from pipeline.transforms.strategy.typed_guards import PredicateContext

    rule, edge = bound.rule, bound.edge
    if not isinstance(rule, CounterMove) or not bound.belongs_to(graph) or not isinstance(bound.declaration, Selecting):
        raise ValueError('Expected an admitted counter move on this graph')
    outcome = CounterMoveOutcome(
        bound,
        selected,
        'you',
        stack_identity,
        tuple(modifiers),
        tuple(payments),
        tuple(units) if units is not None else None,
        window,
        holder=holder,
    )
    allowed = outcome.eligible(graph, timing=True)
    if allowed is not True:
        return replace(outcome, permitted=allowed)
    use = outcome.use
    slots = {s.id: named_participant(s) for s in bound.declaration.targets if s.mode in (None, edge.mode)}
    checks: list[bool | None] = []
    pending = []
    proof = ParticipantEvidence(edge, deepcopy(selected), {}, 'you')
    objects = {}
    for name, event in zip((rule.donor, rule.recipient), outcome.events, strict=True):
        member = holder if name == 'self' else selected[name][0]
        if not member or not (identity := _identity(member.identity)):
            return outcome
        image = member.resolution or {}
        checks.append(outcome.matches_member(member))
        if name == 'self':
            checks.extend(
                (
                    identity == edge.object_id,
                    compare_values('eq', member.position, edge.position, strict=True),
                    member.kind == 'object',
                    True if member.resolution is not None else None,
                )
            )
        else:
            checks.append(current_target(graph, edge, PredicateContext(use, {}), selected, 'you', slots[name], member))
        checks.extend(
            (
                compare_values('eq', member.zone, 'battlefield'),
                image.get('zone', 'battlefield') == 'battlefield',
                compare_values('eq', image.get('controller', member.controller), member.controller),
            )
        )
        if member.position is not None and not 0 <= member.position < len(graph.cards):
            return replace(outcome, permitted=False)
        if member.position is not None and 'oracle_id' in image:
            checks.append(compare_values('eq', image['oracle_id'], graph.cards[member.position].get('oracle_id')))
        objects[identity] = deepcopy(image)
        facts = dict(
            use,
            object=identity,
            actor=member.controller,
            object_controller=member.controller,
            object_owner=member.owner,
            token=member.token,
            origin='battlefield',
            counter_kind=rule.counter_kind,
            amount=rule.quantity,
        )
        if event == 'counter-removed':
            # The selection can contradict the current stock but cannot supply it.
            facts['counter_count'] = balance(
                objects,
                identity,
                rule.counter_kind,
                facts={**member.facts, **use, 'object': identity},
            )
        else:
            facts['placer'] = 'you'
        pending.append(
            Observation(
                event,
                facts,
                objects,
                objects,
                cause=edge.source_id,
                action=edge.source_id,
                producer_key=edge.key,
                participants=proof,
            )
        )
    take, put = pending
    checks.extend((take.facts['object'] != put.facts['object'], named_counters.can_spend(take)))
    return outcome.project(pending, possible=conjunction(checks))
