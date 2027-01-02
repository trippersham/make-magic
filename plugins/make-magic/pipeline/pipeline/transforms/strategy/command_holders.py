"""Bind an admitted command-zone ability to one of its issuer's current objects."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction
from pipeline.transforms.strategy.combat_events import _identity
from pipeline.transforms.strategy.event_evidence import Ability, Observation
from pipeline.transforms.strategy.provision_exile import Emblem

if TYPE_CHECKING:
    from pipeline.transforms.strategy.ability_provisions import BoundProvision
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.participant_assignments import Member


@dataclass(kw_only=True)
class CommandObservation(Observation):
    """Identify the triggering holder independently of a proposed damage source.

    CR 113.7 and 114.2-4. Several objects can carry the same quoted ability.
    The other supplied holders need distinct identities even when their issuer,
    controller and triggering occurrence agree.
    """

    issuer: BoundProvision | None
    holder: Member
    others: tuple[Member, ...] = ()

    def binds(self, graph: CompiledGraph, edge: Ability, actor: str | None) -> bool | None:
        """Keep the graph's exact creation operation and the holder's own controller."""
        if not edge.command_source:
            return False
        creator = self.issuer
        if creator and (
            not creator.authentic() or not isinstance(creator.rule, Emblem) or creator.edge.key != edge.command_source
        ):
            return False
        suppliers = graph.dependency_roles(edge).get('after', ())
        maker = next((op for op in suppliers if op and op.key == edge.command_source), None)
        member = self.holder
        holders = (member, *self.others)
        ids = [identity for m in holders if (identity := _identity(m.identity))]
        known = set(ids)
        if len(known) != len(ids):
            return False
        # Neither the triggering spell, the ability on the stack, nor a
        # damage recipient can be one of these command-zone objects.
        reserved = [actor, member.controller, 'you', self.facts.get('object'), self.facts.get('stack_identity')]
        if self.trigger and self.trigger.event == 'spell-cast':
            reserved.append(self.trigger.facts.get('object'))
        if any(identity in reserved for identity in known):
            return False
        if any(a.object_id in known and a.object_id != edge.object_id for a in graph.abilities):
            return False
        checks = [
            maker is creator.edge if maker and creator else None,
            True if len(known) == len(holders) else None,
            member.kind == 'object' and member.position is None and member.token is not True,
            compare_values('eq', member.zone, 'command'),
            compare_values('eq', member.owner, member.controller),
            compare_values('eq', member.controller, actor),
        ]
        if self.facts.get('dealer') == member.identity:
            if 'dealer_controller' in self.facts:
                side = self.facts['dealer_controller']
                checks.append(None if side == 'either' else compare_values('eq', side, 'you'))
            if 'dealer_controller_id' in self.facts:
                checks.append(compare_values('eq', self.facts['dealer_controller_id'], member.controller))
        # Variable amounts check their own supplying occurrence in trigger_quantity.
        if edge.trigger and not edge.trigger_amount:
            checks.append(self.trigger.check(edge.trigger, holder=member.identity) if self.trigger else None)
            checks.append(self.trigger.action == edge.source_id if self.trigger and self.trigger.action else None)
        return conjunction(checks)
