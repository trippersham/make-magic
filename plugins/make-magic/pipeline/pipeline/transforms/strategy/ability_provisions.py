"""Admit a typed condition or modification on an Ability without inventing an Event.

A declaration is intrinsic to the card. Only a surviving route can expose a
bound rule. Interrogating the rule does not assert that the route happened.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy import provision_schema
from pipeline.transforms.strategy.corpus_rules import _printed
from pipeline.transforms.strategy.instructions import Effect

if TYPE_CHECKING:
    from pipeline.transforms.strategy.ability_contract import Ability
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.event_evidence import Ability as Edge
    from pipeline.transforms.strategy.provision_schema import Rule


@dataclass(frozen=True, slots=True)
class BoundProvision:
    """One verified result on one route, retaining the full payment and source evidence."""

    position: int
    declaration: Ability
    result_index: int
    line: int
    rule: Rule
    edge: Edge

    def authentic(self) -> bool:
        """A caller cannot substitute a different result, holder, or rule on a real edge."""
        return (
            self.declaration is self.edge.declaration
            and self.position == self.edge.position
            and self.result_index == self.edge.result_index
            and self.line == self.edge.line
            and 0 <= self.result_index < len(self.declaration.effects)
            and isinstance(result := self.edge.printed_result, ev.ProvisionResult)
            and self.rule is result.provision
        )

    def belongs_to(self, graph: CompiledGraph) -> bool:
        """Require the admitted edge in this graph, even for equal declarations in another deck."""
        return self.authentic() and any(edge is self.edge for edge in graph.abilities)


def bound(edges: tuple[Edge, ...]) -> tuple[BoundProvision, ...]:
    return tuple(
        BoundProvision(e.position, e.declaration, e.result_index, e.line, result.provision, e)
        for e in edges
        if e.declaration is not None
        and e.result_index is not None
        and isinstance(result := e.printed_result, ev.ProvisionResult)
    )


class ProvisionEffect(Effect):
    """Keep an admitted result distinct from a standalone payment during emission."""


def admit(ability: Ability, index: int, lines: list[str], extras: dict) -> ProvisionEffect:
    result = ability.effects[index]
    if not isinstance(result, ev.ProvisionResult):
        raise ValueError('Expected a typed provision')
    rule = result.provision
    n = result.line or ability.line
    source = ability.source_clause or _printed(lines[n - 1])
    if not rule.clause.strip() or rule.clause not in source:
        raise ValueError('A provision must cite its own printed clause')
    from pipeline.transforms.strategy.provision_auras import AuraSourceRecheck
    from pipeline.transforms.strategy.provision_exile import Emblem

    if result.guards or (result.result_id and not isinstance(rule, (Emblem, AuraSourceRecheck))):
        raise ValueError('A provision cannot supply an Event participant')
    provision_schema.validate(rule, ability, index, tuple(lines))
    return ProvisionEffect(output=None, **extras)
