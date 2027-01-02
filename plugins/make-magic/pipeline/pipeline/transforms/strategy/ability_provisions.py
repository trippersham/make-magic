"""Admit a typed condition or modification on an Ability without inventing an Event.

A declaration is intrinsic to the card. Only a surviving route can expose a
bound rule. Interrogating the rule does not assert that the route happened.
"""

from __future__ import annotations

from collections.abc import Sequence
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
            and isinstance(result := self.edge.printed_result, ev.RuleResult)
            and self.rule is result.rule
        )

    def belongs_to(self, graph: CompiledGraph) -> bool:
        """Require the admitted edge in this graph, even for equal declarations in another deck."""
        return self.authentic() and any(edge is self.edge for edge in graph.abilities)


def bound(edges: tuple[Edge, ...]) -> tuple[BoundProvision, ...]:
    return tuple(
        BoundProvision(e.position, e.declaration, e.result_index, e.line, result.rule, e)
        for e in edges
        if e.declaration is not None
        and e.result_index is not None
        and isinstance(result := e.printed_result, ev.RuleResult)
    )


def local_dependency(edge: Edge, edges: Sequence[Edge]) -> tuple[str, Edge | None] | None:
    """A derived term needs the single surviving operation that supplied it on this route."""
    from pipeline.transforms.strategy.graph_builder import CANONICAL
    from pipeline.transforms.strategy.provision_prices import GrantedKeywordPrice
    from pipeline.transforms.strategy.provision_values import QuantityValue, StatValue

    if (
        CANONICAL
        and edge.keyword_rule == 'foretell'
        and edge.output
        and edge.output.event in ('spell-cast', 'card-revealed')
    ):
        # The special action and later spell have separate prices, but the
        # card in exile must come from this holder's own setup (CR 702.143a).
        setup = [
            op
            for op in edges
            if op.source_id == edge.source_id
            and op.object_id == edge.object_id
            and op.payment_component
            and op.output
            and op.output.event == 'card-exiled'
            and op.output.origin == 'hand'
        ]
        return 'setup', setup[0] if len(setup) == 1 else None
    if not CANONICAL or not isinstance(effect := edge.printed_result, ev.RuleResult):
        return None
    rule = effect.rule
    if isinstance(rule, GrantedKeywordPrice):
        role = 'grant'
    elif isinstance(rule, (StatValue, QuantityValue)):
        role = 'quantity'
    else:
        return None
    matches = []
    for op in edges:
        if not (
            op.declaration is edge.declaration
            and op.source_id == edge.source_id
            and op.object_id == edge.object_id
            and op.action_id is not None
            and op.action_id == edge.action_id
            and op.route_index is not None
            and op.route_index == edge.route_index
            and op.mode == edge.mode
            and op.payment_id == edge.payment_id
            and op.output
        ):
            continue
        if isinstance(rule, GrantedKeywordPrice):
            if (
                op.output.event == 'ability-granted'
                and isinstance(result := op.printed_result, ev.GrantResult)
                and result.result_id == rule.grant.origin
                and op.output.granted_keyword == result.granted_keyword
            ):
                matches.append(op)
        elif op.result_index == rule.result_index and (
            op.output.event == 'power-toughness-changed' if isinstance(rule, StatValue) else op.investigate
        ):
            matches.append(op)
    return role, matches[0] if len(matches) == 1 else None


class ProvisionEffect(Effect):
    """Keep an admitted result distinct from a standalone payment during emission."""


def admit(ability: Ability, index: int, lines: list[str], extras: dict) -> ProvisionEffect:
    result = ability.effects[index]
    if not isinstance(result, ev.RuleResult):
        raise ValueError('Expected a typed provision')
    rule = result.rule
    n = result.line or ability.line
    source = ability.source_clause or _printed(lines[n - 1])
    if not rule.clause.strip() or rule.clause not in source:
        raise ValueError('A provision must cite its own printed clause')
    from pipeline.transforms.strategy.provision_auras import AuraSourceRecheck
    from pipeline.transforms.strategy.provision_exile import Emblem

    if result.guards or (result.result_id and not isinstance(rule, (Emblem, AuraSourceRecheck))):
        raise ValueError('A provision cannot supply an Event participant')
    if isinstance(result, (ev.RegulateResult, ev.DisplayResult)):
        # Only the same grant on this issuing action is redundant. Two other
        # grants (even from the same source) may legitimately accumulate.
        identified = result.model_copy(update={'line': n})
        for earlier in ability.effects[:index]:
            if (
                isinstance(earlier, type(result))
                and earlier.model_copy(update={'line': earlier.line or ability.line}) == identified
            ):
                raise ValueError('Duplicate rule on the same ability, clause and route')
    provision_schema.validate(rule, ability, index, tuple(lines))
    return ProvisionEffect(output=None, **extras)
