"""Bind elections on one proposed action before checking its numbered results."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from pipeline.transforms.strategy.ability_contract import ConditionalChoices
from pipeline.transforms.strategy.ability_events import CountedResult, is_effective_x
from pipeline.transforms.strategy.ability_participants import BoundedCount, Offset
from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction
from pipeline.transforms.strategy.graph_builder import CANONICAL

if TYPE_CHECKING:
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.event_evidence import Ability, AbilityKey, Observation, SourceAbilityId


def uses_life_x(result: object) -> bool:
    """Only a direct, exact read supplies the per-player change at resolution."""
    return (
        CANONICAL
        and isinstance(result, CountedResult)
        and result.event in ('life-loss-drain', 'lifegain')
        and isinstance(result.quantity, BoundedCount)
        and result.quantity.kind == 'exact'
        and not isinstance(result.quantity.amount, Offset)
        and is_effective_x(result.quantity.amount)
    )


def life_action_amount(graph: CompiledGraph, edge: Ability, occurrence: Observation) -> tuple[bool | None, int | None]:
    """The life Event names its recipient. Bind X in the acting player's frame only."""
    from pipeline.transforms.strategy.action_values import ActionValues, result_x

    use = occurrence.announcement
    if not isinstance(use, ActionValues) or use.graph is not graph:
        return None, None
    facts = occurrence.facts
    if not use.owns(graph, edge) or facts.get(use.identity_field) not in (None, use.identity):
        return False, None
    controller = facts.get('source_controller')
    actor = facts.get('caster') if use.identity_field == 'cast_id' else controller
    if actor not in (None, use.actor) or controller not in (None, use.actor):
        return False, None
    if actor in (None, 'player'):
        return None, None
    return result_x(graph, edge, replace(occurrence, facts=dict(facts, actor=actor)))


@dataclass(frozen=True)
class CountProposal:
    """CR 121.2. Each draw has its own ordinal within this proposal and result."""

    possible: bool | None
    choices: Mapping[tuple[SourceAbilityId, str | int], bool | None]
    draws: Mapping[AbilityKey, range]


def propose_counts(graph: CompiledGraph, results: tuple[tuple[Ability, bool | None, int | None], ...]) -> CountProposal:
    """Check only supplied instructions. Never use the result count to infer a decision."""
    if not results:
        raise ValueError('A count proposal needs an action')
    first = results[0][0]
    choices = {}
    modes: dict[SourceAbilityId, set[str]] = {}
    seen = set()
    draws = {}
    tests: list[bool | None] = []
    for edge, take, count in results:
        result = edge.printed_result
        if not isinstance(result, CountedResult) or not any(edge is a for a in graph.abilities):
            raise ValueError('Expected a counted result from this graph')
        if not edge.action_id or edge.action_id != first.action_id or edge.route_index != first.route_index:
            raise ValueError('One proposal cannot cross actions or routes')
        if edge.mode and edge.declaration and (bounds := edge.declaration.choices):
            # A proposal may omit other instructions, so only the maximum can exclude it.
            selected = modes.setdefault(edge.source_id, set())
            selected.add(edge.mode)
            allowed = len(selected) <= bounds.maximum
            if isinstance(bounds, ConditionalChoices) and allowed != (len(selected) <= bounds.change.count.maximum):
                tests.append(None)
            else:
                tests.append(allowed)
        if edge.key in seen:
            raise ValueError('Supply one count per instruction')
        seen.add(edge.key)
        if (take is not None and type(take) is not bool) or (count is not None and type(count) is not int):
            raise ValueError('An election needs a Boolean decision and an integer count')
        if choice := edge.optional_choice:
            previous = choices.setdefault(choice, take)
            if previous is None:
                choices[choice] = take
            elif take is not None:
                tests.append(compare_values('eq', previous, take))
    # Resolve a shared election once even if its witness follows a dependent count.
    for edge, take, count in results:
        result = edge.printed_result
        assert isinstance(result, CountedResult)
        if choice := edge.optional_choice:
            take = choices[choice]
        if take is None:
            tests.append(None)
        elif not take:
            tests.extend((edge.optional, compare_values('eq', count, 0)))
        else:
            quantity = result.quantity
            upper = quantity.amount if isinstance(quantity, BoundedCount) else quantity
            lower = 0 if isinstance(quantity, BoundedCount) and quantity.kind == 'up-to' else upper
            tests.extend((compare_values('lte', lower, count), compare_values('lte', count, upper)))
        if result.event == 'draw-a-card' and count is not None:
            draws[edge.key] = range(1, count + 1)
    possible = conjunction(tests)
    return CountProposal(possible, choices, draws if possible else {})
