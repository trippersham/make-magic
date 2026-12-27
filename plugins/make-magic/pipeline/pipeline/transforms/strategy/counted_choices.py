"""Bind elections on one proposed action before checking its numbered results."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pipeline.transforms.strategy.ability_events import CountedResult
from pipeline.transforms.strategy.ability_participants import BoundedCount
from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction

if TYPE_CHECKING:
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.event_evidence import Ability, AbilityKey, SourceAbilityId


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
    seen = set()
    draws = {}
    tests: list[bool | None] = []
    for edge, take, count in results:
        result = edge.printed_result
        if not isinstance(result, CountedResult) or not any(edge is a for a in graph.abilities):
            raise ValueError('Expected a counted result from this graph')
        if not edge.action_id or edge.action_id != first.action_id or edge.route_index != first.route_index:
            raise ValueError('One proposal cannot cross actions or routes')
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
