"""Bind a printed lifelink property to the dealer of one proposed hit (CR 702.15)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from pipeline.transforms.strategy.cel_predicates import compare_values

if TYPE_CHECKING:
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.damage_rules import NextPrevention
    from pipeline.transforms.strategy.event_evidence import Ability, Observation
    from pipeline.transforms.strategy.replacement_rules import ReplacementOutcome


def resolve(
    graph: CompiledGraph,
    edge: Ability,
    pending: Observation,
    modifiers: Sequence[Ability],
    *,
    uncontrolled: bool = False,
    preventions: Sequence[NextPrevention] = (),
) -> ReplacementOutcome:
    """Test this exact keyword on supplied damage without inventing a damage producer.

    A spell may cause a different object to deal damage. Only the dealer can
    supply lifelink. Supply dealer_owner and explicitly establish lack of a
    controller for CR 120.3f. A missing controller alone stays unknown.
    """
    if (
        edge.keyword_rule != 'lifelink'
        or edge.property_name != 'lifelink'
        or edge.conditions
        or edge.requires
        or edge.granted_by
        or not any(edge is candidate for candidate in graph.abilities)
    ):
        raise ValueError('Expected an admitted unconditional lifelink property from this graph')
    facts = pending.facts
    if type(uncontrolled) is not bool or (uncontrolled and facts.get('dealer_controller') is not None):
        raise ValueError('An uncontrolled dealer cannot have a controller')
    if any(field in facts for field in ('lifelink', 'lifelink_key', 'dealer_uncontrolled')):
        raise ValueError('Supply the property through its edge only')
    if compare_values('eq', facts.get('dealer'), edge.object_id) is True:
        facts = dict(facts, lifelink=True, lifelink_key=edge.key, dealer_uncontrolled=uncontrolled)
        pending = replace(pending, facts=facts)
    return graph.external_damage(pending, modifiers, preventions=preventions)
