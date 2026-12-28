"""A resolved spell-cast trigger can change X on that spell without changing its price."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from pydantic import ConfigDict, Field

from pipeline.transforms.strategy.ability_participants import Closed, Text
from pipeline.transforms.strategy.cel_predicates import scale

if TYPE_CHECKING:
    from pipeline.transforms.strategy.ability_contract import Ability
    from pipeline.transforms.strategy.ability_provisions import BoundProvision
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.event_evidence import Ability as Edge


class Rule(Closed):
    """Multiply the X of the triggering spell once, even when the symbol repeats."""

    model_config = ConfigDict(
        json_schema_extra={
            'examples': [
                {'kind': 'multiply-x', 'clause': 'double the value of X', 'scope': 'spell-mana-cost', 'factor': 2}
            ]
        }
    )
    kind: Literal['multiply-x']
    clause: Text = Field(description='Cite the clause multiplying X on the triggering spell.')
    scope: Literal['spell-mana-cost'] = Field(description='Require X in the printed mana cost of the cast face.')
    factor: int = Field(ge=2, description='Printed multiplier. Put the spell selector on the spell-cast trigger.')


def validate(rule: Rule, ability: Ability, index: int, lines: tuple[str, ...]) -> None:
    """Only a direct cast trigger supplies a spell without a separate selection or dependency."""
    from pipeline.transforms.strategy import ability_contract as ac
    from pipeline.transforms.strategy.ability_events import ProvisionResult

    if not isinstance(ability, ac.TriggeredAbility) or not 0 <= index < len(ability.effects):
        raise ValueError('An X multiplier needs its owning cast trigger')
    result = ability.effects[index]
    if not isinstance(result, ProvisionResult) or result.provision != rule:
        raise ValueError('The X multiplier must belong to this result')
    if (
        len(ability.triggers) != 1
        or not isinstance(heard := ability.triggers[0], ac.Trigger)
        or (heard.match.event != 'spell-cast' or heard.same_as or heard.match.subject not in ('any', 'other', 'self'))
    ):
        raise ValueError('An X multiplier must observe the triggering spell')
    if (
        ability.created_by
        or ability.missing_trigger
        or ability.targets
        or ability.payments
        or ability.choices
        or ability.conditions
        or ability.requires
        or result.conditions
        or result.requires
        or result.payment
        or result.mode
        or result.after
        or result.check
    ):
        raise ValueError('An X multiplier requires an independent cast trigger without additional dependencies')


@dataclass(frozen=True, slots=True)
class Resolution:
    """Host evidence that this bound trigger resolved for this cast occurrence."""

    bound: BoundProvision
    cast: Edge
    identity: str | None
    actor: str | None


def apply(
    graph: CompiledGraph,
    cast: Edge,
    *,
    identity: str | None,
    actor: str | None,
    chosen_x: int | None,
    resolved: tuple[Resolution, ...] | None,
) -> tuple[int | None, tuple[BoundProvision, ...]]:
    """Check each resolved trigger against the same native cast and return its ordered proof.

    A known empty sequence leaves X unchanged. Missing resolution evidence cannot
    establish that no trigger changed X. A sibling's resolution has no bearing on this cast.
    """
    from pipeline.transforms.strategy.ability_provisions import BoundProvision
    from pipeline.transforms.strategy.casting_costs import mana_symbols
    from pipeline.transforms.strategy.event_evidence import Observation

    casts = {id(edge): port for edge, port in graph.native if port.event == 'spell-cast'}
    if id(cast) not in casts:
        raise ValueError('Expected a native cast from this graph')
    if chosen_x is not None and (type(chosen_x) is not int or chosen_x < 0):
        raise ValueError('Chosen X must be a nonnegative integer')
    if not identity or not identity.strip() or actor not in ('you', 'opponent') or chosen_x is None or resolved is None:
        return None, ()
    face = graph.cards[cast.position]
    mana = face.get('mana_cost')
    if not mana or 'X' not in mana_symbols(mana):
        return None, ()

    # The printed mana value outside the stack cannot establish a variable spell's stack value.
    observed = Observation(
        'spell-cast',
        {
            'object': cast.object_id,
            'actor': actor,
            'cast_id': identity,
            'origin': casts[id(cast)].origin,
            'token': False,
        },
        {cast.object_id: {**face, 'cmc': None}},
        cause=cast.source_id,
        action=cast.source_id,
    )
    applied: list[BoundProvision] = []
    effective = chosen_x
    for proof in resolved:
        if not isinstance(proof, Resolution) or id(proof.cast) not in casts:
            raise ValueError('A resolution needs a cast from this graph')
        bound = proof.bound
        if not isinstance(bound, BoundProvision) or not bound.belongs_to(graph) or not isinstance(bound.rule, Rule):
            raise ValueError('Expected an admitted X multiplier from this graph')
        if proof.cast is not cast:
            continue
        # A known mismatch excludes a sibling even if its other evidence is incomplete.
        known_identity = bool(proof.identity and proof.identity.strip())
        known_actor = proof.actor in ('you', 'opponent')
        if (known_identity and proof.identity != identity) or (known_actor and proof.actor != actor):
            continue
        if not known_identity or not known_actor:
            return None, ()
        trigger = bound.edge.trigger
        if not trigger or trigger.event != 'spell-cast':
            raise ValueError('The X multiplier lost its cast trigger')
        matches = observed.check(trigger, holder=bound.edge.object_id)
        if matches is None:
            return None, ()
        if matches:
            if any(prior.edge is bound.edge for prior in applied):
                raise ValueError('A cast trigger cannot resolve twice for the same occurrence')
            effective = scale(effective, bound.rule.factor)
            applied.append(bound)
    return effective, tuple(applied)
