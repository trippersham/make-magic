"""CR 702.166. Bargain is an optional additional sacrifice on a specific spell."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.event_evidence import Ability, Observation

EVENTS: dict[str, str] = {}
TERMS = {'Bargain': ('property:bargain', 'permanent-sacrificed', 'spell-cast')}
KEYWORDS = {'Bargain': 'Name only.'}


def resolve(term: str, clause: str, line: int) -> list[dict]:
    """Keep the type and token alternatives on one selected permanent."""
    from pipeline.transforms.strategy.corpus_properties import _property
    from pipeline.transforms.strategy.corpus_spells import _cast
    from pipeline.transforms.strategy.fragments import PERMANENT

    if term != 'Bargain' or clause.casefold() != 'bargain':
        raise ValueError('Bargain takes no parameter')
    cast = _cast(
        line,
        'You may sacrifice an artifact, enchantment, or token as an additional cost.',
        {'sacrifice': PERMANENT, 'sacrifice_count': 1},
        sacrifice_guards=[
            {
                'condition': 'event.object_controller == event.actor',
                'any_of': [[{'fragment': 't:artifact or t:enchantment'}], [{'condition': 'event.token'}]],
            }
        ],
    )
    return [_property(line, term), cast]


def qualify(edges: list[Ability], base_mana: str | None) -> list[Ability]:
    """Attach the keyword's price without requiring a second printed cost header."""
    from pipeline.transforms.strategy.casting_costs import CastingCost

    if edges[0].property_name == 'bargain':
        return edges
    price = CastingCost(kind='optional', line=edges[0].line, cost=edges[0].cost)
    return [
        replace(edge, casting=price, base_mana=base_mana, quantity=1 if edge.payment_component else edge.quantity)
        for edge in edges
    ]


def matches_cast(occurrence: Observation, proposal: Observation) -> bool:
    """The same component can recur on different casts. Compare all supplied identities."""
    from pipeline.transforms.strategy.event_evidence import CastPaymentTotal

    receipt = proposal.cast_payment
    if receipt is not None:
        if not isinstance(receipt, CastPaymentTotal):
            return False
        total = occurrence.cast_payment
        if total and total.mana_spent is not None and receipt.mana_spent not in (None, total.mana_spent):
            return False
        for evidence in (occurrence, proposal):
            if not receipt.matches(
                spell=occurrence.facts.get('object'),
                cast_id=evidence.facts.get('cast_id'),
                caster=evidence.facts.get('caster'),
            ):
                return False
    for field in ('cast_id', 'caster'):
        expected = occurrence.facts.get(field)
        actual = proposal.facts.get(field)
        if any(not isinstance(v, str) or not v.strip() for v in (expected, actual) if v is not None):
            return False
        if actual is not None and expected is not None and actual != expected:
            return False
    return proposal.facts.get('controller') in (None, proposal.facts.get('actor'))


def paid(
    graph: CompiledGraph,
    cast: Ability,
    spell: Observation,
    *,
    elected: bool | None,
    payments: Sequence[Observation],
    modifiers: Sequence[Ability] = (),
) -> bool | None:
    """Check the optional component on this proposal, without inferring a play or mana spend.

    CR 702.166b-c links the declaration to this particular keyword. A possibility
    query without cast identities is insufficient for a dependent result.
    """
    if (
        cast.keyword_rule != 'bargain'
        or not cast.output
        or cast.output.event != 'spell-cast'
        or not cast.casting
        or cast.casting.kind != 'optional'
    ):
        return False
    if not any(edge.property_name == 'bargain' and edge.source_id == cast.source_id for edge in graph.abilities):
        return None
    if elected is None:
        return None
    price = cast.casting.select(cast.base_mana, pay_optional=elected)
    if elected is not True or not price.additional:
        return False
    if not payments:
        return None
    outcome = graph.replace_pending(cast, spell, modifiers, payments=payments)
    if outcome.permitted is not True:
        return outcome.permitted
    payment = payments[0]
    if not outcome.proposed.facts.get('cast_id') or not (payment.facts.get('cast_id') or payment.cast_payment):
        return None
    return True
