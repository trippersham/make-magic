"""CR 601.2f-h, 702.132a. Witness mana spent on one proposed spell, never a discount."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

from pipeline.transforms.strategy import casting_payments
from pipeline.transforms.strategy.ability_events import Color
from pipeline.transforms.strategy.casting_costs import mana_symbols
from pipeline.transforms.strategy.cel_predicates import conjunction, disjunction
from pipeline.transforms.strategy.combat_events import _identity
from pipeline.transforms.strategy.event_evidence import Ability, CastPaymentTotal, Observation
from pipeline.transforms.strategy.provision_regulation import AllowContribution, CastRule
from pipeline.transforms.strategy.regulations import Action, Cast, Decision

if TYPE_CHECKING:
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph


@dataclass(frozen=True, slots=True)
class Spend:
    """One player's actual mana symbols. Use {0} for a declined contribution."""

    cast_id: str
    payer: str
    mana: str

    def units(self) -> tuple[Color | Literal['C'], ...]:
        """Generic is a requirement. A proposed expenditure must name the mana used."""
        if self.mana == '{0}':
            return ()
        symbols = mana_symbols(self.mana)
        if any(symbol not in ('W', 'U', 'B', 'R', 'G', 'C') for symbol in symbols):
            raise ValueError('Supply one mana letter per unit spent')
        return tuple(cast(Color | Literal['C'], symbol) for symbol in symbols)


def payment_order(caster: str, helper: str | None) -> tuple[str, ...]:
    """The chosen player has the first opportunity both to activate mana abilities and to pay."""
    return (caster,) if helper is None else (helper, caster)


def payment(
    graph: CompiledGraph,
    action: Action,
    decisions: Sequence[Decision],
    spell: Observation,
    spends: Sequence[Spend],
    *,
    timing: bool | None,
    helper: str | None = None,
    increase: int | None = 0,
    reduction: int | None = 0,
) -> bool | None:
    """Test one allocation in price order, generic first and then printed symbols.

    The shared payment consumer checks every regulation, the complete cost and
    the actual total. A grant only changes who may cover the generic prefix.
    """
    total = spell.cast_payment
    if (
        not isinstance(action, Cast)
        or not _identity(action.actor)
        or any(d.action is not action for d in decisions)
        or tuple(s.payer for s in spends) != payment_order(action.actor, helper)
        or any(s.cast_id != spell.facts.get('cast_id') for s in spends)
    ):
        return False
    if not isinstance(total, CastPaymentTotal) or not _identity(spell.facts.get('cast_id')):
        return None
    allowed = True
    if helper is not None:
        if not _identity(helper) or helper == action.actor:
            return False
        grants = [
            d
            for d in decisions
            if isinstance(d.regulation.rule, CastRule) and isinstance(d.regulation.rule.consequence, AllowContribution)
        ]
        if not grants:
            return False
        allowed = disjunction(d.permits() for d in grants)
    contributions = [spend.units() for spend in spends]
    units: tuple[casting_payments.Unit, ...] = tuple(unit for group in contributions for unit in group)
    result = casting_payments.assess(
        graph, action, decisions, spell, units, timing=timing, increase=increase, reduction=reduction
    )
    if helper is not None and result.price is not None:
        generic = sum(int(s) for s in mana_symbols(result.price) if s.isdecimal())
        if not generic or len(contributions[0]) > generic:
            return False
    return conjunction((allowed, result.permitted, True if total.mana_spent is not None else None))


def spell_results(
    graph: CompiledGraph,
    action: Cast,
    decisions: Sequence[Decision],
    spell: Observation,
    spends: Sequence[Spend],
    *,
    timing: bool | None,
    countered: bool | None,
    helper: str | None = None,
    increase: int | None = 0,
    reduction: int | None = 0,
) -> tuple[Ability, ...] | None:
    """Return ordered instructions for a paid spell still resolving (CR 608.2c, 701.6).

    The edges retain their own conditions and selections. This query establishes
    neither a successful movement nor a draw. A counter never refunds the price.
    """
    from pipeline.transforms.strategy.ability_contract import SpellAbility

    permitted = payment(
        graph, action, decisions, spell, spends, timing=timing, helper=helper, increase=increase, reduction=reduction
    )
    if permitted is False or countered is True:
        return ()
    if permitted is None or countered is not False:
        return None
    return tuple(
        edge
        for edge in graph.abilities
        if edge.object_id == action.subject
        and isinstance(edge.declaration, SpellAbility)
        and edge.result_index is not None
        and edge.payment_component is None
    )
