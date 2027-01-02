"""Typed mechanical changes admitted by the same contract as Event results."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from pydantic import Field

from pipeline.transforms.strategy import (
    provision_auras,
    provision_characteristics,
    provision_copies,
    provision_exchange,
    provision_exile,
    provision_foundry,
    provision_land,
    provision_meld,
    provision_move,
    provision_permissions,
    provision_prices,
    provision_regulation,
    provision_values,
    provision_windows,
    provision_x,
)
from pipeline.transforms.strategy.ability_participants import Closed
from pipeline.transforms.strategy.graph_builder import CANONICAL

if TYPE_CHECKING:
    from pipeline.transforms.strategy.ability_contract import Ability


class Terms[Operation, Disposition](Closed):
    """Apply exactly one action-specific term. The disposition identifies its own supplier and evidence."""

    operation: Operation = Field(description='Action governed by this rule. A grant never produces the action.')
    disposition: Disposition = Field(description='Terms for this operation only. Cite the printed clause here.')


# The operation identifies the proposed action. Its supplier determines
# which prices and linked receipts can exist on this declaration.
type StaticPrice = (
    provision_prices.AlternativeManaPayment
    | provision_prices.ManaCostWaiver
    | provision_prices.GrantedKeywordPrice
    | provision_prices.GenericPriceReduction[provision_prices.CastPriceCount]
)
type SharedRegulation = (
    provision_land.LandRule
    | provision_regulation.CastRule
    | provision_regulation.ActivationRule
    | Terms[Literal['cast'], provision_exile.ExileCast]
    | Terms[Literal['activate'], provision_permissions.ActivationManaAnyColor]
    | Terms[Literal['attack'], provision_permissions.AttackAlone]
    | Terms[Literal['attack', 'block'], provision_permissions.CombatProhibition]
    | Terms[Literal['block'], provision_permissions.BlockingProhibition]
    | Terms[Literal['assign-combat-damage'], provision_permissions.CombatAssignmentProhibition]
)

type StaticRegulation = (
    SharedRegulation
    | Terms[Literal['cast'], StaticPrice]
    | Terms[Literal['untap'], provision_permissions.UntapProhibition]
)
type ActivatedRegulation = (
    SharedRegulation
    | Terms[Literal['cast'], provision_foundry.LinkedPaidExileOffer]
    | Terms[Literal['activate'], provision_prices.GenericPriceReduction[provision_prices.ControlledPriceCount]]
)
type Regulation = StaticRegulation | ActivatedRegulation

type Operation = (
    provision_exchange.ExchangeControl
    | provision_exchange.ExchangeLife
    | provision_move.CounterMove
    | provision_exile.Emblem
    | provision_meld.Meld
    | provision_windows.NextTurnSkip
)

if TYPE_CHECKING or CANONICAL:
    type Rule = (
        provision_auras.Rule
        | Operation
        | provision_values.Rule
        | provision_x.Rule
        | provision_characteristics.Rule
        | provision_windows.Rule
        | provision_copies.Rule
        | provision_land.LandRule
        | provision_land.DisplayRule
        | provision_permissions.Rule
        | provision_permissions.CombatProhibition
        | provision_permissions.UntapProhibition
        | provision_foundry.Rule
        | provision_exile.Rule
        | provision_prices.Rule
        | provision_regulation.CastRule
        | provision_regulation.ActivationRule
    )
else:
    type Rule = (
        provision_auras.Rule
        | provision_characteristics.Rule
        | provision_copies.Rule
        | provision_exchange.ExchangeControl
        | provision_exile.Rule
        | provision_foundry.Rule
        | provision_meld.Meld
        | provision_permissions.Rule
        | provision_prices.Rule
        | provision_regulation.CastRule
        | provision_regulation.ActivationRule
        | provision_values.Rule
        | provision_windows.Rule
        | provision_x.Rule
    )


def validate(rule: Rule, ability: Ability, index: int, lines: tuple[str, ...]) -> None:
    """Resolve semantic references after the provider has enforced the closed union."""
    if isinstance(rule, (provision_land.LandRule, provision_land.DisplayRule)):
        return provision_land.validate(rule, ability, index, lines)
    if isinstance(rule, (provision_exchange.ExchangeControl, provision_exchange.ExchangeLife)):
        return provision_exchange.validate(rule, ability, index)
    if isinstance(rule, provision_move.CounterMove):
        return provision_move.validate(rule, ability, index)
    if isinstance(rule, provision_x.Rule):
        return provision_x.validate(rule, ability, index, lines)
    if isinstance(rule, (provision_regulation.CastRule, provision_regulation.ActivationRule)):
        from pipeline.transforms.strategy import linked_exile

        if (
            isinstance(rule, provision_regulation.CastRule)
            and isinstance(rule.disposition, provision_regulation.AllowImmediate)
            and ability.kind == 'static'
        ):
            raise ValueError('An immediate offer needs a resolving spell, activation or trigger')
        if binding := linked_exile.binding_of(ability.effects[index]):
            linked_exile.validate(binding, ability, index)
        from pipeline.transforms.strategy import immediate_exile

        if card := immediate_exile.binding_of(ability.effects[index]):
            source = ability.source_clause or lines[(ability.effects[index].line or ability.line) - 1]
            immediate_exile.validate(card, ability, index, source=source)
        return
    if isinstance(
        rule,
        (
            provision_auras.AuraSourceRecheck,
            provision_auras.AuraLinkedEnchant,
            provision_auras.AuraEnchantLoss,
            provision_auras.AuraSubtypeSetting,
            provision_auras.AuraOffTimingCleanup,
        ),
    ):
        return provision_auras.validate(rule, ability, index, lines)
    if isinstance(rule, (provision_characteristics.Rule)):
        return provision_characteristics.validate(rule, ability, index, lines)
    if isinstance(
        rule,
        (
            provision_copies.EntryCopyValues,
            provision_copies.SharedName,
            provision_copies.CopyTargets,
            provision_copies.ReturnOriginal,
        ),
    ):
        return provision_copies.validate(rule, ability, index, lines)
    if isinstance(rule, provision_meld.Meld):
        return provision_meld.validate(rule, ability, index, lines)
    if isinstance(rule, (provision_exile.ExileCast, provision_exile.Emblem)):
        return provision_exile.validate(rule, ability, index, lines)
    if isinstance(rule, (provision_foundry.PaidSpellResolutionExile, provision_foundry.LinkedPaidExileOffer)):
        return provision_foundry.validate(rule, ability, index, lines)
    if isinstance(
        rule,
        (
            provision_permissions.CastingAsFlash,
            provision_permissions.CastProhibition,
            provision_permissions.CastManaValueProhibition,
            provision_permissions.ActivationProhibition,
            provision_permissions.ActivationManaAnyColor,
            provision_permissions.BlockingProhibition,
            provision_permissions.CombatProhibition,
            provision_permissions.UntapProhibition,
            provision_permissions.AttackAlone,
            provision_permissions.CombatAssignmentProhibition,
        ),
    ):
        return provision_permissions.validate(rule, ability, index, lines)
    if isinstance(
        rule,
        (
            provision_prices.AlternativeManaPayment,
            provision_prices.ManaCostWaiver,
            provision_prices.GenericPriceReduction,
            provision_prices.GrantedKeywordPrice,
        ),
    ):
        return provision_prices.validate(rule, ability, index, lines)
    if isinstance(rule, (provision_values.SacrificeValue, provision_values.StatValue, provision_values.QuantityValue)):
        return provision_values.validate(rule, ability, index, lines)
    if isinstance(
        rule, (provision_windows.PregameOption, provision_windows.EntryWithCounters, provision_windows.NextTurnSkip)
    ):
        return provision_windows.validate(rule, ability, index, lines)
    raise ValueError('Unregistered rule')
