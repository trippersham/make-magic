"""Keep proven producer evidence separate from a failed scheduled action."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy.ability_events import ProvisionResult
from pipeline.transforms.strategy.provision_values import QuantityValue

if TYPE_CHECKING:
    from pipeline.transforms.strategy.ability_compiler import Receipt
    from pipeline.transforms.strategy.event_evidence import Ability


def _creator_result(
    doc: ac.Extraction, failures: list[tuple[int, int] | None], owner: int, spell: ac.SpellAbility
) -> str | None:
    """Only one disputed cross-action success on a later schedule is separable."""
    if len(failures) != 1 or failures[0] is None:
        return None
    index, ordinal = failures[0]
    if not owner < index < len(doc.abilities):
        return None
    later = doc.abilities[index]
    if not (
        isinstance(later, ac.TriggeredAbility)
        and later.line == spell.line
        and later.occurrence > spell.occurrence
        and later.source_clause
        and later.created_by
        and later.created_by.origin == spell.id
        and all(isinstance(t, ac.Step) for t in later.triggers)
        and 0 <= ordinal < len(later.effects)
    ):
        return None
    failed = later.effects[ordinal]
    if not failed.after or failed.after[0].role not in (None, 'action') or failed.payment or failed.mode:
        return None
    return failed.after[0].origin


def schedule_suppliers(
    edges: list[Ability],
    gaps: set[int],
    doc: ac.Extraction,
    failed_effects: dict[int, list[tuple[int, int] | None]],
    evidence: dict[str, Receipt],
) -> dict[str, tuple[str, ...]]:
    """Keep a counted operation and its annotation only on a complete ordinary spell route.

    These are checks on surviving receipts. They do not require the earlier
    Events to succeed or turn an announced quantity into an observed count.
    """
    if not gaps or not failed_effects:
        return {}
    suppliers = {}
    for owner, spell in enumerate(doc.abilities):
        if (
            spell.line not in gaps
            or not isinstance(spell, ac.SpellAbility)
            or not spell.id
            or spell.source_clause
            or spell.conditions
            or spell.requires
            or spell.choices
            or spell.payments
            or spell.additional
            or not (name := _creator_result(doc, failed_effects.get(spell.line, []), owner, spell))
        ):
            continue
        route = [e for e in edges if e.declaration is spell]
        if len({e.action_id for e in route}) != 1 or any(
            e.line != spell.line
            or e.mode
            or e.cost
            or e.payment_id
            or e.optional
            or e.after
            or e.requires
            or not (receipt := evidence.get(e.branch))
            or receipt.ability != owner
            or receipt.effect != e.result_index
            or receipt.route != e.route_index
            for e in route
        ):
            continue
        results = [e for e in route if e.result_index is not None]
        if [e.result_index for e in results] != list(range(len(spell.effects))):
            continue
        creators = [e for e in results if e.output and e.printed_result and e.printed_result.result_id == name]
        if len(creators) != 1:
            continue
        counts = Counter(
            e.provision.result_index
            for e in spell.effects
            if isinstance(e, ProvisionResult) and isinstance(e.provision, QuantityValue)
        )
        for amount in results:
            effect = amount.printed_result
            if not isinstance(effect, ProvisionResult) or not isinstance(rule := effect.provision, QuantityValue):
                continue
            producer = results[rule.result_index]
            if (
                counts[rule.result_index] != 1
                or creators[0].result_index is None
                or creators[0].result_index >= rule.result_index
                or not producer.output
                or producer.output.actor != 'you'
                or producer.conditions != (rule.clause,)
                or amount.conditions
            ):
                continue
            suppliers[producer.branch] = (creators[0].branch,)
            suppliers[amount.branch] = (producer.branch,)
    return suppliers
