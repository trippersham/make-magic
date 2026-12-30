"""Source and dependency checks for the shared meld instruction (CR 701.42, 713)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

from pydantic import Field

from pipeline.transforms.strategy import ability_participants as p
from pipeline.transforms.strategy.graph_builder import CANONICAL

if TYPE_CHECKING:
    from pipeline.transforms.strategy.ability_contract import Ability
    from pipeline.transforms.strategy.event_evidence import Ability as Edge


class Meld(p.Closed):
    """Meld two exiled cards. Keep both card-exiled results on the owning ability.

    Cite the entire ownership and control condition in the ability's conditions.
    Choose exactly one partner without targeting it, on the battlefield with
    snapshot resolution and controller you. Use the printed type and exact
    name in the fragment. Reference both named exile actions directly with
    role action. The provision supplies both dependencies, so leave after
    empty. The catalog supplies the result. A reminder creates no action.
    """

    if CANONICAL:
        __doc__ = """Meld two exiled cards. Keep both card-exiled results on the owning ability.

        Cite the entire ownership and control condition in the ability's conditions.
        Choose exactly one partner without targeting it, on the battlefield with
        snapshot resolution and controller you. Use the printed type and exact
        name in the fragment. Reference both named exile actions with role action.
        The provision supplies both dependencies. Omit a separate success test.
        The catalog supplies the result. A reminder creates no action.
        """

    kind: Literal['meld'] = Field(description='Combine the genuine pair after both exiles succeed.')
    clause: p.Text = Field(description='Cite the printed “meld them into …” command including the result name.')
    source_exile: p.Operation[Literal['action']] = Field(description='Earlier card-exiled action on self.')
    partner_exile: p.Operation[Literal['action']] = Field(
        description='Earlier card-exiled action on the named partner.'
    )
    condition: Literal['trigger-and-resolution', 'resolution'] = Field(
        description='Check ownership and control at both boundaries for an intervening if, else at resolution.'
    )


def validate(rule: Meld, ability: Ability, index: int, lines: tuple[str, ...]) -> None:
    """Corroborate one cited command, its condition and two local non-alternative suppliers."""
    from pipeline.transforms.strategy import ability_contract as ac
    from pipeline.transforms.strategy import ability_events as ev

    result = ability.effects[index]
    if not isinstance(ability, (ac.TriggeredAbility, ac.ActivatedAbility)) or result.after or result.check:
        raise ValueError('Meld needs a trigger or activation with two explicit exile references')
    if sum(isinstance(e, ev.ProvisionResult) and isinstance(e.provision, Meld) for e in ability.effects) != 1:
        raise ValueError('One instruction cannot supply two combined permanents')
    if isinstance(ability, ac.TriggeredAbility) and not (
        len(ability.triggers) == 1 and isinstance(ability.triggers[0], ac.Step) and ability.triggers[0].player == 'you'
    ):
        raise ValueError('A scheduled meld requires one verified step on your turn')
    text = ability.source_clause or lines[ability.line - 1]
    if (
        not rule.clause.startswith('meld them into ')
        or 'exile them, then ' + rule.clause not in text
        or 'if you both own and control' not in text.lower()
        or not any('both own and control' in c and c in text for c in ability.conditions)
    ):
        raise ValueError('Meld needs its own printed condition and command')
    intervening = isinstance(ability, ac.TriggeredAbility)
    if intervening != (rule.condition == 'trigger-and-resolution'):
        raise ValueError('Meld must preserve the intervening condition')
    if len(ability.targets) != 1 or not isinstance(slot := ability.targets[0], p.NamedParticipant):
        raise ValueError('Meld needs its own named partner')
    obj = slot.eligible
    if not (
        isinstance(obj, p.Object)
        and obj.controller == 'you'
        and obj.zone == 'battlefield'
        and obj.destination in (None, 'exile')
        and obj.snapshot == 'resolution'
        and obj.token is None
        and isinstance(slot.count, p.BoundedCount)
        and slot.count.kind == 'exact'
        and slot.count.amount == 1
        and not (slot.targeting or slot.group_by or slot.mode)
        and (match := re.fullmatch(r't:(\w+) !"([^"]+)"', obj.fragment))
        and f'{match[1]} named {match[2]}, exile them, then ' in text
    ):
        raise ValueError('Meld needs one non-targeting battlefield selection with the printed type and exact name')
    for ref, subject in ((rule.source_exile, 'self'), (rule.partner_exile, slot.id)):
        prior = [e for e in ability.effects[:index] if e.result_id == ref.origin]
        if not (
            ref.role == 'action'
            and len(prior) == 1
            and isinstance(move := prior[0], ev.ObjectResult)
            and move.event == 'card-exiled'
            and isinstance(move.subject, p.Ref)
            and move.subject.origin == subject
            and move.subject.role in (None, 'subject')
            and move.subject.via is None
            and move.mode == result.mode
            and move.payment == result.payment
            and move.optional is False
            and not (move.after or move.check or move.guards or move.requires)
        ):
            raise ValueError('Meld requires separate earlier exiles of self and the named partner on this route')


def suppliers(edge: Edge, edges: Sequence[Edge]) -> dict[str, tuple[Edge | None, ...]]:
    """Require each role separately. A list of alternatives would let either exile suffice."""
    from pipeline.transforms.strategy.ability_events import ProvisionResult

    effect = edge.printed_result
    if not isinstance(effect, ProvisionResult) or not isinstance(rule := effect.provision, Meld):
        return {}
    roles = {}
    for role, ref in (('source-exile', rule.source_exile), ('partner-exile', rule.partner_exile)):
        matches = [
            e
            for e in edges
            if e.declaration is edge.declaration
            and e.action_id == edge.action_id
            and e.source_id == edge.source_id
            and e.route_index == edge.route_index
            and e.output
            and e.output.event == 'card-exiled'
            and e.printed_result
            and e.printed_result.result_id == ref.origin
        ]
        roles[role] = (matches[0] if len(matches) == 1 else None,)
    return roles
