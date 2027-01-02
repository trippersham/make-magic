"""Bind next-turn draws to one creating spell and its resolution evidence."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy import ability_participants as p
from pipeline.transforms.strategy.ability_selection import is_targeting, slot_bounds, slot_options
from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction
from pipeline.transforms.strategy.compiler_diagnostics import RuleViolation
from pipeline.transforms.strategy.corpus_rules import _printed

if TYPE_CHECKING:
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.event_evidence import Ability
    from pipeline.transforms.strategy.participant_assignments import Member


def bind_upkeep(edge: Ability, creator: Ability) -> Ability:
    """Use the admitted creator as a citation. Only its selected spell supplies a player."""
    action = creator.declaration
    draw = edge.printed_result
    if not isinstance(action, ac.SpellAbility) or not isinstance(draw, ev.CountedResult):
        raise ValueError('Expected a creating spell and a delayed draw')
    linked = not p.is_unguarded_you(draw.subject)
    if action.targets:
        if len(action.targets) != 1:
            raise ValueError('Ambiguous target for a delayed action')
        slot = action.targets[0]
        if not is_targeting(slot) or slot_bounds(slot) != (1, 1) or slot.mode or getattr(slot, 'group_by', None):
            raise ValueError('Expected one required target at resolution')
        options = slot_options(slot)
        result = creator.printed_result
        if linked and isinstance(draw.subject, p.Ref) and draw.subject.origin != slot.id:
            raise RuleViolation(
                'Delayed recipient refers to a different selection',
                code='delayed-draw',
                suffix='/effects/0/subject/from',
                expected=f"Use the creating spell's exact target {slot.id!r} for its last controller.",
                observed=str(draw.subject.origin),
            )
        if (linked or isinstance(result, ev.CounterSpell)) and (
            len(options) != 1
            or not isinstance(options[0], (p.Spell, p.SpellSelection))
            or options[0].zone != 'stack'
            or (
                _printed(creator.evidence).partition('.')[0].endswith(' target spell')
                and (options[0].controller != 'either' or options[0].fragment or options[0].guards)
            )
            or not isinstance(result, ev.CounterSpell)
            or not isinstance(result.subject, p.Ref)
            or result.subject.origin != slot.id
            or result.subject.via
            or result.subject.role not in (None, 'subject')
            or (linked and not isinstance(draw.subject, p.Ref))
        ):
            raise ValueError('Delayed action needs the original single targeted spell')
    elif linked or isinstance(creator.printed_result, ev.CounterSpell):
        raise ValueError('Missing selected spell for the delayed controller')
    # upkeep_continuation has proved both the timing and the entire offer.
    # Keep the submitted citations on the declaration and expose the window once.
    from pipeline.transforms.strategy.trigger_links import UPKEEP_WINDOW

    recipient = 'Its controller ' if linked else 'You '
    offer = (text.removeprefix(recipient).removesuffix(f' {UPKEEP_WINDOW}.') for text in draw.conditions)
    return replace(
        edge,
        next_upkeep_from=creator.branch,
        unresolved_actor=linked,
        conditions=(UPKEEP_WINDOW, *offer),
    )


@dataclass(frozen=True)
class Upkeep:
    """Propose one resolution and a relative calendar without simulating turns.

    Count turns from the creating turn (offset zero). Count upkeeps from one,
    with zero for a skipped step. Supply target legality and the last stack
    controller relative to the caster. Leave unknown evidence as None.
    """

    creator: Ability
    turn_offset: int | None
    number: int | None
    resolved: bool | None
    target: Member | None = None
    legal: bool | None = None
    stack_identity: str | None = None


@dataclass(frozen=True)
class DelayedDraw:
    """Eligibility of one trigger, before the player decides whether to draw."""

    ability: Ability
    upkeep: Upkeep
    triggers: bool | None
    player: str | None

    def matches(self, player: str) -> bool | None:
        """Bind the listener to the same player that the schedule supplies."""
        return conjunction((self.triggers, compare_values('eq', self.player, player)))

    @property
    def possible(self) -> bool | None:
        """A missing recipient cannot erase the trigger itself."""
        return conjunction((self.triggers, True if self.player else None))


def delayed_draws(graph: CompiledGraph, upkeep: Upkeep) -> tuple[DelayedDraw, ...]:
    """CR 603.7b and 614.10a. Only the next turn's first upkeep can qualify."""
    creator = upkeep.creator
    if not any(creator is a for a in graph.abilities) or not isinstance(creator.declaration, ac.SpellAbility):
        raise ValueError('Expected an admitted creating spell from this graph')
    edges = [a for a in graph.abilities if a.next_upkeep_from and graph.dependency_roles(a)['created-by'][0] is creator]
    if not edges:
        return ()
    tests = [
        True if graph._available(creator) else None,
        compare_values('eq', upkeep.resolved, True),
        compare_values('eq', upkeep.turn_offset, 1, strict=True),
        compare_values('eq', upkeep.number, 1, strict=True),
    ]
    target = upkeep.target
    if creator.declaration.targets:
        slot = creator.declaration.targets[0]
        assignment = {slot.id: (target,)} if target else {}
        selection = graph.participants(creator, assignment, actor='you', stack_identity=upkeep.stack_identity)
        tests.append(selection.possible)
        tests.append(compare_values('eq', upkeep.legal, True))
    elif target:
        raise ValueError('An untargeted spell cannot supply a target')
    possible = conjunction(tests)
    receipts = []
    for edge in edges:
        player = 'you'
        if edge.unresolved_actor:
            player = target.controller if target and target.controller not in ('either', '') else None
        eligible = conjunction((possible, None)) if edge.key in graph._withheld else possible
        receipts.append(DelayedDraw(edge, upkeep, eligible, player))
    return tuple(receipts)
