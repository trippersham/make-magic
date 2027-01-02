"""Permissions supplied by a specific exile and independent command-zone holders."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from pipeline.transforms.strategy import ability_participants as p
from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction
from pipeline.transforms.strategy.fragments import compile_fragment

if TYPE_CHECKING:
    from pipeline.transforms.strategy.ability_contract import Ability
    from pipeline.transforms.strategy.ability_provisions import BoundProvision
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.event_evidence import Ability as Edge
    from pipeline.transforms.strategy.participant_assignments import CandidatePool, Member
    from pipeline.transforms.strategy.regulations import Cast


class ExileCast(p.Closed):
    """The actor may cast any subset once. Card and spell faces can differ."""

    kind: Literal['cast-from-exile']
    clause: p.Text
    exiled: p.ResultName
    window: Literal['resolution', 'turn']
    mana_cost: Literal['ordinary', 'waived']
    card_filter: p.Fragment
    spell_filter: p.Fragment


class Emblem(p.Closed):
    """A player gets an emblem in the command zone, with its own quoted ability."""

    kind: Literal['emblem']
    clause: p.Text
    zone: Literal['command']
    owner: Literal['you']
    controller: Literal['you']


type Rule = ExileCast | Emblem


def validate(rule: Rule, ability: Ability, index: int, lines: tuple[str, ...]) -> None:
    from pipeline.transforms.strategy import ability_contract as ac
    from pipeline.transforms.strategy import ability_events as ev

    effect = ability.effects[index]
    if isinstance(rule, Emblem):
        if (
            not ability.id
            or not effect.result_id
            or not isinstance(ability, (ac.ActivatedAbility, ac.SpellAbility, ac.TriggeredAbility))
        ):
            raise ValueError('A created holder requires both its creator and its result name')
        return
    if len(effect.after) != 1 or effect.after[0].origin != rule.exiled or effect.after[0].role != 'action':
        raise ValueError('A cast offer requires its own successful exile')
    suppliers = [e for e in ability.effects[:index] if e.result_id == rule.exiled]
    if len(suppliers) != 1 or not isinstance(src := suppliers[0], ev.ObjectResult) or src.event != 'card-exiled':
        raise ValueError('Expected one earlier exile on this action')
    if (
        not isinstance(src.subject, p.Ref)
        or not isinstance(ability, ac.Selecting)
        or not any(
            slot.id == src.subject.origin and isinstance(getattr(slot, 'count', None), p.LibraryCount)
            for slot in ability.targets
        )
    ):
        raise ValueError('The exiled group needs a named, ordered selection')
    for expr in (rule.card_filter, rule.spell_filter):
        compile_fragment(expr)


@dataclass(frozen=True)
class CastRequest:
    """One proposed spell and the exile receipt that makes its card available."""

    identity: str
    exiled_by: Edge
    caster: str | None
    zone: str | None
    spell: dict | None


@dataclass(frozen=True)
class _Waiver:
    """Only graph faces in the selected subset can use this resolution's price."""

    graph: CompiledGraph
    actor: str | None
    subjects: frozenset[str]


@dataclass(frozen=True)
class CastOffer:
    possible: bool | None
    mana_cost_waived: bool
    additional_costs_waived: Literal[False] = False
    # Changing the verdict with dataclasses.replace must discard the binding.
    _waiver: _Waiver | None = field(init=False, default=None, repr=False, compare=False)

    def waives(self, graph: CompiledGraph, action: Cast) -> bool | None:
        """Check a proposed immediate cast independently of any other origin grant."""
        proof = self._waiver
        if proof is None or proof.graph is not graph or action.subject not in proof.subjects:
            return False
        return conjunction(
            (
                self.possible,
                compare_values('eq', action.actor, proof.actor),
                compare_values('eq', action.origin, 'exile'),
            )
        )


def offers(
    graph: CompiledGraph,
    bound: BoundProvision,
    members: tuple[Member, ...],
    choices: tuple[CastRequest, ...],
    *,
    actor: str | None,
    during_resolution: bool | None,
    same_turn: bool | None,
    pool: CandidatePool | None = None,
) -> CastOffer:
    """Evaluate a proposed subset against this route, without asserting any cast occurred."""
    rule = bound.rule
    if not isinstance(rule, ExileCast) or not bound.belongs_to(graph):
        raise ValueError('Use a cast permission from this graph')
    suppliers = [
        edge
        for edge in graph.abilities
        if edge.declaration is bound.declaration
        and edge.source_id == bound.edge.source_id
        and edge.route_index == bound.edge.route_index
        and edge.action_id == bound.edge.action_id
        and edge.branch in bound.edge.after
        and edge.output
        and edge.output.event == 'card-exiled'
    ]
    # A projected graph can retain the grant without its selected group.
    if len(suppliers) != 1 or (slot := suppliers[0].selection_id) is None:
        return CastOffer(None, rule.mana_cost == 'waived')
    supplier = suppliers[0]
    assignment = graph.participants(supplier, {slot: members}, actor=actor, pools={slot: pool} if pool else None)
    known = {m.identity: m for m in members if m.identity}
    allowed = [assignment.possible]
    chosen = set()
    subjects = set()
    for request in choices:
        allowed.extend(
            (
                request.exiled_by is supplier,
                request.identity not in chosen,
                compare_values('eq', request.caster, actor),
                compare_values('eq', request.zone, 'exile'),
                during_resolution if rule.window == 'resolution' else same_turn,
            )
        )
        chosen.add(request.identity)
        if not (member := known.get(request.identity)):
            allowed.append(False if all(m.identity for m in members) else None)
            continue
        # Only an exact native spell can carry the waiver into allocation.
        # A position supplies characteristics, never a new occurrence ID.
        position = member.position
        if (
            type(position) is int
            and 0 <= position < len(graph._cards)
            and request.identity == str(position)
            and request.spell == graph._cards[position]
        ):
            subjects.add(request.identity)
        # Other face proposals can still be evaluated for eligibility.
        card_id = (member.resolution or {}).get('oracle_id')
        spell_id = (request.spell or {}).get('oracle_id')
        if card_id or spell_id:
            allowed.append(compare_values('eq', card_id, spell_id))
        allowed.extend(
            (
                compile_fragment(rule.card_filter)(member.resolution or {}),
                compile_fragment(rule.spell_filter)(request.spell or {}),
            )
        )
    offer = CastOffer(conjunction(allowed), rule.mana_cost == 'waived')
    if offer.mana_cost_waived and rule.window == 'resolution':
        object.__setattr__(offer, '_waiver', _Waiver(graph, actor, frozenset(subjects)))
    return offer


def holder_trigger(ability: Ability, edges: list[Edge], lines: list[str]) -> tuple[str, str] | None:
    """Resolve the quoted ability against a surviving command-zone creation receipt."""
    from pipeline.transforms.strategy import ability_contract as ac
    from pipeline.transforms.strategy import ability_events as ev

    if not isinstance(ability, ac.TriggeredAbility) or not ability.created_by or not ability.source_clause:
        return None
    creators = [
        e
        for e in edges
        if e.line == ability.line
        and e.declaration
        and e.declaration.id == ability.created_by.origin
        and isinstance(e.printed_result, ev.RuleResult)
        and isinstance(e.printed_result.rule, Emblem)
    ]
    if not creators:
        return None
    creator = creators[0]
    result = creator.printed_result
    assert isinstance(result, ev.RuleResult)
    quoted = f'"{ability.source_clause}"'
    if (
        len(creators) != 1
        or not result.result_id
        or ability.created_by.role != 'action'
        or ability.created_by.via
        or quoted not in lines[ability.line - 1]
        or not any(
            isinstance(e, ev.DamageResult)
            and isinstance(e.source, p.Ref)
            and e.source.origin == result.result_id
            and not e.source.via
            and e.source.role is None
            for e in ability.effects
        )
    ):
        raise ValueError('A command-zone trigger must identify its own quoted source')
    return creator.branch, result.result_id
