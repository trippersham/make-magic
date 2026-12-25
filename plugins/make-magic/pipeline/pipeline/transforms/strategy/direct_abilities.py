"""Bind a typed selection and its consequences directly to graph ports.

A spell can move a permanent and refer to its last controller. That player
and the object's power come from the same selection (CR 608.2b, 608.2h).
A reference to the move names the same object. It does not impose a new
requirement that the move succeeded.
"""

from collections import Counter
from dataclasses import dataclass, replace

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy import ability_participants as p
from pipeline.transforms.strategy.ability_resolution import participant, route_scope, selector
from pipeline.transforms.strategy.branch_coverage import review_outputs
from pipeline.transforms.strategy.card_rules import Endpoint
from pipeline.transforms.strategy.casting_costs import casting_scope
from pipeline.transforms.strategy.contingent_payments import cites_quantity, verify_link
from pipeline.transforms.strategy.corpus_rules import _printed
from pipeline.transforms.strategy.event_evidence import Ability


@dataclass(frozen=True)
class DirectEdges:
    """Card-local graph edges. Binding a deck position never reinterprets the declaration."""

    edges: tuple[Ability, ...]
    unsupported: tuple[int, ...]

    def at(self, position: int) -> tuple[Ability, ...]:
        return tuple(replace(edge, position=position, action_id=(position, 1)) for edge in self.edges)

    def validate_source(self, lines: list[str], events: set[str]) -> None:
        for edge in self.edges:
            if lines != [edge.evidence] or not edge.output or edge.output.event not in events:
                raise ValueError('Unverified direct Event or source citation')


def _plain(effect: ev.Outcome) -> bool:
    """Never detach a result from its price, mode, condition or other prerequisite."""
    return effect.line in (None, 1) and not (
        effect.mode
        or effect.payment
        or effect.guards
        or effect.after
        or effect.check
        or effect.requires
        or effect.conditions
    )


def _identifies(ref: object, names: set[str], *, via: str | None = None) -> bool:
    return (
        isinstance(ref, p.Ref)
        and isinstance(ref.origin, str)
        and ref.origin in names
        and ref.role in (None, 'subject')
        and ref.via == via
    )


def _unpaid(spell: ac.SpellAbility, index: int, line: str) -> bool:
    """A missing printed payment blocks exactly the effects that depend on it."""
    try:
        verify_link(spell, index, line)
    except ValueError:
        return False
    return True


def _controller_result(effect: ev.Effect) -> bool:
    return (
        isinstance(effect, ev.CountedResult)
        and isinstance(effect.subject, p.Ref)
        and effect.subject.via == 'controller-before-move'
    )


def _player(effect: ev.CountedResult, names: set[str], body: str) -> Endpoint | None:
    """A fixed independent result cannot prove a second result about the selected object."""
    linked = _controller_result(effect)
    if linked:
        if not _identifies(effect.subject, names, via='controller-before-move'):
            return None
    elif not _identifies(effect.subject, {'you'}) or not isinstance(effect.quantity, int):
        return None
    if isinstance(effect.quantity, ev.PowerOf) and not _identifies(effect.quantity.power_of, names):
        return None
    if not cites_quantity(effect, body, third_person=linked):
        return None
    return Endpoint(event=effect.event, subject='player', actor='either' if linked else 'you', fragment='')


def direct_edges(doc: ac.Extraction, name: str, oracle_id: str, lines: list[str]) -> DirectEdges | None:
    """Handle a single required battlefield selection and a controller-dependent player result.

    Other declaration shapes still need the shared instruction compiler. Once
    this shape is recognized, a broken reference can only withhold evidence.
    """
    if len(doc.abilities) != 1 or len(lines) != 1 or doc.keywords or doc.tokens or doc.ignored or doc.unsupported:
        return None
    spell = doc.abilities[0]
    if not isinstance(spell, ac.SpellAbility) or len(spell.targets) != 1 or len(spell.effects) < 2:
        return None
    slot = spell.targets[0]
    move, *results = spell.effects
    if not (
        isinstance(slot, p.ObjectSelection)
        and slot.zone == 'battlefield'
        and slot.minimum == slot.maximum == 1
        and not slot.distinct_from
        and not slot.mode
        and isinstance(move, ev.ObjectResult)
        and move.event == 'card-exiled'
        and all(isinstance(e, ev.CountedResult) for e in results)
        and any(_controller_result(e) for e in results)
        and all(_plain(effect) for effect in spell.effects)
    ):
        return None
    if (
        spell.line != 1
        or spell.occurrence != 1
        or spell.source_clause
        or spell.additional
        or spell.payments
        or spell.conditions
        or spell.requires
        or spell.choices
        or spell.moves_library
        or casting_scope(lines)
        or ' | ' in lines[0]
    ):
        return None

    body = _printed(lines[0]).partition('"')[0].casefold()
    if 'target' not in body:
        raise ValueError('Target details need a printed selection')
    scope = route_scope({}, spell.kind, None)
    if slot.id in scope.names:
        return DirectEdges((), (1,))
    selected = replace(participant(slot), selection=True)
    scope.put(slot.id, [selected])
    ids = Counter(e.result_id for e in spell.effects if e.result_id)

    def admitted(index: int) -> bool:
        label = spell.effects[index].result_id
        return (not label or (ids[label] == 1 and label not in scope.names)) and _unpaid(spell, index, lines[0])

    root = Ability(
        name,
        0,
        1,
        'selection',
        lines[0],
        oracle_id,
        output=selector(selected),
        declaration=spell,
        action_id=(0, 1),
        kind='spell',
        targets=True,
        single_target=True,
        is_mana_ability=False,
        selection_id=slot.id,
        route_index=0,
    )
    edges = [root]
    names = {slot.id}
    if not admitted(0) or not _identifies(move.subject, names):
        return DirectEdges(tuple(edges), (1,))
    # The targeting receipt has already translated the controller restriction
    # from the caster's perspective. The move uses that exact assignment.
    fields = selected.transferred(move.event)
    fields['actor'] = 'either'
    moved = Endpoint(event=move.event, **fields)
    selected_result = replace(root, selection_id=None, from_results=(root.branch,))
    edges.append(replace(selected_result, branch='move', output=moved, result_index=0))
    if move.result_id:
        names.add(move.result_id)

    for i, effect in enumerate(results, start=1):
        if not isinstance(effect, ev.CountedResult) or not admitted(i):
            continue
        player = _player(effect, names, body)
        if player is None:
            continue
        edges.append(
            replace(
                selected_result if _controller_result(effect) else replace(root, selection_id=None),
                branch=f'result-{i}',
                output=player,
                result_index=i,
                quantity=effect.quantity if isinstance(effect.quantity, int) else None,
            )
        )
    partial, _ = review_outputs(body, {e.output.event for e in edges if e.output})
    return DirectEdges(tuple(edges), (1,) if len(edges) != len(spell.effects) + 1 or partial else ())
