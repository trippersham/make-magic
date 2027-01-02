"""Bind a cited meld instruction to two moves and one existing entry Event.

CR 603.4 checks the intervening condition again on resolution. CR 400.7 gives
each moved card a new object identity. A name on the battlefield can authorize
exile without establishing either physical component of a meld pair (CR 701.42).
"""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass, replace

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy.ability_provisions import BoundProvision
from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.card_rules import Endpoint
from pipeline.transforms.strategy.cel_predicates import adjust, compare_values, conjunction, disjoint
from pipeline.transforms.strategy.conditional_edges import CompiledGraph, compile_graph
from pipeline.transforms.strategy.event_evidence import Ability
from pipeline.transforms.strategy.instructions import CardRecord
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.provision_meld import Meld
from pipeline.transforms.strategy.typed_guards import _characteristic


@dataclass(frozen=True)
class Pair:
    """Two proposed battlefield objects at a single boundary, with effective characteristics."""

    source: Member
    partner: Member


@dataclass(frozen=True)
class Exile:
    """A receipt for one exact producer, action occurrence and before/after object pair."""

    edge: Ability
    action: str | None
    before: str | None
    after: Member
    succeeded: bool | None


@dataclass(frozen=True)
class MeldFacts:
    """Supplied occurrences, conditional on the owning route and any printed payment."""

    actor: str | None
    action: str | None
    step: str | None
    step_player: str | None
    trigger: Pair | None
    resolution: Pair | None
    source_exile: Exile | None
    partner_exile: Exile | None


@dataclass(frozen=True)
class MeldResolution:
    """Keep successful exiles even when the attempted combination cannot enter."""

    possible: bool | None
    exiles: tuple[bool | None, bool | None]
    graph: CompiledGraph
    entry: Ability | None
    facts: MeldFacts


def _same(a: object, b: object) -> bool | None:
    return compare_values('eq', a, b, strict=True)


def _eligible(graph: CompiledGraph, bound: BoundProvision, pair: Pair | None, actor: str | None) -> bool | None:
    """The named selection uses that boundary's snapshot, independent of printed identity."""
    if pair is None:
        return None
    source, partner = pair.source, pair.partner
    assert isinstance(bound.declaration, ac.Selecting)
    slot = bound.declaration.targets[0]
    chosen = graph.participants(bound.edge, {slot.id: (partner,)}, actor=actor)
    return conjunction(
        (
            source.kind == 'object',
            _same(source.position, bound.position),
            _same(source.zone, 'battlefield'),
            compare_values('ne', source.identity, partner.identity),
            _same(source.owner, actor),
            _same(source.controller, actor),
            _same(partner.owner, actor),
            chosen.possible,
        )
    )


def _moved(move: Exile | None, edge: Ability, action: str | None, member: Member | None) -> bool | None:
    """A same-name occurrence, an alternative action or a later exile supplies no receipt."""
    if move is None:
        return None
    card = move.after
    return conjunction(
        (
            move.edge is edge,
            _same(move.action, action),
            move.succeeded,
            card.kind == 'object',
            _same(move.before, member.identity if member else None),
            _same(card.position, member.position if member else None),
            _same(card.zone, 'exile'),
            compare_values('ne', card.identity, move.before),
            _same(card.owner, member.owner if member else None),
        )
    )


def _links(row: dict) -> list[dict]:
    return [p for p in row.get('all_parts') or () if p.get('component') in ('meld_part', 'meld_result')]


def meld_pair(first: dict, second: dict, catalog: Sequence[dict]) -> tuple[bool | None, dict | None]:
    """Resolve related printing IDs to Oracle IDs and require three agreeing Scryfall rows.

    A representative Oracle row can list a different printing of itself in
    all_parts. Use the row's own link to identify that printing. No effective
    battlefield name or unaffiliated same-name print can supply a component.
    """
    if not first.get('oracle_id') or not second.get('oracle_id'):
        return None, None
    if first['oracle_id'] == second['oracle_id']:
        return False, None
    prints: dict[str, dict] = {}
    for row in catalog:
        if row.get('layout') != 'meld' or not row.get('oracle_id') or not row.get('name'):
            continue
        own = [p.get('id') for p in _links(row) if p.get('name') == row['name']]
        for ident in (row.get('id'), *own):
            if not ident:
                continue
            if ident in prints and prints[ident]['oracle_id'] != row['oracle_id']:
                return False, None
            prints[ident] = row
    for component in (first, second):
        if (known := prints.get(component.get('id', ''))) and known['oracle_id'] != component['oracle_id']:
            return False, None
    pair = {first['oracle_id'], second['oracle_id']}
    face = None
    for row in (first, second, None):
        current = row or face
        if not current or not current.get('layout') or not _links(current):
            return None, None
        if current.get('layout') != 'meld':
            return False, None
        parts = []
        results = []
        for link in _links(current):
            match = prints.get(link.get('id', ''))
            if not match or not link.get('name'):
                return None, None
            if match['name'] != link['name']:
                return False, None
            if link['component'] == 'meld_part':
                parts.append(match['oracle_id'])
            else:
                results.append(match)
        if len(parts) != 2 or len(results) != 1:
            return (False if len(parts) > 2 or len(results) > 1 else None), None
        if set(parts) != pair or results[0]['oracle_id'] in pair:
            return False, None
        if face and face['oracle_id'] != results[0]['oracle_id']:
            return False, None
        face = results[0]
    # CR 202.3. Only the verified physical fronts supply a missing meld value.
    # Keep the catalog row unchanged for other holders and copy effects.
    if face and face.get('cmc') is None:
        left = _characteristic('mana_value', first.get('cmc'))
        right = _characteristic('mana_value', second.get('cmc'))
        if type(left) is int and type(right) is int and left >= 0 and right >= 0:
            face = dict(face, cmc=adjust(left, right))
    return True, face


def _attach(
    graph: CompiledGraph, bound: BoundProvision, face: dict, records: dict[str, CardRecord], events: set[str]
) -> tuple[CompiledGraph, Ability]:
    """Compile the face as an ordinary card. Bind its non-native abilities to this one entry."""
    linked = compile_graph([face], records, events)
    edge = bound.edge
    port = Endpoint(
        event='permanent-enters-battlefield', subject='deck', fragment='', actor='you', origin='exile', token=False
    )
    entry = replace(edge, branch=f'{edge.branch}-meld-entry', output=port, result_index=None, quantity=1)

    def bind(e: Ability) -> Ability:
        return replace(
            e,
            position=entry.position,
            holder=entry.key,
            linked_face=True,
            action_id=(entry.key, e.action_id[1]) if e.action_id else None,
            payment_id=(entry.key, e.payment_id[1]) if e.payment_id else None,
        )

    mapped = {a.key: bind(a) for a in linked.abilities if not a.holder}
    causes = {
        mapped[key].key: mapped[cause.key]
        for key, cause in linked._causes.items()
        if key in mapped and cause.key in mapped
    }
    return replace(
        graph,
        abilities=(*graph.abilities, entry, *mapped.values()),
        payments=(*graph.payments, *(mapped[a.key] for a in linked.payments if a.key in mapped)),
        # Keep the linked price on the same bound edges even if a later view drops its ports.
        _admitted_payments=(
            *graph._admitted_payments,
            *(mapped[a.key] for a in linked._admitted_payments if a.key in mapped),
        ),
        gaps=(*graph.gaps, *(replace(g, position=entry.position, holder=entry.key) for g in linked.gaps)),
        _ordinary=(
            *graph._ordinary,
            (entry, port),
            *((mapped[a.key], p) for a, p in linked._ordinary if a.key in mapped),
        ),
        _causes={**graph._causes, entry.key: edge, **causes},
        _makers={**graph._makers, entry.key: entry},
        _subjects={**graph._subjects, entry.key: linked.cards[0]},
    ), entry


def resolve_meld(
    graph: CompiledGraph,
    bound: BoundProvision,
    facts: MeldFacts,
    *,
    catalog: Sequence[dict],
    records: dict[str, CardRecord],
    events: set[str] | None = None,
) -> MeldResolution:
    """Test supplied evidence. One successful exile alone cannot supply the entry or linked abilities."""
    rule = bound.rule
    if not isinstance(rule, Meld) or not bound.belongs_to(graph):
        raise ValueError('Expected the owning graph and its admitted meld instruction')
    if any(cause is bound.edge for cause in graph._causes.values()):
        raise ValueError('This meld route already supplied a holder. Recheck on the original graph.')
    roles = graph.dependency_roles(bound.edge)
    left, right = roles['source-exile'][0], roles['partner-exile'][0]
    if not left or not right:
        raise ValueError('Meld has lost an exile supplier')
    resolution = facts.resolution
    actor = facts.actor if facts.actor != 'either' else None
    checks = [_eligible(graph, bound, resolution, actor)]
    if rule.condition == 'trigger-and-resolution':
        trigger = facts.trigger
        assert isinstance(bound.declaration, ac.TriggeredAbility)
        schedule = bound.declaration.triggers[0]
        if not isinstance(schedule, ac.Step):
            raise ValueError('An intervening meld requires its declared step')
        checks.extend(
            (
                _same(facts.step, schedule.step),
                _same(facts.step_player, actor),
                _eligible(graph, bound, trigger, actor),
                _same(trigger.source.identity, resolution.source.identity) if trigger and resolution else None,
            )
        )
    eligible = conjunction(checks)
    a, b = facts.source_exile, facts.partner_exile
    first = conjunction((eligible, _moved(a, left, facts.action, resolution.source if resolution else None)))
    second = conjunction((eligible, _moved(b, right, facts.action, resolution.partner if resolution else None)))
    movements = dict(graph._movements)
    movements[left.key] = (first, deepcopy(resolution.source) if first and resolution else None)
    movements[right.key] = (second, deepcopy(resolution.partner) if second and resolution else None)
    graph = replace(graph, _movements=movements)
    checks = [first, second]
    face = None
    if resolution and a and b:
        checks.extend(
            (
                _same(resolution.source.token, False),
                _same(resolution.partner.token, False),
                _same(a.after.token, False),
                _same(b.after.token, False),
                compare_values('ne', a.after.identity, b.after.identity),
                disjoint((a.before, b.before), (a.after.identity, b.after.identity)),
            )
        )
        if conjunction(checks) is not False and resolution.partner.position is not None:
            status, face = meld_pair(graph._cards[bound.position], graph._cards[resolution.partner.position], catalog)
            checks.append(status)
            if face:
                checks.append(rule.clause == f'meld them into {face["name"]}.')
        else:
            checks.append(None)
    possible = conjunction(checks)
    entry = None
    if possible and face:
        graph, entry = _attach(graph, bound, face, records, events if events is not None else set(load_assets().events))
    return MeldResolution(possible, (first, second), graph, entry, facts)
