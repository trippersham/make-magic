"""Compare conditional witnesses on the same ordered roster across two extractions.

An assignment includes its participants, ports, suppliers and price. Local branch
and payment numbers belong to one traversal. A new result can share an existing
payment without becoming an extra prerequisite for every earlier assignment.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict, deque
from collections.abc import Hashable, Iterable
from dataclasses import dataclass, fields, is_dataclass
from typing import Any

from pydantic import BaseModel

from pipeline.transforms.strategy.card_rules import PaymentBindings
from pipeline.transforms.strategy.conditional_edges import ConditionalGraph, Path
from pipeline.transforms.strategy.event_evidence import Ability, ability_key, after_parent

type Pair = tuple[int, int]


@dataclass(frozen=True)
class Delta:
    """Offsets in the named arrays. Each row can participate in at most one pair."""

    matched: tuple[Pair, ...]
    lost: tuple[int, ...]
    gained: tuple[int, ...]


@dataclass(frozen=True)
class Continuity:
    """Keep successful joins, unresolved joins and changes in their evidence separate."""

    assignments: Delta
    paths: Delta
    changed_evidence: tuple[Pair, ...]
    unresolved: Delta
    abilities: Delta
    strengthened: tuple[Pair, ...]
    requirements: Delta
    source_gaps: Delta


def _value_source(edge: Ability) -> tuple:
    """Project symbolic operands without persisting declarations or local slot names."""
    from pipeline.transforms.strategy import ability_events as ev
    from pipeline.transforms.strategy.ability_participants import BoundedCount
    from pipeline.transforms.strategy.ability_selection import collection, population_slot

    result = edge.printed_result
    if not result or not edge.declaration:
        return ()
    if edge.trigger_amount:
        return (edge.trigger_amount,)
    if isinstance(result, ev.CountedResult) and isinstance(result.quantity, BoundedCount):
        return (result.quantity,)
    terms: tuple = ()
    if isinstance(result, ev.StatChangeResult):
        terms = (result.delta.power, result.delta.toughness)
    if size := collection(result):
        slot = population_slot(edge.declaration, size)
        terms += (slot.eligible, slot.count, slot.mode)
    return terms


def snapshot(graph: ConditionalGraph) -> dict:
    """Capture just the evidence needed for comparison. Share references across paths."""
    refs: list[dict] = []
    indexes: dict[int, int] = {}

    def encode(value: Any) -> Any:
        if isinstance(value, Ability):
            if id(value) not in indexes:
                indexes[id(value)] = len(refs)
                row = {f.name: encode(getattr(value, f.name)) for f in fields(value) if f.name != 'declaration'}
                if proof := _value_source(value):
                    row['value_source'] = encode(proof)
                refs.append(dict(row, source_id=encode(value.source_id)))
            return indexes[id(value)]
        if isinstance(value, BaseModel):
            return value.model_dump(mode='json', by_alias=True, exclude_defaults=True)
        if isinstance(value, tuple | list):
            return [encode(v) for v in value]
        if is_dataclass(value) and not isinstance(value, type):
            row = {f.name: encode(getattr(value, f.name)) for f in fields(value)}
            if isinstance(value, Path):
                row.update(participant=encode(value.participant), conditions=encode(value.conditions))
            return row
        return value

    names = ('abilities', 'paths', 'unresolved', 'requirements', 'source_gaps')
    return dict(refs=refs, **{name: encode(getattr(graph, name)) for name in names})


def _key(value: Any) -> str:
    """Distinguish counts from booleans and tolerate reordered JSON objects."""
    return json.dumps(value, sort_keys=True, separators=(',', ':'))


def _gap_key(gap: dict) -> str:
    """A missing holder denotes a printed position. A linked holder is distinct."""
    return _key({'holder': None, **gap})


def _pair(left: Iterable[Hashable], right: Iterable[Hashable]) -> Delta:
    pools: dict[Hashable, deque[int]] = defaultdict(deque)
    for j, key in enumerate(right):
        pools[key].append(j)
    pairs, lost = [], []
    for i, key in enumerate(left):
        if pools[key]:
            pairs.append((i, pools[key].popleft()))
        else:
            lost.append(i)
    return Delta(tuple(pairs), tuple(lost), tuple(sorted(j for pool in pools.values() for j in pool)))


_GROUPS = ('action_id', 'payment_id')
_LOCAL = {'branch', 'declaration', 'result_index', 'route_index', 'is_mana_ability'}


class _Index:
    """Resolve local names in the same position, holder and grant scope as the graph."""

    def __init__(self, graph: ConditionalGraph | dict):
        self.data = snapshot(graph) if isinstance(graph, ConditionalGraph) else graph
        self.refs = self.data['refs']
        self.members: dict[tuple[str, str], set[int]] = defaultdict(set)
        self.admitted = set(self.data['abilities'])
        self.results = {}
        # A holder can itself create another token. Rebuild its exact graph key
        # from the saved fields, including the tuple that JSON encoded as a list.
        self.by_key = {
            _key(ability_key(a['position'], a['line'], a['branch'], tuple(a['holder']) if a['holder'] else None)): i
            for i, a in enumerate(self.refs)
        }
        self.gates: dict[int, list[dict]] = defaultdict(list)
        for gate in self.data['requirements']:
            self.gates[gate['target']].append(gate)
        for i in self.data['abilities']:
            a = self.refs[i]
            if a['output']:
                self.results[self._name(a, a['branch'])] = i
            for field in _GROUPS:
                if a[field] is not None:
                    self.members[field, _key(a[field])].add(i)
        self.dependencies: dict[int, list[int]] = defaultdict(list)
        self.keys = [self._operation(i, a) for i, a in enumerate(self.refs)]

    @staticmethod
    def _name(a: dict, branch: str) -> str:
        return _key((a['position'], a['holder'], a['granted_by'], branch))

    def _operation(self, i: int, a: dict) -> str:
        """Retain every bound restriction, replacing local references by their role and arity."""
        row = {k: v for k, v in a.items() if k not in _LOCAL}
        # Native ports have no printed line or output. Their branch is
        # the Event name itself, not a local instruction ordinal. Otherwise
        # a newly observed attack can take the place of a creature's entry.
        if a['line'] == 0 and not a['trigger'] and not a['output']:
            row['native_event'] = a['branch']
        # Pre-receipt snapshots omit this field. The executable selectors
        # remain on the port. Preserve non-default bindings as extra proof.
        if tuple(row.get('payment_evidence') or ()) in ((), PaymentBindings()):
            row.pop('payment_evidence', None)
        # Absent and empty restrictions are the same proof. A new predicate
        # changes the proof even if the printed interaction stays possible.
        for field in ('after_filters', 'restrictions'):
            if not row.get(field):
                row.pop(field, None)
        # Historical snapshots predate replacement edges. A missing edge
        # equals the explicit absence of one. Keep every actual constraint.
        for field in ('replacement', 'payment_component', 'prevention_from'):
            if row.get(field) is None:
                row.pop(field, None)
        if row.get('linked_face') is False:
            row.pop('linked_face')
        # A scheduled action cites a real creator. Compare that supplier
        # across snapshots even when local branch labels have changed.
        if creator := row.pop('next_upkeep_from', None):
            self.dependencies[i].append(self.results.get(self._name(a, creator), -1))
            row['next_upkeep_from'] = True
        # Controller binding requires an actual selection, regardless of its local name.
        row['selection_id'] = bool(a['selection_id'])
        # A token's source, grant and payment owner can all name the same local
        # maker. Bind that reference once, retaining its position and citation.
        if row.get('command_source') is None:
            row.pop('command_source', None)
        for field in ('holder', 'granted_by', 'created_by', 'template', 'command_source'):
            if row.get(field) is not None:
                self.dependencies[i].append(self.by_key.get(_key(row[field]), -1))
                row[field] = row[field][:2]
        position, holder, grant, *citation = row['source_id']
        row['source_id'] = (position, holder and holder[:2], grant and grant[:2], *citation)
        for field in _GROUPS:
            if row[field] is not None:
                owner = row[field][0]
                row[field] = row['holder'] if owner == a['holder'] else owner
        for key in ('output', 'player_link'):
            if row[key]:
                row[key] = dict(row[key])
        for item, field in (
            (row, 'from_results'),
            (row, 'after'),
            (row, 'trigger_from'),
            (row['output'], 'dealer_from'),
            (row['player_link'], 'selectors'),
        ):
            if item and item.get(field):
                for name in item[field]:
                    parent = (
                        after_parent(a['position'], name, a['granted_by'], a.get('command_source'))
                        if field == 'after'
                        else None
                    )
                    supplier = self.by_key.get(_key(parent)) if parent else self.results.get(self._name(a, name))
                    self.dependencies[i].append(supplier if supplier is not None else -1)
                item[field] = len(item[field])
        return _key(row)

    def signature(self, i: int) -> tuple:
        """Distinguish same-port siblings that depend on different suppliers."""
        return i in self.admitted, self.keys[i], tuple(self.keys[k] if k >= 0 else None for k in self.dependencies[i])

    def assignment(self, i: int) -> str:
        """Which printed interaction fired, independent of the proof used to reach it?"""
        path = self.data['paths'][i]

        def citation(index: int):
            source = self.refs[index]
            return (
                source['oracle_id'],
                source['source_id'],
                source['line'],
                source['mode'],
                source['roll_range'],
                source['property_name'],
                (source['trigger'] or {}).get('event'),
                (source['output'] or {}).get('event'),
            )

        return _key(
            (
                citation(path['source']),
                path['event'],
                citation(path['target']),
                path['participant'],
                path['prior_object'],
                path['linked'],
                path['inherited'],
                path['player_role'],
                path['targeting'],
                path['result_binds_input'],
            )
        )

    def path(self, row: dict, ids: dict[int, int]) -> str:
        """Compare every participant, including prior objects and attachment routes."""
        result = dict(row)
        for context in ('trigger_observation', 'resolution', 'delayed_draw'):
            if result.get(context) is None:
                result.pop(context, None)
        for name in ('source', 'target', 'support', 'origin_support'):
            if row[name] is not None:
                result[name] = ids.get(row[name], -1)
        result['attachment_routes'] = [ids.get(i, -1) for i in row['attachment_routes']]

        def reference(key: list):
            index = self.by_key.get(_key(key))
            return key if index is None else ids.get(index, -1)

        for field in ('participant', 'prior_object'):
            if row[field] and row[field][0] == 'token':
                result[field] = ('token', reference(row[field][1]))
        if row['targeting_action'] is not None:
            result['targeting_action'] = reference(row['targeting_action'])
        # The graph renders the support branch in its explanation. Its bound
        # reference above already identifies that operation across renumbering.
        for field in ('support', 'origin_support'):
            if row[field] is not None:
                support = self.refs[row[field]]
                label = f'Apply {support["card"]} ({support["branch"]}) '
                result['conditions'] = [c.removeprefix(label) for c in result['conditions']]
        return _key(result)

    def proofs(self, i: int, ids: dict[int, int]) -> Counter:
        """Each earlier gate and each positive supplier must survive. Extra suppliers are allowed."""
        proofs = Counter()
        for gate in self.gates[i]:
            key = _key(gate['requirement'])
            proofs[key, None] += 1
            proofs.update((key, self.path(p, ids)) for p in gate['witnesses'])
        return proofs

    def evidence(self, ids: dict[int, int]) -> Iterable[tuple]:
        """A change in either kind of gate evidence remains visible even when a join survives."""
        for gate in self.data['requirements']:
            yield (
                ids.get(gate['target'], -1),
                _key(gate['requirement']),
                tuple(sorted(self.path(p, ids) for p in gate['witnesses'])),
                tuple(sorted(self.path(p, ids) for p in gate['unresolved'])),
            )


def _align(old: _Index, new: _Index, identity: dict[int, int]) -> dict[int, int]:
    """Pair exact facts first, reserving known classifications for their earlier witnesses."""

    def facts(index: _Index):
        return [(index.signature(i), a['is_mana_ability']) for i, a in enumerate(index.refs)]

    left, right = facts(old), facts(new)
    exact = _pair(left, right)
    pairs = dict(exact.matched)
    unknown = [i for i in exact.lost if left[i][1] is None]
    learned = _pair((left[i][0] for i in unknown), (right[j][0] for j in exact.gained))
    pairs.update((unknown[i], exact.gained[j]) for i, j in learned.matched)

    previous = {j: i for i, j in pairs.items()}

    def preserved(i: int, j: int) -> bool:
        if [pairs.get(k) for k in old.dependencies[i]] != new.dependencies[j]:
            return False
        for field in _GROUPS:
            group = old.refs[i][field]
            if group is not None:
                peers = old.members[field, _key(group)]
                current = new.members[field, _key(new.refs[j][field])]
                # Keep every member of the shared price. For action membership,
                # check surviving peers only. A separate contingent fee on the
                # same action cannot become a prerequisite for a free result.
                required = peers if field == 'payment_id' else peers.intersection(pairs)
                if any(pairs.get(k) not in current for k in required) or any(
                    previous[k] not in peers for k in current if k in previous
                ):
                    return False
        return old.proofs(i, pairs) <= new.proofs(j, identity)

    # Losing a supplier can invalidate its consumers several links away.
    while True:
        retained = {i: j for i, j in pairs.items() if preserved(i, j)}
        if len(retained) == len(pairs):
            return retained
        pairs = retained


def compare_graphs(before: ConditionalGraph | dict, after: ConditionalGraph | dict) -> Continuity:
    """Compare live graphs or saved snapshots with fixed roster positions.

    assignments answers whether the same interaction still appeared. paths
    requires the proof too. Never credit changed_evidence as verified recovery.
    A scoped observation distinguishes an exclusion from missing evidence. Strengthened pairs
    index the abilities arrays and identify newly known mana classifications.
    """
    old, new = _Index(before), _Index(after)
    identity = {j: j for j in range(len(new.refs))}
    pairs = _align(old, new, identity)

    def paths(name: str) -> Delta:
        return _pair((old.path(p, pairs) for p in old.data[name]), (new.path(p, identity) for p in new.data[name]))

    left, right = old.data['abilities'], new.data['abilities']
    abilities = _pair((pairs.get(i) for i in left), right)
    # Match proven paths first. Among the remaining positive rows, disclose
    # retained observations with changed evidence, including weaker prices.
    proof = paths('paths')
    extra = _pair(map(old.assignment, proof.lost), map(new.assignment, proof.gained))
    changed = tuple((proof.lost[i], proof.gained[j]) for i, j in extra.matched)
    return Continuity(
        Delta(
            tuple(sorted(proof.matched + changed)) if changed else proof.matched,
            tuple(proof.lost[i] for i in extra.lost),
            tuple(proof.gained[j] for j in extra.gained),
        ),
        proof,
        changed,
        paths('unresolved'),
        abilities,
        tuple(
            (i, j)
            for i, j in abilities.matched
            if old.refs[left[i]]['is_mana_ability'] is None and new.refs[right[j]]['is_mana_ability'] is not None
        ),
        _pair(old.evidence(pairs), new.evidence(identity)),
        _pair(map(_gap_key, old.data['source_gaps']), map(_gap_key, new.data['source_gaps'])),
    )
