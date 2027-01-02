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

from pydantic import BaseModel, ValidationError

from pipeline.transforms.strategy.ability_contract import Ability as Declaration
from pipeline.transforms.strategy.ability_contract import Selecting, SpellAbility
from pipeline.transforms.strategy.ability_events import (
    ControlledReturnToPlay,
    PendingReplacement,
    Prevent,
    ReplacementResult,
    ResponseOnly,
    RuleResult,
    ShuffleInto,
    Substitute,
    _OutcomeFields,
    is_population,
    is_selected_value,
)
from pipeline.transforms.strategy.ability_participants import NamedSlot, Ref
from pipeline.transforms.strategy.ability_selection import count_references
from pipeline.transforms.strategy.card_rules import PaymentBindings
from pipeline.transforms.strategy.conditional_edges import ConditionalGraph, Path
from pipeline.transforms.strategy.direct_tokens import DirectSpec
from pipeline.transforms.strategy.event_evidence import Ability, ability_key, after_parent
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.participant_assignments import named_participant
from pipeline.transforms.strategy.provision_copies import CopyTargets
from pipeline.transforms.strategy.provision_exchange import ExchangeControl, ExchangeLife
from pipeline.transforms.strategy.provision_move import CounterMove
from pipeline.transforms.strategy.result_references import ReferenceLabels
from pipeline.transforms.strategy.token_derivation import template_condition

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
        if isinstance(result, ev.EntryResult) and isinstance(result.tapped, ev.TappedWhen):
            terms = (result.tapped.condition,)
        slot = population_slot(edge.declaration, size)
        terms += (slot.eligible, slot.count, slot.mode)
    return terms


def _domains(result: _OutcomeFields) -> dict[str, object]:
    """Number each kind of prerequisite within its own domain in the saved proof format."""
    return {'requires': result.requires, 'after': result.after, 'check': result.check}


def _operands(value: BaseModel) -> Iterable[tuple[str, object]]:
    """Keep participant roles independent of unrelated entries in a mixed requirement list."""
    for field in type(value).model_fields:
        if isinstance(value, _OutcomeFields) and field == 'requirements':
            yield from _domains(value).items()
        elif isinstance(value, RuleResult) and field not in RuleResult.model_fields:
            # Keep the role local to the rule across authoring envelopes.
            yield 'provision', value.rule
        elif CANONICAL and isinstance(value, ResponseOnly) and field == 'response':
            # Affected stack action and replacement target are stable roles
            # even when declared together in a single response variant.
            yield 'action', value.action
            yield 'replacement', value.replacement
        else:
            yield field, getattr(value, field)


def participant_uses(value: object) -> Iterable[tuple[str, str]]:
    """Trace selection operands through typed roles, including nested measures and controllers."""
    if isinstance(value, Ref):
        for name in [value.origin] if isinstance(value.origin, str) else value.origin:
            yield (value.via or '', name)
    elif is_population(value) or is_selected_value(value):
        yield (value.property, value.origin)
    elif isinstance(value, BaseModel):
        # These operands name selections directly. Other ResultName fields
        # may refer to a price, result, or token in a separate scope.
        if isinstance(value, ExchangeControl):
            yield ('left', value.left)
            yield ('right', value.right)
            if value.retarget:
                yield ('retarget', value.retarget)
        elif isinstance(value, ExchangeLife):
            yield ('players', value.players)
        elif isinstance(value, CounterMove):
            if value.donor != 'self':
                yield ('donor', value.donor)
            if value.recipient != 'self':
                yield ('recipient', value.recipient)
        elif isinstance(value, CopyTargets) and isinstance(value.targets, list):
            for name in value.targets:
                yield ('targets', name)
        elif isinstance(value, ShuffleInto):
            for name in value.groups:
                yield ('groups', name)
        for field, operand in _operands(value):
            for role, name in participant_uses(operand):
                yield (f'{field}/{role}', name)
    elif isinstance(value, list):
        # The same role in two alternatives can bind different suppliers.
        # Retain the operand path within the consumer, never the order of its suppliers.
        for index, item in enumerate(value):
            for role, name in participant_uses(item):
                yield (f'{index}/{role}', name)


def payment_labels(action: Declaration, *, terms: bool = False) -> ReferenceLabels:
    """Only this action supplies prices. Keep collisions with offered results literal.

    Repair also compares rejected declarations, where no edge carries the cost.
    """
    prices = list(action.payments)
    if isinstance(action, SpellAbility) and action.additional:
        prices.append(action.additional)
    counts = Counter(price.id for price in prices)
    counts.update(e.result_id for e in action.effects if e.result_id and e.optional is True)
    names = {}
    for i, price in enumerate(prices):
        if counts[price.id] == 1:
            role = f'@payment/{i}' if i < len(action.payments) else '@additional'
            names[price.id] = role + '/' + price.model_dump_json(exclude={'id'}) if terms else role
    return ReferenceLabels(names)


def slot_proof(binding: NamedSlot, labels: ReferenceLabels, payments: ReferenceLabels) -> dict:
    """A payment count reads a price even when the slot has the same spelling."""
    proof = binding.model_dump(mode='json', by_alias=True, exclude={'id'}, context=labels)
    if any(bound.origin == 'payment' for bound in count_references(binding)):
        proof['count'] = binding.count.model_dump(mode='json', by_alias=True, context=payments)
    return proof


def _slot_uses(binding: NamedSlot) -> Iterable[tuple[str, str]]:
    """Exclusions and controller constraints can themselves read earlier slots."""
    for name in binding.distinct_from:
        yield 'distinct_from', name
    yield from participant_uses(binding)


def _ranks(keys: dict[str, tuple]) -> dict[str, int]:
    """Give equal evidence equal ranks without comparing local names."""
    order = {key: i for i, key in enumerate(sorted(set(keys.values())))}
    return {name: order[key] for name, key in keys.items()}


def _selection_ranks(
    slots: dict[str, NamedSlot],
    suppliers: dict[str, list[tuple[str, str]]],
    names: dict[str, str],
    payments: ReferenceLabels,
) -> dict[str, int]:
    """Split ties by both the operands a choice reads and the roles it supplies."""

    def refine(ranks: dict[str, int]) -> dict[str, int]:
        # Keeping the prior rank first means every change splits a class.
        while True:
            roles: dict[str, list[tuple[int, str, int]]] = defaultdict(list)
            for consumer, uses in suppliers.items():
                for index, (role, supplier) in enumerate(uses):
                    roles[supplier].append((ranks[consumer], role, index))
            refined = _ranks(
                {
                    name: (ranks[name], tuple(ranks[s] for _, s in uses), tuple(sorted(roles[name])))
                    for name, uses in suppliers.items()
                }
            )
            if refined == ranks:
                return ranks
            ranks = refined

    def bindings(ranks: dict[str, int]) -> list[tuple[int, tuple[int, ...]]]:
        return sorted((ranks[name], tuple(ranks[s] for _, s in uses)) for name, uses in suppliers.items())

    anonymous = ReferenceLabels(dict.fromkeys(slots, '@selection') | names)
    keys = {name: (names.get(name) or _key(slot_proof(slot, anonymous, payments)),) for name, slot in slots.items()}
    ranks = refine(_ranks(keys))
    while True:
        # Symmetric consumers can still tie. Name one consumer and its ordered
        # suppliers together. Compare one refinement per candidate because
        # identical roles can hide different patterns of shared suppliers.
        counts = Counter(ranks.values())
        tied = {ranks[n] for n, uses in suppliers.items() if any(counts[ranks[s]] > 1 for _, s in uses)}
        if not tied:
            return ranks
        group = min(tied)
        candidates = (
            refine(_ranks({n: (rank, n != anchor) for n, rank in ranks.items()}))
            for anchor in slots
            if ranks[anchor] == group
        )
        ranks = min(candidates, key=bindings)


def selection_labels(edge: Ability | Declaration) -> dict[str, str]:
    """Label one live mode or the complete declaration, without reordering either."""
    action = edge.declaration if isinstance(edge, Ability) else edge
    if not isinstance(action, Selecting) or not action.targets:
        return {}
    try:
        slots = {
            s.id: named_participant(s)
            for s in action.targets
            if not isinstance(edge, Ability) or s.mode in (None, edge.mode)
        }
    except ValidationError:
        # A rejected archive can have bounds that no named choice can express.
        # Compare the literal declaration. A live binding must always convert.
        if isinstance(edge, Ability):
            raise
        return {}
    if not isinstance(edge, Ability) and len(slots) != len(action.targets):
        # A rejected declaration can repeat a name. Keep its evidence literal.
        return {}
    used = dict.fromkeys(name for _, name in participant_uses(action.effects) if name in slots)
    names = {name: f'@selection/{i}' for i, name in enumerate(used)}

    # Only earlier choices can supply another selection. Never sort a rejected
    # forward reference into the same declaration as a valid binding.
    suppliers: dict[str, list[tuple[str, str]]] = {}
    levels: dict[str, int] = {}
    groups: dict[int, list[str]] = defaultdict(list)
    for name, binding in slots.items():
        uses = [(role, other) for role, other in _slot_uses(binding) if other in slots]
        if any(other not in levels for _, other in uses):
            return {key: key for key in slots}
        suppliers[name] = uses
        levels[name] = 1 + max((levels[other] for _, other in uses), default=0)
        groups[levels[name]].append(name)
    if len(names) == len(slots):
        return names

    payments = payment_labels(action)
    ranks = _selection_ranks(slots, suppliers, names, payments)
    labels = ReferenceLabels(names)

    def order(name: str) -> tuple:
        return _key(slot_proof(slots[name], labels, payments)), ranks[name]

    for level in sorted(groups):
        for name in sorted((n for n in groups[level] if n not in names), key=order):
            names[name] = f'@selection/{len(names)}'
    return names


def participant_labels(edge: Ability) -> ReferenceLabels:
    """Labels for the typed names visible to this action and mode."""
    names: dict[str, str] = {}
    if declaration := edge.declaration:
        for i, result in enumerate(declaration.effects):
            if result.result_id:
                names[result.result_id] = f'@result/{i}'
        names.update(selection_labels(edge))
    return ReferenceLabels(names)


def _selections(edge: Ability, labels: ReferenceLabels) -> dict:
    """Keep each operand's bounds and exclusions off independent sibling results."""
    action = edge.declaration
    if not isinstance(action, Selecting) or not action.targets:
        return {}
    slots = {s.id: s for s in action.targets if s.mode in (None, edge.mode)}
    uses = [(role, name) for role, name in participant_uses(edge.printed_result) if name in slots]
    if edge.selection_id is not None and edge.selection_id in slots:
        uses.append(('selection', edge.selection_id))
    required = {name for _, name in uses}
    # A provision can bind names directly without an intervening Ref.
    if isinstance(edge.printed_result, RuleResult):
        required.update(slots)
    payments = payment_labels(action)
    evidence, others = {}, {}
    for name, slot in reversed(slots.items()):
        binding = named_participant(slot)
        if name in required:
            required.update(supplier for _, supplier in _slot_uses(binding))
        # An unconsumed choice still constrains its action. Check selections
        # used by a sibling only on that sibling, where their role is known.
        group = evidence if name in required else others
        group[labels.names[name]] = slot_proof(binding, labels, payments)
    return {'uses': [[role, labels.names[name]] for role, name in uses], 'slots': evidence, 'others': others}


def _guard_labels(endpoint: dict | None, labels: ReferenceLabels) -> None:
    """Compiled guard names belong to the selecting action, including on a traversed port."""

    def normalize(guard: dict) -> None:
        if name := guard.get('selection'):
            guard['selection'] = labels.names.get(name, name)
        for branch in guard.get('any_of', ()):
            for term in branch:
                normalize(term)

    if endpoint:
        for guard in endpoint.get('guards', ()):
            normalize(guard)


def _provision(edge: Ability, result: RuleResult, abilities: tuple[Ability, ...], row: dict) -> None:
    """Resolve foreign names before discarding declarations. The supplying edge carries the proof."""
    from pipeline.transforms.strategy.linked_exile import binding_of, library_source
    from pipeline.transforms.strategy.provision_foundry import (
        LinkedPaidExileOffer,
        PaidSpellResolutionExile,
        has_producer,
    )
    from pipeline.transforms.strategy.provision_prices import AlternativeManaPayment

    rule = row['provision']
    if isinstance(result.rule, AlternativeManaPayment) and edge.declaration:
        name = result.rule.payment
        rule['payment'] = payment_labels(edge.declaration).names.get(name, name)
        return
    if isinstance(result.rule, PaidSpellResolutionExile):
        # Group names belong to the producer, even if one shadows a local
        # mana result. Preserve shared definitions through group alignment.
        row['exile_group'] = result.rule.exile_group
        del rule['exile_group']
        return

    peers = (
        source
        for source in abilities
        if source.position == edge.position
        and source.oracle_id == edge.oracle_id
        and source.object_id == edge.object_id
        and source.granted_by == edge.granted_by
        and source.declaration is not edge.declaration
    )
    if link := binding_of(result):
        binding = rule['consequence']['binding']
        sources = [
            source
            for source in peers
            if source.output and source.output.event == 'card-exiled' and library_source(link.library, edge, source)
        ]
        if len(sources) != 1:
            # The independent payment route can survive a missing library.
            # Keep that citation literal, even if it shadows a local price.
            binding['library'] = link.library.model_dump()
            return
        del binding['library']
    elif isinstance(offer := result.rule, LinkedPaidExileOffer):
        sources = [source for source in peers if has_producer(offer, [source])]
        if len(sources) != 1:
            rule['producer']['from'] = offer.producer.origin
            rule['exile_group'] = offer.exile_group
            return
        row['exile_group'] = offer.exile_group
        del rule['producer']['from'], rule['exile_group']
    else:
        return
    row['provision_source'] = list(sources[0].key)


def _embedded_fields(value: BaseModel) -> dict[str, object]:
    """Follow the typed path to a pending result so it keeps its own prerequisite scope."""
    if isinstance(value, ReplacementResult):
        return {**_domains(value), 'replace': value.replace}
    if isinstance(value, _OutcomeFields):
        return _domains(value)
    if isinstance(value, PendingReplacement):
        return {'disposition': value.disposition}
    if isinstance(value, Prevent | Substitute):
        return {'result': value.result}
    return {}


def snapshot(graph: ConditionalGraph) -> dict:
    """Capture just the evidence needed for comparison. Share references across paths."""
    refs: list[dict] = []
    indexes: dict[int, int] = {}

    def encode(value: Any, labels: ReferenceLabels | None = None) -> Any:
        if isinstance(value, Ability):
            if id(value) not in indexes:
                indexes[id(value)] = len(refs)
                # Nested replacement and library declarations share this action's scope.
                labels = participant_labels(value)
                row = {f.name: encode(getattr(value, f.name), labels) for f in fields(value) if f.name != 'declaration'}
                if value.optional is not None:
                    row['optional'] = value.optional
                result = value.printed_result
                if isinstance(result, ControlledReturnToPlay):
                    row['entry_controller'] = result.entry_controller
                if selection := _selections(value, labels):
                    row['selections'] = selection
                    _guard_labels(row['output'], labels)
                if isinstance(result, RuleResult):
                    facts = result.rule.model_dump(mode='json', by_alias=True, exclude_defaults=True, context=labels)
                    # Preserve the stable observation vocabulary across author versions.
                    if 'operation' in facts and 'disposition' in facts:
                        facts['kind'] = 'regulate'
                        facts['consequence'] = facts.pop('disposition')
                    if CANONICAL:
                        from pipeline.transforms.strategy.provision_prices import GenericPriceReduction

                        if isinstance(result.rule, GenericPriceReduction):
                            facts['scope'] = result.rule.scope
                    row['provision'] = facts
                    _provision(value, result, graph.abilities, row)
                if proof := _value_source(value):
                    row['value_source'] = encode(proof)
                refs.append(dict(row, source_id=encode(value.source_id)))
            return indexes[id(value)]
        if isinstance(value, BaseModel):
            if CANONICAL and (embedded := _embedded_fields(value)):
                other = value.model_dump(
                    mode='json',
                    by_alias=True,
                    exclude_defaults=True,
                    context=labels,
                    exclude={'requirements', *embedded},
                )
                return {**other, **{k: encode(v, labels) for k, v in embedded.items()}}
            return value.model_dump(mode='json', by_alias=True, exclude_defaults=True, context=labels)
        if isinstance(value, tuple | list):
            return [encode(v, labels) for v in value]
        if is_dataclass(value) and not isinstance(value, type):
            if isinstance(value, Path):
                endpoints = {'producer': participant_labels(value.source), 'listener': participant_labels(value.target)}
            else:
                endpoints = {}
            row = {f.name: encode(getattr(value, f.name), endpoints.get(f.name, labels)) for f in fields(value)}
            if isinstance(value, Path):
                _guard_labels(row['producer'], participant_labels(value.source))
                _guard_labels(row['listener'], participant_labels(value.target))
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
_LOCAL = {'branch', 'declaration', 'result_index', 'route_index', 'is_mana_ability', 'exile_group'}


class _Index:
    """Resolve local names in the same position, holder and grant scope as the graph."""

    def __init__(self, graph: ConditionalGraph | dict):
        self.data = snapshot(graph) if isinstance(graph, ConditionalGraph) else graph
        self.refs = self.data['refs']
        self.members: dict[tuple[str, str], set[int]] = defaultdict(set)
        self.groups = [self._groups(a) for a in self.refs]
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
        self.bound: dict[tuple, set[str]] = defaultdict(set)
        for i in self.data['abilities']:
            a = self.refs[i]
            if a['output']:
                self.results[self._name(a, a['branch'])] = i
            for field, group in self.groups[i].items():
                self.members[field, group].add(i)
            if selection := a.get('selections'):
                self.bound[self._scope(i)].update(selection['slots'])
        self.dependencies: dict[int, list[int]] = defaultdict(list)
        self.keys = [self._operation(i, a) for i, a in enumerate(self.refs)]

    @staticmethod
    def _name(a: dict, branch: str) -> str:
        return _key((a['position'], a['holder'], a['granted_by'], branch))

    @staticmethod
    def _groups(a: dict) -> dict[str, str]:
        """Local ordinals identify peers within one traversal, including exclusive alternatives."""
        groups = {field: _key(a[field]) for field in _GROUPS if a[field] is not None}
        # A local route number partitions one action's alternatives. Renumbering
        # it is harmless only if the same operations still belong together.
        if a['action_id'] is not None and a.get('route_index') is not None:
            groups['route'] = _key((a['action_id'], a['route_index']))
        if group := (a.get('replacement') or {}).get('group'):
            groups['replacement'] = _key(group)
        if 'provision_source' not in a and (group := a.get('exile_group')):
            groups['exile_group'] = _key((a['source_id'], group))
        return groups

    def _bind(self, i: int, key: list) -> list:
        """Keep the citation in the row and require its exact supplying edge to align."""
        self.dependencies[i].append(self.by_key.get(_key(key), -1))
        return key[:2]

    def _scope(self, i: int) -> tuple:
        a = self.refs[i]
        return _key(a['source_id']), self.groups[i].get('action_id'), a.get('mode')

    def same_choices(self, i: int, other: _Index, j: int) -> bool:
        """Compare action-wide choices unless both sides check them at a specific consumer."""
        left = self.refs[i].get('selections', {}).get('others', {})
        right = other.refs[j].get('selections', {}).get('others', {})
        if not left and not right:
            return True
        consumed = self.bound[self._scope(i)] & other.bound[other._scope(j)]
        return all(_key(left.get(k)) == _key(right.get(k)) for k in (left.keys() | right.keys()) - consumed)

    def _template_conditions(self, a: dict, conditions: list, start: int = 0) -> list:
        """Only the last condition of a derived copy renders its bound maker's local branch."""
        template = a.get('template')
        if not template or not a.get('conditions'):
            return conditions
        index = self.by_key.get(_key(template))
        if index is None or index not in self.admitted:
            return conditions
        maker = self.refs[index]
        label = template_condition(maker['card'], maker['branch'])
        end = start + len(a['conditions'])
        if a['conditions'][-1] != label or conditions[start:end] != a['conditions']:
            return conditions
        # Keep a distinct condition in place. The template dependency compares
        # the actual maker, including its source, restrictions and payment.
        return [*conditions[: end - 1], {'template': True}, *conditions[end:]]

    def _operation(self, i: int, a: dict) -> str:
        """Retain every bound restriction, replacing local references by their role and arity."""
        row = {k: v for k, v in a.items() if k not in _LOCAL}
        if a.get('template') and a.get('conditions'):
            row['conditions'] = self._template_conditions(a, a['conditions'])
        if (token := row.get('token_card')) and len(token.get('rows', ())) > 1:
            row['token_card'] = dict(token, rows=DirectSpec.comparison_rows(token['rows']))
        if (selection := row.pop('selections', None)) and selection['slots']:
            row['selections'] = {'slots': selection['slots'], 'uses': selection['uses']}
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
        for field in ('replacement', 'payment_component', 'prevention_from', 'printed_number'):
            if row.get(field) is None:
                row.pop(field, None)
        if row.get('linked_face') is False:
            row.pop('linked_face')
        for field in ('next_upkeep_from', 'choice_from'):
            if branch := row.pop(field, None):
                self.dependencies[i].append(self.results.get(self._name(a, branch), -1))
                row[field] = True
        # Controller binding requires an actual selection, regardless of its local name.
        row['selection_id'] = bool(a['selection_id'])
        if row.get('command_source') is None:
            row.pop('command_source', None)
        for field in ('holder', 'granted_by', 'created_by', 'template', 'command_source'):
            if row.get(field) is not None:
                row[field] = self._bind(i, row[field])
        position, holder, grant, *citation = row['source_id']
        row['source_id'] = (position, holder and self._bind(i, holder), grant and self._bind(i, grant), *citation)
        # A granted activation belongs to its recipient, but the issuer can
        # own both groups. Check each owner independently of group membership.
        for field in _GROUPS:
            if row[field] is not None:
                owner = row[field][0]
                row[field] = owner if isinstance(owner, int) else self._bind(i, owner)
        if supplier_key := row.get('provision_source'):
            row['provision_source'] = self._bind(i, supplier_key)
        if group_name := a.get('exile_group'):
            # A saved offer must still name its producer's group. Keep a
            # missing definition distinct from a consistent local rename.
            row['exile_group'] = True
            if supplier_key:
                index = self.by_key.get(_key(supplier_key))
                if index is None or self.refs[index].get('exile_group') != group_name:
                    row['exile_group'] = group_name
        if replacement := row.get('replacement'):
            evidence = row['replacement'] = dict(replacement)
            if source := evidence.get('source'):
                evidence['source'] = self._bind(i, source)
            if group := evidence.get('group'):
                evidence['group'] = self._bind(i, group[0])
        if bracketed := row.pop('bracketed', None):
            row['bracketed'] = [self._bind(i, key) for key in bracketed]
        for key in ('output', 'player_link'):
            if row[key]:
                row[key] = dict(row[key])
        for item, field in (
            (row, 'from_results'),
            (row, 'after'),
            (row, 'trigger_from'),
            (row['output'], 'dealer_from'),
            (row['player_link'], 'selectors'),
            (row['player_link'], 'results'),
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

    def _reference(self, key: list, ids: dict[int, int]) -> int | list:
        """Translate an in-graph key through the same alignment used for proof rows."""
        index = self.by_key.get(_key(key))
        return key if index is None else ids.get(index, -1)

    def _participant(self, value: list | None, ids: dict[int, int]) -> list | None:
        if value and value[0] in ('token', 'linked'):
            return [value[0], self._reference(value[1], ids)]
        return value

    def gaps(self, ids: dict[int, int]) -> Iterable[str]:
        for gap in self.data['source_gaps']:
            if holder := gap.get('holder'):
                gap = dict(gap, holder=self._reference(holder, ids))
            yield _gap_key(gap)

    def assignment(self, i: int, ids: dict[int, int]) -> str:
        """Which printed interaction fired, independent of the proof used to reach it?"""
        path = self.data['paths'][i]

        def citation(index: int):
            source = self.refs[index]
            position, holder, grant, *citation = source['source_id']
            return (
                source['oracle_id'],
                position,
                holder and self._reference(holder, ids),
                grant and self._reference(grant, ids),
                *citation,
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
                self._participant(path['participant'], ids),
                self._participant(path['prior_object'], ids),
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

        for field in ('participant', 'prior_object'):
            result[field] = self._participant(row[field], ids)
        if row['targeting_action'] is not None:
            result['targeting_action'] = self._reference(row['targeting_action'], ids)
        if dealers := row['producer'].get('dealer_from'):
            source = self.refs[row['source']]
            suppliers = (self.results.get(self._name(source, name), -1) for name in dealers)
            result['producer'] = dict(row['producer'], dealer_from=[ids.get(k, -1) for k in suppliers])
        if delayed := row.get('delayed_draw'):
            # A schedule cites both the triggered ability and its creating spell.
            receipt = result['delayed_draw'] = dict(delayed)
            if 'ability' in delayed:
                receipt['ability'] = ids.get(delayed['ability'], -1)
            if upkeep := delayed.get('upkeep'):
                receipt['upkeep'] = dict(upkeep, creator=ids.get(upkeep['creator'], -1))
        # The graph renders the support branch in its explanation. Its bound
        # reference above already identifies that operation across renumbering.
        for field in ('support', 'origin_support'):
            if row[field] is not None:
                support = self.refs[row[field]]
                label = f'Apply {support["card"]} ({support["branch"]}) '
                result['conditions'] = [c.removeprefix(label) for c in result['conditions']]
        # Path.conditions joins the source, each support and its explanation,
        # then any event restrictions and the target. Preserve all other text.
        conditions = result['conditions']
        source = self.refs[row['source']]
        conditions = self._template_conditions(source, conditions)
        offset = len(source.get('conditions', ()))
        for field in ('origin_support', 'support'):
            if row[field] is not None and (field != 'support' or row[field] != row['source']):
                support = self.refs[row[field]]
                conditions = self._template_conditions(support, conditions, offset)
                offset += len(support.get('conditions', ())) + 1
        target = self.refs[row['target']]
        offset = len(conditions) - len(target.get('conditions', ()))
        result['conditions'] = self._template_conditions(target, conditions, offset)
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
        if not old.same_choices(i, new, j):
            return False
        if [pairs.get(k) for k in old.dependencies[i]] != new.dependencies[j]:
            return False
        for field, group in old.groups[i].items():
            if field not in new.groups[j]:
                return False
            peers = old.members[field, group]
            current = new.members[field, new.groups[j][field]]
            # Keep the shared price and exclusive replacement group intact.
            # A separate contingent fee on the same action cannot become a
            # prerequisite for a free result.
            required = peers.intersection(pairs) if field in ('action_id', 'route') else peers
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
    extra = _pair((old.assignment(i, pairs) for i in proof.lost), (new.assignment(j, identity) for j in proof.gained))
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
        _pair(old.gaps(pairs), new.gaps(identity)),
    )
