"""Translate verified legacy restrictions for replay. Live authors supply CEL directly."""

import json
import math
import re
from typing import Annotated

from pydantic import BeforeValidator

from pipeline.transforms.strategy.bindings import Guard as CompiledGuard
from pipeline.transforms.strategy.cel_program import HISTORICAL_INPUT, compile_condition
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.typed_guards import domains

_DOMAINS = domains(replay=True)

_FACT = re.compile(r'[a-z][a-z0-9_]*')
_FACT_OPS = {'eq': '==', 'ne': '!=', 'min': '>=', 'max': '<='}
_TYPED_OPS = {'eq': '==', 'ne': '!=', 'lt': '<', 'lte': '<=', 'gt': '>', 'gte': '>='}
_OBJECTS = ('candidate', 'source', 'listener', 'trigger')
_SNAPSHOTS = ('objects', 'resolution')


def _fact(name: object, snapshot: str | None = None, *, replay: bool = False, value: object = None) -> str:
    """Check spelling before interpolation. The CEL checker enforces the closed field set."""
    if not isinstance(name, str) or not _FACT.fullmatch(name):
        raise ValueError('Expected an Event fact name')
    if replay:
        # Historical typed alternatives refer to the *original flat fact*.
        # A string "X" never becomes an announcement, nor a Boolean a count.
        if type(value) is bool and name in ('defending_player', 'excess'):
            return 'history.is_defending' if name == 'defending_player' else 'history.has_excess'
        if name in ('has_counter', 'mana_value') and isinstance(value, str) and not value.startswith('$'):
            return f'history.{name}'
        if f'event.{name}' not in _DOMAINS and f'history.{name}' in _DOMAINS and name != 'mana_value':
            return f'history.{name}'
    if name in ('power', 'mana_value'):
        # A flat claim cannot supply a card characteristic. The archived
        # object selector must establish which snapshot the graph will read.
        if snapshot not in _SNAPSHOTS:
            raise ValueError('A characteristic needs a bound candidate snapshot')
        return f'candidate.{snapshot}.{name}'
    field = f'event.{name}'
    if _DOMAINS.get(field) in (None, 'ability'):
        raise ValueError(f'Unsupported archived fact {name}')
    return field


def _number(value: object) -> str:
    """Never pass an integer through a float while writing CEL source."""
    if type(value) is int:
        return str(value)
    if type(value) is float and math.isfinite(value):
        return str(int(value)) if value.is_integer() else repr(value)
    raise ValueError('Expected a finite numeric operand')


def _comparison(name: str, op: str, value: object, snapshot: str | None = None, *, replay: bool = False) -> str:
    """Each member has its own equality so a missing reference cannot mask a match."""
    if op == 'in':
        # Each alternative needs at least a dotted name and a disjunction
        # node. Bound expansion before joining even when the input repeats.
        if not isinstance(value, list) or not 1 <= len(value) <= 32:
            raise ValueError('Expected 1 to 32 archived alternatives')
        return '(' + ' || '.join(_comparison(name, 'eq', item, snapshot, replay=replay) for item in value) + ')'
    if not isinstance(op, str) or op not in _FACT_OPS:
        raise ValueError('Unknown fact comparison')
    # CEL also orders strings and Booleans. Archived thresholds were numeric only.
    if op in ('min', 'max') and _DOMAINS[name] not in ('int', 'number'):
        raise ValueError('Expected a numeric fact for a threshold')
    if isinstance(value, str) and value.startswith('$'):
        right = _fact(value[1:], snapshot, replay=replay)
    elif op in ('eq', 'ne') and type(value) is bool:
        return name if value == (op == 'eq') else f'!{name}'
    elif op in ('eq', 'ne') and isinstance(value, str):
        if not value.strip() or '\0' in value or value.startswith('\ue000'):
            raise ValueError('Invalid binding literal')
        right = json.dumps(value, ensure_ascii=False)
    else:
        right = _number(value)
    return f'{name} {_FACT_OPS[op]} {right}'


def legacy_condition(bind: dict) -> str | None:
    """Convert the internal fact map at the legacy boundary only."""
    if not isinstance(bind, dict) or len(bind) > 32:
        raise ValueError('Expected a legacy binding map')
    terms = []
    for fact, rule in bind.items():
        if isinstance(rule, dict):
            if len(rule) != 1:
                raise ValueError('Expected one comparison per fact')
            ((op, value),) = rule.items()
        else:
            op, value = 'eq', rule
        terms.append(_comparison(_fact(fact), op, value))
    if not terms:
        return None
    source = ' && '.join(terms)
    compile_condition(source)
    return source


def _operand(ref: object) -> tuple[str, str]:
    """Retain the v28 comparison domain even where two identities use CEL strings."""
    if not isinstance(ref, dict):
        raise ValueError('Expected a typed operand')
    origin, prop = ref.get('from'), ref.get('property')
    if ref.keys() == {'from', 'value'} and origin == 'literal':
        return 'number', _number(ref['value'])
    if ref.keys() == {'from', 'property', 'snapshot'}:
        snapshot = ref['snapshot']
        if origin in _OBJECTS and prop in ('mana_value', 'power') and snapshot in _SNAPSHOTS:
            return 'number', f'{origin}.{snapshot}.{prop}'
    if ref.keys() == {'from', 'property'}:
        if origin in _OBJECTS and prop == 'identity':
            return 'object', f'{origin}.identity'
        if origin in _OBJECTS and prop in ('owner', 'controller', 'controller-before-move'):
            return 'player', f'{origin}.{prop.replace("-", "_")}'
        if origin == 'actor' and prop == 'identity':
            return 'player', 'actor.identity'
        if origin in ('event', 'action') and prop == 'source_ability':
            return 'ability', f'{origin}.source_ability'
    raise ValueError('Unsupported archived operand')


def _typed(rule: dict) -> str:
    left_kind, left = _operand(rule['left'])
    right_kind, right = _operand(rule['right'])
    op = rule['op']
    if left_kind != right_kind or (left_kind != 'number' and op not in ('eq', 'ne')):
        raise ValueError('Incompatible archived operands')
    if not isinstance(op, str) or op not in _TYPED_OPS:
        raise ValueError('Unknown typed comparison')
    return f'{left} {_TYPED_OPS[op]} {right}'


def upgrade_guard(wire: dict, *, replay: bool = False) -> dict:
    """Require the complete archived shape and check the result against the live declaration."""
    from pipeline.transforms.strategy.ability_participants import Guard

    if wire.keys() != {'fragment', 'slot', 'snapshot', 'bind', 'mv_above'}:
        raise ValueError('Expected one complete archived guard')
    rules = wire['bind']
    if not isinstance(rules, list) or len(rules) > 32:
        raise ValueError('Expected a list of archived comparisons')
    slot, snapshot = wire['slot'], wire['snapshot']
    # The old event slot had no card subject. With no fragment or
    # characteristic it only inspected Event facts.
    if replay and slot == 'event' and not wire['fragment'] and wire['mv_above'] is None:
        slot = 'object'
    candidate = snapshot if slot == 'object' else None
    terms = []
    seen = set()
    for rule in rules:
        if isinstance(rule, dict) and rule.keys() == {'left', 'op', 'right'}:
            terms.append(_typed(rule))
        elif isinstance(rule, dict) and rule.keys() == {'fact', 'op', 'value'}:
            name = _fact(rule['fact'], candidate, replay=replay, value=rule['value'])
            if name in seen:
                raise ValueError('Duplicate archived fact')
            seen.add(name)
            terms.append(_comparison(name, rule['op'], rule['value'], candidate, replay=replay))
        else:
            raise ValueError('Incomplete or mixed archived comparison')
    if wire['mv_above'] is not None:
        # A source slot can select an Event producer while source.* reads
        # the checked holder. Only the candidate has the same binding here.
        limit = wire['mv_above']
        if limit != 'counters' and not (replay and limit in ('target_1', 'sacrificed', 'sacrifice')):
            raise ValueError('Unsupported archived mana value comparison')
        terms.append(f'{_fact("mana_value", candidate)} > {_fact(limit, replay=replay)}')
    result = {'fragment': wire['fragment'], 'slot': slot, 'snapshot': snapshot, 'condition': ' && '.join(terms) or None}
    Guard.model_validate(result, context=HISTORICAL_INPUT if replay else None)
    return result


_MINIMUM_FIELDS = {
    'players-lost': 'event.players_lost',
    'unspent-mana': 'event.unspent_mana',
    'charge-counters': 'holder.counters["charge"]' if CANONICAL else 'event.charge_counters',
}


def upgrade_restriction(wire: dict) -> dict | None:
    """Convert only declared thresholds and timing. Leave durations and unrelated records alone."""
    kind = wire.get('kind')
    if not isinstance(kind, str) or (kind not in _MINIMUM_FIELDS and kind != 'sorcery-timing'):
        return None
    if wire.keys() == {'kind', 'clause', 'condition'}:
        return None
    from pipeline.transforms.strategy.ability_events import SORCERY_TIMING, ActionRestriction

    if kind == 'sorcery-timing':
        if wire.keys() != {'kind', 'clause'}:
            raise ValueError('Expected a complete archived timing restriction')
        condition = SORCERY_TIMING
    else:
        minimum = wire.get('minimum')
        if wire.keys() != {'kind', 'clause', 'minimum'} or type(minimum) is not int or minimum < 1:
            raise ValueError('Expected a complete archived restriction with a positive integer minimum')
        condition = f'{_MINIMUM_FIELDS[kind]} >= {minimum}'
    result = {'kind': kind, 'clause': wire['clause'], 'condition': condition}
    ActionRestriction.model_validate(result)
    return result


def archived_node(value: dict) -> dict:
    """Upgrade a pre-contract compiled guard without changing the caller's packet."""
    if 'condition' in value:
        raise ValueError('A guard has exactly one condition')
    value = dict(value)
    source = legacy_condition(value.pop('bind', {}))
    if (limit := value.pop('mv_above', None)) is not None:
        if limit != 'counters' or value.get('slot', 'object') != 'object':
            raise ValueError('Unsupported legacy mana limit')
        test = f'candidate.{value.get("snapshot", "objects")}.mana_value > event.counters'
        source = f'({source}) && {test}' if source else test
    value['condition'] = source
    return value


def archived_instructions(node: object) -> object:
    """Normalize only legacy predicate keys for the isolated instruction replay schema."""
    if isinstance(node, list):
        return [archived_instructions(item) for item in node]
    if isinstance(node, dict):
        if 'bind' in node or 'mv_above' in node:
            node = archived_node(node)
        return {k: archived_instructions(v) for k, v in node.items()}
    return node


def _pre_contract(value: object) -> object:
    if isinstance(value, dict) and ('bind' in value or 'mv_above' in value):
        return archived_node(value)
    return value


# Only the two historical reader columns use this adapter. Both the
# authoring model and the compiled Guard itself reject the previous wire.
StoredGuard = Annotated[CompiledGuard, BeforeValidator(_pre_contract)]
