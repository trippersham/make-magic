"""Compile one bounded, typed CEL guard. Only CEL evaluates the condition.

The compiler sometimes needs proof that an expression *requires* a specific
relationship before it can supply an edge. Inspect the resolved CEL tree for
that proof. A field name, a string match or one successful assignment cannot
establish it.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache, lru_cache
from pathlib import Path
from typing import Annotated, Any

from cel_expr_python import cel
from google.protobuf import (
    any_pb2,
    descriptor_pb2,
    descriptor_pool,
    duration_pb2,
    empty_pb2,
    message_factory,
    struct_pb2,
    timestamp_pb2,
)
from pydantic import AfterValidator, Field, ValidationInfo

from pipeline.transforms.strategy import typed_guards as fields

# Bound both the input to native parsing and the resulting work per card.
# This scalar profile has no loops, dynamic lookups, reflection or callbacks.
_MAX_BYTES = 2048
_MAX_NODES = 128
_RELATIONS = {'_==_', '_!=_', '_<_', '_<=_', '_>_', '_>=_'}
_CALLS = _RELATIONS | {'_&&_', '_||_', '!_', '_?_:_', '@in'}
_IDENTITIES = {'object', 'player', 'ability'}


@cache
def _descriptors() -> Any:
    """Use the upstream cel.expr schema shipped with this package, in a private pool.

    cel.expr.pb contains the unmodified Apache-2.0 syntax and checked descriptors
    (Copyright 2023 Google LLC, see cel.expr.LICENSE). To regenerate from
    cel-expr/cel-spec at 18643d305660e8db1c6f13d6d176c33b5241edda, in proto/ run
    protoc -I. --descriptor_set_out=cel.expr.pb cel/expr/syntax.proto cel/expr/checked.proto
    """
    pool = descriptor_pool.DescriptorPool()
    for dep in (duration_pb2, empty_pb2, struct_pb2, timestamp_pb2):
        pool.AddSerializedFile(dep.DESCRIPTOR.serialized_pb)
    definitions = Path(__file__).with_name('cel.expr.pb').read_bytes()
    for item in descriptor_pb2.FileDescriptorSet.FromString(definitions).file:
        pool.Add(item)
    return pool


def _unpack(expression: cel.Expression, message: str) -> Any:
    packet = any_pb2.Any.FromString(expression.serialize())
    cls: Any = message_factory.GetMessageClass(_descriptors().FindMessageTypeByName('cel.expr.' + message))
    result = cls()
    if not packet.Unpack(result):
        raise RuntimeError('CEL did not return the expected expression descriptor')
    return result


@cache
def _environment(replay: bool = False) -> cel.Env:
    return cel.NewEnv(variables=fields.types(replay=replay))


def _bounded(root: Any) -> None:
    """Check the parsed form before optimization can hide a presence test or macro."""
    pending = [root]
    count = 0
    while pending:
        node = pending.pop()
        count += 1
        if count > _MAX_NODES:
            raise ValueError('CEL condition exceeds the expression size limit')
        match node.WhichOneof('expr_kind'):
            case 'ident_expr':
                pass
            case 'select_expr' if not node.select_expr.test_only:
                pending.append(node.select_expr.operand)
            case 'call_expr' if node.call_expr.function in _CALLS and not node.call_expr.HasField('target'):
                pending.extend(node.call_expr.args)
            case 'list_expr':
                pending.extend(node.list_expr.elements)
            case 'const_expr':
                value = node.const_expr
                if value.WhichOneof('constant_kind') not in (
                    'string_value',
                    'int64_value',
                    'bool_value',
                    'double_value',
                ):
                    raise ValueError('CEL conditions require typed scalar literals')
                if '\x00' in value.string_value or value.string_value.startswith('\ue000'):
                    raise ValueError('CEL strings cannot contain a NUL')
            case _:
                raise ValueError('Use CEL comparisons, membership and Boolean logic on declared fields')


def _validate(node: Any, names: set[str], domains: dict[str, str]) -> str:
    """Refine CEL scalar types for opaque identities, including both arms of a choice."""
    kind = node.WhichOneof('expr_kind')
    if kind == 'ident_expr':
        name = node.ident_expr.name
        if name not in domains:
            raise ValueError(f'Unknown CEL field {name}')
        names.add(name)
        return domains[name]
    if kind == 'const_expr':
        return 'literal'
    if kind == 'list_expr':
        kinds = {n.const_expr.WhichOneof('constant_kind') for n in node.list_expr.elements if n.HasField('const_expr')}
        if len(kinds) > 1:
            raise ValueError('CEL membership cannot mix literal types')
        items = {_validate(n, names, domains) for n in node.list_expr.elements}
        if not items or len(items) != 1:
            raise ValueError('CEL membership needs one nonempty typed list')
        return items.pop()
    if kind != 'call_expr':
        raise ValueError('CEL field must resolve to one declared binding')
    call = node.call_expr
    args = [_validate(n, names, domains) for n in call.args]
    if call.function == '_?_:_':
        if args[1] != args[2] and (_IDENTITIES | {'participant'}).intersection(args[1:]):
            raise ValueError('CEL alternatives must identify the same kind of participant')
        return args[1]
    if call.function in _RELATIONS or call.function == '@in':
        for i, domain in enumerate(args):
            if domain not in fields.CHOICES:
                continue
            if call.function not in {'_==_', '_!=_', '@in'} or args[1 - i] not in (domain, 'literal'):
                raise ValueError(f'Compare {domain} only with another {domain}')
            if args[1 - i] == 'literal':
                other = call.args[1 - i]
                choices = other.list_expr.elements if other.HasField('list_expr') else [other]
                if any(value.const_expr.string_value not in fields.CHOICES[domain] for value in choices):
                    raise ValueError(f'Expected {domain} from {fields.CHOICES[domain]}')
        if 'bool' in args and call.function not in {'_==_', '_!=_', '@in'}:
            raise ValueError('Boolean values cannot be ordered')
        if 'participant' in args and call.function not in {'_==_', '_!=_', '@in'}:
            raise ValueError('Participant identity cannot be ordered')
        if _IDENTITIES.intersection(args) and any(
            n.const_expr.HasField('string_value') and not n.const_expr.string_value.strip() for n in call.args
        ):
            raise ValueError('A participant identity must not be empty')
        identities = _IDENTITIES.intersection(args)
        if identities and (
            call.function not in {'_==_', '_!=_', '@in'}
            or len(identities) != 1
            or (args[0] != args[1] and (not {'participant', 'literal'}.intersection(args) or 'ability' in args))
        ):
            raise ValueError('Compare identities only for equality within the same participant domain')
    return 'bool'


@dataclass(frozen=True)
class FieldRef:
    """A resolved CEL identifier in a compiler proof, distinct from a quoted string."""

    name: str


def _mandatory(node: Any) -> tuple[frozenset[tuple[str, str, object]], bool]:
    """Return only atomic facts required on every successful route.

    The flag distinguishes an exact conjunction from a partial proof. Never
    rewrite or remove a condition on the basis of a partial proof.
    """
    field = node.ident_expr.name
    if field:
        return frozenset({(field, '==', True)}), True
    call = node.call_expr
    op = call.function
    if op in ('_&&_', '_||_', '_?_:_'):
        a, b = map(_mandatory, call.args[-2:])
        if op == '_&&_':
            return a[0] | b[0], a[1] and b[1]
        return a[0] & b[0], False
    if op == '!_' and (name := call.args[0].ident_expr.name):
        return frozenset({(name, '==', False)}), True
    if op in _RELATIONS:
        left, right = call.args
        if not left.ident_expr.name and op in ('_==_', '_!=_'):
            left, right = right, left
        name = left.ident_expr.name
        other = right.ident_expr.name
        if name and other and name != other:
            return frozenset({(name, op.strip('_'), FieldRef(other))}), True
        if name and (which := right.const_expr.WhichOneof('constant_kind')):
            value = getattr(right.const_expr, which)
            if type(value) is bool and op == '_!=_':
                value, op = not value, '_==_'
            return frozenset({(name, op.strip('_'), value)}), True
    return frozenset(), False


def _exact_order(expression: cel.Expression, data: dict[str, Any]) -> tuple[cel.Expression, dict[str, Any]]:
    """Preserve the order of fractional characteristics and wide integers.

    CEL does not mix double and int. For a comparison-only expression, dense
    integer ranks preserve equality and order exactly. Include literal bounds
    from the checked program. Never change the cached program or the evidence.
    """
    if not any(
        type(value) is float or (type(value) is int and not -(2**63) <= value < 2**63) for value in data.values()
    ):
        return expression, data
    checked = _unpack(expression, 'CheckedExpr')
    pending = [checked.expr]
    literals = []
    while pending:
        node = pending.pop()
        if node.const_expr.HasField('int64_value'):
            literals.append(node.const_expr)
        pending.extend(node.call_expr.args)
        pending.extend(node.list_expr.elements)
    numbers = {v for v in data.values() if type(v) in (int, float)}
    numbers.update(n.int64_value for n in literals)
    ranks = {n: i for i, n in enumerate(sorted(numbers))}
    evidence = {k: ranks[v] if type(v) in (int, float) else v for k, v in data.items()}
    if literals:
        for literal in literals:
            literal.int64_value = ranks[literal.int64_value]
        packet = any_pb2.Any()
        packet.Pack(checked)
        expression = _environment().deserialize(packet.SerializeToString())
    return expression, evidence


@dataclass(frozen=True)
class Program:
    """A checked program and the evidence names resolved by CEL for that program."""

    expression: cel.Expression
    names: frozenset[str]
    mandatory: frozenset[tuple[str, str, object]]
    exact: bool

    def requires_same(self, first: str, second: str, *, different: bool = False) -> bool:
        op = '!=' if different else '=='
        return any((a, op, FieldRef(b)) in self.mandatory for a, b in ((first, second), (second, first)))

    def rebind(self, source: str, mapping: dict[str, str]) -> str:
        """Rename only complete qualified identifiers located by the CEL compiler."""
        checked = _unpack(self.expression, 'CheckedExpr')
        changes = []
        for key, ref in checked.reference_map.items():
            if ref.name not in mapping:
                continue
            at = checked.source_info.positions[key] - ref.name.rindex('.')
            if at < 0 or not source.startswith(ref.name, at):
                raise ValueError(f'Use canonical qualified name {ref.name} for this participant')
            changes.append((at, ref.name, mapping[ref.name]))
        if not changes:
            raise ValueError('Cannot rebind an unresolved CEL field')
        for at, old, new in sorted(changes, reverse=True):
            source = source[:at] + new + source[at + len(old) :]
        compile_condition(source, replay=any(n.startswith('history.') for n in self.names))
        return source

    def evaluate(self, context: fields.PredicateContext) -> bool | None:
        data = fields.supply(self.names, context)
        expression, data = _exact_order(self.expression, data)
        result = expression.eval(data=data)
        if result.type() == cel.Type.BOOL:
            return result.plain_value() is True
        # The native evaluator preserves decisive false/true siblings even
        # when another leaf is absent. A native fault is never a missing fact.
        if result.type() == cel.Type.ERROR and any(
            str(result).startswith(f'UNKNOWN: No value with name "{key}" found in Activation')
            for key in self.names.difference(data)
        ):
            return None
        raise ValueError(f'CEL condition evaluation failed: {result}')


@lru_cache(maxsize=1024)
def compile_condition(source: str, *, replay: bool = False) -> Program:
    """Validate every branch, including branches skipped at evaluation time."""
    if not source.strip() or len(source.encode()) > _MAX_BYTES or '\x00' in source:
        raise ValueError('Use one nonempty CEL condition of at most 2048 bytes')
    env = _environment(replay)
    try:
        parsed = env.compile(source, disable_check=True)
        _bounded(_unpack(parsed, 'ParsedExpr').expr)
        expression = env.compile(source)
    except RuntimeError as exc:
        raise ValueError(f'Invalid CEL condition: {exc}') from exc
    if expression.return_type() != cel.Type.BOOL:
        raise ValueError('A CEL condition must return bool')
    root = _unpack(expression, 'CheckedExpr').expr
    names: set[str] = set()
    _validate(root, names, fields.domains(replay=replay))
    if not names:
        raise ValueError('A CEL condition must reference bound evidence')
    claims, exact = _mandatory(root)
    return Program(expression, frozenset(names), claims, exact)


# Explicit Pydantic context for verified packets from before extraction v25.
HISTORICAL_INPUT = object()


def _check(source: str, info: ValidationInfo) -> str:
    compile_condition(source, replay=info.context is HISTORICAL_INPUT)
    return source


Condition = Annotated[str, Field(min_length=1, max_length=_MAX_BYTES), AfterValidator(_check)]
