"""Compile one bounded, typed CEL guard. Only CEL evaluates the condition.

The compiler sometimes needs proof that an expression *requires* a specific
relationship before it can supply an edge. Inspect the resolved CEL tree for
that proof. A field name, a string match or one successful assignment cannot
establish it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from functools import cache, lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal, TypeAliasType, get_args, get_origin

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
from pydantic import AfterValidator, BaseModel, Field, TypeAdapter, ValidationInfo

from pipeline.transforms.strategy import typed_guards as fields
from pipeline.transforms.strategy.counter_evidence import COUNTER_KEYS
from pipeline.transforms.strategy.graph_builder import CANONICAL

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
    variables = fields.types(replay=replay)
    if CANONICAL:
        variables['holder.counters'] = cel.Type.Map(cel.Type.STRING, cel.Type.INT)
    return cel.NewEnv(variables=variables)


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
            case 'call_expr' if CANONICAL and node.call_expr.function == '_[_]':
                target, key = node.call_expr.args
                field = target.select_expr
                if (
                    field.operand.ident_expr.name != 'holder'
                    or field.field != 'counters'
                    or field.test_only
                    or key.const_expr.string_value not in COUNTER_KEYS.values()
                ):
                    raise ValueError('Use a literal holder counter key from ' + ', '.join(COUNTER_KEYS))
                pending.extend(node.call_expr.args)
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


@dataclass(frozen=True)
class _Bindings:
    """Keep the native environment and its semantic refinements together."""

    env: cel.Env
    domains: dict[str, str]
    choices: Mapping[str, fields.ChoiceValues]
    identities: set[str]
    adapters: dict[str, TypeAdapter]


@lru_cache(maxsize=128)
def _scope(model: type[BaseModel]) -> _Bindings:
    """Derive flat operands and strict partial-evidence validators from one model."""
    variables = {}
    domains = {}
    choices = {}
    identities = set()
    adapters = {}
    for name, field in model.model_fields.items():
        if not field.is_required():
            raise ValueError(f'CEL field {name} must be required')
        annotation = field.annotation
        if isinstance(annotation, TypeAliasType):
            annotation = annotation.__value__
        if annotation is bool:
            kind, domain = cel.Type.BOOL, 'bool'
        elif annotation is int:
            if not any(hasattr(m, key) for m in field.metadata for key in ('ge', 'gt', 'le', 'lt')):
                raise ValueError(f'CEL integer {name} needs a bound')
            kind, domain = cel.Type.INT, 'int'
        elif annotation is str:
            extra = field.json_schema_extra
            label = extra.get('domain') if isinstance(extra, dict) else None
            if not isinstance(label, str) or not label.strip():
                raise ValueError(f'CEL identity {name} needs a domain')
            kind, domain = cel.Type.STRING, label
            identities.add(domain)
        elif get_origin(annotation) is list and get_origin(item := get_args(annotation)[0]) is Literal:
            values = get_args(item)
            if not all(type(v) is str for v in values) or not any(
                getattr(m, 'max_length', None) == len(values) for m in field.metadata
            ):
                raise ValueError(f'CEL list {name} requires a finite string domain and its size bound')
            kind, domain = cel.Type.List(cel.Type.STRING), f'membership {name}'
            choices[domain] = values
        elif get_origin(annotation) is Literal and all(type(v) is str for v in get_args(annotation)):
            kind, domain = cel.Type.STRING, f'choice {name}'
            choices[domain] = get_args(annotation)
        else:
            raise ValueError(f'Unsupported CEL field {name}')
        variables[name] = kind
        domains[name] = domain
        adapters[name] = TypeAdapter(field.rebuild_annotation())
    return _Bindings(cel.NewEnv(variables=variables), domains, choices, identities, adapters)


def guard_guidance() -> str:
    """Keep the native byte and parse limits beside the allowed Guard inputs."""
    return (
        f'Boolean CEL up to {_MAX_BYTES} bytes in UTF-8 and {_MAX_NODES} expression nodes. '
        'Use comparisons, membership, Boolean logic or conditionals. Quote strings. '
        'Use null for a filter alone.\n' + fields.guidance()
    )


def scoped_operands(model: type[BaseModel]) -> str:
    """List only names accepted by the same environment that checks this local condition."""
    return ', '.join(_scope(model).domains)


def _alternatives(node: Any) -> list[Any]:
    """Check every possible literal in a scoped comparison, including skipped arms."""
    if node.call_expr.function == '_?_:_':
        return _alternatives(node.call_expr.args[1]) + _alternatives(node.call_expr.args[2])
    if node.HasField('list_expr'):
        return [value for item in node.list_expr.elements for value in _alternatives(item)]
    return [node]


def _validate(node: Any, names: set[str], bindings: _Bindings) -> str:
    """Refine CEL scalar types for opaque identities, including both arms of a choice."""
    kind = node.WhichOneof('expr_kind')
    if kind == 'ident_expr':
        name = node.ident_expr.name
        if CANONICAL and name in COUNTER_KEYS:
            names.add(name)
            return 'int'
        if name not in bindings.domains:
            raise ValueError(f'Unknown CEL field {name}')
        names.add(name)
        return bindings.domains[name]
    if kind == 'const_expr':
        return 'literal'
    if kind == 'list_expr':
        kinds = {n.const_expr.WhichOneof('constant_kind') for n in node.list_expr.elements if n.HasField('const_expr')}
        if len(kinds) > 1:
            raise ValueError('CEL membership cannot mix literal types')
        items = {_validate(n, names, bindings) for n in node.list_expr.elements}
        if not items or len(items) != 1:
            raise ValueError('CEL membership needs one nonempty typed list')
        return items.pop()
    if kind != 'call_expr':
        raise ValueError('CEL field must resolve to one declared binding')
    call = node.call_expr
    args = [_validate(n, names, bindings) for n in call.args]
    if call.function == '_?_:_':
        if args[1] != args[2] and (bindings.identities | {'participant'}).intersection(args[1:]):
            raise ValueError('CEL alternatives must identify the same kind of participant')
        if args[1] != args[2] and any(d in bindings.choices for d in args[1:]):
            raise ValueError('CEL alternatives must use the same choice domain')
        return args[1]
    if call.function in _RELATIONS or call.function == '@in':
        for i, domain in enumerate(args):
            if domain not in bindings.choices:
                continue
            if call.function not in {'_==_', '_!=_', '@in'} or args[1 - i] not in (domain, 'literal'):
                raise ValueError(f'Compare {domain} only with another {domain}')
            if args[1 - i] == 'literal':
                other = call.args[1 - i]
                values = bindings.choices[domain]
                allowed = values() if callable(values) else values
                if any(value.const_expr.string_value not in allowed for value in _alternatives(other)):
                    raise ValueError(f'Expected {domain} from {allowed}')
        if 'bool' in args and call.function not in {'_==_', '_!=_', '@in'}:
            raise ValueError('Boolean values cannot be ordered')
        if 'participant' in args and call.function not in {'_==_', '_!=_', '@in'}:
            raise ValueError('Participant identity cannot be ordered')
        identities = bindings.identities.intersection(args)
        if identities and any(
            n.const_expr.HasField('string_value') and not n.const_expr.string_value.strip()
            for arg in call.args
            for n in (_alternatives(arg) if bindings.adapters else [arg])
        ):
            raise ValueError('A participant identity must not be empty')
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
    if op == '!_':
        operand = call.args[0]
        if name := operand.ident_expr.name:
            return frozenset({(name, '==', False)}), True
        call = operand.call_expr
        op = {'_==_': '_!=_', '_!=_': '_==_'}.get(call.function)
    if op in _RELATIONS or op == '@in':
        left, right = call.args
        if op == '@in':
            # A one-literal list has exactly one successful value. A choice
            # among several values cannot be used as proof of any one of them.
            items = right.list_expr.elements
            if len(items) != 1 or not items[0].HasField('const_expr'):
                return frozenset(), False
            op, right = '_==_', items[0]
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


def _exact_order(
    expression: cel.Expression, data: dict[str, Any], env: cel.Env | None, fractions: tuple[tuple[int, float], ...]
) -> tuple[cel.Expression, dict[str, Any]]:
    """Preserve the order of fractional characteristics and wide integers.

    CEL does not mix double and int. For a comparison-only expression, dense
    integer ranks preserve equality and order exactly. Include literal bounds
    from the checked program. Never change the cached program or the evidence.
    """
    if not fractions and not any(
        type(value) is float or (type(value) is int and not -(2**63) <= value < 2**63) for value in data.values()
    ):
        return expression, data
    checked = _unpack(expression, 'CheckedExpr')
    pending = [checked.expr]
    bounds = dict(fractions)
    literals = []
    while pending:
        node = pending.pop()
        if node.const_expr.HasField('int64_value'):
            literals.append((node.const_expr, bounds.get(node.id, node.const_expr.int64_value)))
        pending.extend(node.call_expr.args)
        pending.extend(node.list_expr.elements)
    numbers = {v for v in data.values() if type(v) in (int, float)}
    numbers.update(value for _, value in literals)
    ranks = {n: i for i, n in enumerate(sorted(numbers))}
    evidence = {k: ranks[v] if type(v) in (int, float) else v for k, v in data.items()}
    if literals:
        for literal, value in literals:
            literal.int64_value = ranks[value]
        packet = any_pb2.Any()
        packet.Pack(checked)
        expression = (env or _environment()).deserialize(packet.SerializeToString())
    return expression, evidence


@dataclass(frozen=True)
class Program:
    """A checked program and the evidence names resolved by CEL for that program."""

    expression: cel.Expression
    names: frozenset[str]
    mandatory: frozenset[tuple[str, str, object]]
    exact: bool
    fractions: tuple[tuple[int, float], ...] = ()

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
            # CEL locates a qualified identifier at its final dot. Its source
            # span can contain whitespace, unlike the resolved reference name.
            dot = checked.source_info.positions[key]
            head, _, tail = ref.name.rpartition('.')
            at = len(source[:dot].rstrip()) - len(head)
            end = len(source) - len(source[dot + 1 :].lstrip()) + len(tail)
            if (
                at < 0
                or source[dot : dot + 1] != '.'
                or source[at:dot].rstrip() != head
                or source[dot + 1 : end].lstrip() != tail
            ):
                raise ValueError(f'Use canonical qualified name {ref.name} for this participant')
            changes.append((at, source[at:end], mapping[ref.name]))
        if not changes:
            raise ValueError('Cannot rebind an unresolved CEL field')
        for at, old, new in sorted(changes, reverse=True):
            source = source[:at] + new + source[at + len(old) :]
        compile_condition(source, replay=any(n.startswith('history.') for n in self.names))
        return source

    def evaluate(self, context: fields.PredicateContext) -> bool | None:
        return self._evaluate(fields.supply(self.names, context))

    def _evaluate(self, data: dict[str, Any], env: cel.Env | None = None) -> bool | None:
        """Evaluate only validated evidence, leaving missing names unbound."""
        expression, data = _exact_order(self.expression, data, env, self.fractions)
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


def _guard_bindings(replay: bool) -> _Bindings:
    return _Bindings(_environment(replay), fields.domains(replay=replay), fields.CHOICES, _IDENTITIES, {})


@lru_cache(maxsize=1024)
def compile_condition(source: str, *, replay: bool = False) -> Program:
    """Validate every branch, including branches skipped at evaluation time."""
    return _compile(source, _guard_bindings(replay))


@lru_cache(maxsize=1024)
def search_condition(source: str) -> Program | None:
    """Project independent conjuncts onto the searching player, leaving the find intact.

    Only split logical AND. A mixed disjunction or conditional still needs
    its original evidence. X can bound a find or independently gate a search.
    """
    original = compile_condition(source, replay=True)
    candidate = {n for n in original.names if n.startswith('candidate.') or n == 'event.object_name'}
    if not candidate:
        return original
    checked = _unpack(original.expression, 'CheckedExpr')
    bindings = _guard_bindings(True)
    retained: set[str] = set()

    def keep(node: Any) -> bool:
        if node.call_expr.function == '_&&_':
            left, right = node.call_expr.args
            first, second = keep(left), keep(right)
            if first != second:
                node.CopyFrom(left if first else right)
            return first or second
        names: set[str] = set()
        _validate(node, names, bindings)
        if names & candidate and names <= candidate | {'announcement.X', 'action.chosen_x', 'action.effective_x'}:
            return False
        retained.update(names)
        return True

    if not keep(checked.expr):
        return None
    packet = any_pb2.Any()
    packet.Pack(checked)
    expression = bindings.env.deserialize(packet.SerializeToString())
    claims, exact = _mandatory(checked.expr)
    return Program(expression, frozenset(retained), claims, exact)


@lru_cache(maxsize=1024)
def compile_scoped(source: str, scope: type[BaseModel]) -> Program:
    """Check a condition against only the operands declared by this scope class."""
    return _compile(source, _scope(scope))


def evaluate_scoped(source: str, scope: type[BaseModel], values: Mapping[str, object]) -> bool | None:
    """Supply a partial assignment. Only omission represents missing evidence."""
    program = compile_scoped(source, scope)
    bindings = _scope(scope)
    data = {}
    for name, raw in values.items():
        if name not in bindings.adapters:
            raise ValueError(f'Unknown CEL field {name}')
        value = bindings.adapters[name].validate_python(raw, strict=True)
        data[name] = fields._transport(value) if isinstance(value, str) else value
    return program._evaluate(data, bindings.env)


def membership_pair(program: Program) -> tuple[str, str]:
    """Check paired literal membership on the resolved tree, independent of source spelling."""
    if len(program.names) != 2:
        raise ValueError('Use two scoped operands for paired membership')
    left, right = sorted(program.names)
    if not left.startswith('left.') or right != 'right.' + left.removeprefix('left.'):
        raise ValueError('Use the same snapshot and characteristic on each side')
    pending = [_unpack(program.expression, 'CheckedExpr').expr]
    while pending:
        call = pending.pop().call_expr
        if call.function == '_||_':
            pending.extend(call.args)
            continue
        if call.function != '_&&_' or len(call.args) != 2:
            raise ValueError('Use a disjunction of paired membership checks')
        tests = [arg.call_expr for arg in call.args]
        if any(test.function != '@in' or not test.args[0].const_expr.HasField('string_value') for test in tests):
            raise ValueError('Use literal membership on each side')
        if {test.args[1].ident_expr.name for test in tests} != program.names or len(
            {test.args[0].const_expr.string_value for test in tests}
        ) != 1:
            raise ValueError('Check the same literal on both sides')
    _, snapshot, field = left.split('.')
    return snapshot, field


def _counter_reads(checked: Any, env: cel.Env) -> cel.Expression:
    """Bind each checked literal lookup as one scalar before evaluating CEL.

    The native map would raise a missing-key error and transport only int64.
    Ordinary scalar bindings preserve unknowns, exact ordering and proofs.
    """
    pending = [checked.expr]
    while pending:
        node = pending.pop()
        if node.call_expr.function != '_[_]':
            pending.extend(node.call_expr.args)
            pending.extend(node.list_expr.elements)
            continue
        target, key = node.call_expr.args
        name = f'{target.ident_expr.name}["{key.const_expr.string_value}"]'
        if name not in COUNTER_KEYS:
            raise ValueError('Expected a declared holder counter kind')
        for child in (target, key):
            checked.reference_map.pop(child.id, None)
            checked.type_map.pop(child.id, None)
        node.ident_expr.name = name
        checked.reference_map[node.id].Clear()
        checked.reference_map[node.id].name = name
    packet = any_pb2.Any()
    packet.Pack(checked)
    return env.deserialize(packet.SerializeToString())


def _comparison_literals(root: Any) -> Iterator[tuple[Any, Any]]:
    """Visit direct comparisons in either order, before and after CEL resolves the field."""
    pending = [root]
    while pending:
        call = pending.pop().call_expr
        pending.extend(call.args)
        if call.function in _RELATIONS:
            for i, arg in enumerate(call.args):
                if arg.HasField('const_expr'):
                    yield arg, call.args[1 - i]


def checked_expression(
    source: str, env: cel.Env, validate_parse: Callable[[Any], object], *, fractions: dict[int, float] | None = None
) -> cel.Expression:
    """Share the native parser and Boolean result check across closed CEL profiles."""
    if not source.strip() or len(source.encode()) > _MAX_BYTES or '\x00' in source:
        raise ValueError('Use one nonempty CEL condition of at most 2048 bytes')
    try:
        parsed = env.compile(source, disable_check=True)
        tree = _unpack(parsed, 'ParsedExpr')
        validate_parse(tree.expr)
        if fractions is not None:
            # CEL checks characteristics as integers. Reserve an integer slot
            # for each fractional v28 bound in the adapter's round-trip spelling.
            # Only touch parser-located literals and keep all offsets stable.
            for literal, peer in _comparison_literals(tree.expr):
                if not literal.const_expr.HasField('double_value') or not peer.HasField('select_expr'):
                    continue
                value = literal.const_expr.double_value
                start = tree.source_info.positions[literal.id]
                text = repr(value)
                if not value.is_integer() and source.startswith(text, start):
                    fractions[literal.id] = value
                    source = source[:start] + '0'.ljust(len(text)) + source[start + len(text) :]
        expression = env.compile(source)
    except RuntimeError as exc:
        raise ValueError(f'Invalid CEL condition: {exc}') from exc
    if expression.return_type() != cel.Type.BOOL:
        raise ValueError('A CEL condition must return bool')
    return expression


def _compile(source: str, bindings: _Bindings) -> Program:
    fractions: dict[int, float] = {}
    expression = checked_expression(
        source, bindings.env, _bounded, fractions=fractions if not bindings.adapters else None
    )
    checked = _unpack(expression, 'CheckedExpr')
    if CANONICAL and any(ref.name == 'holder.counters' for ref in checked.reference_map.values()):
        expression = _counter_reads(checked, bindings.env)
    root = checked.expr
    names: set[str] = set()
    _validate(root, names, bindings)
    if not names:
        raise ValueError('A CEL condition must reference bound evidence')
    if fractions:
        # Proofs must see the original bound. Only evaluation uses ranks.
        remaining = fractions.copy()
        for literal, peer in _comparison_literals(root):
            if (
                literal.id in remaining
                and literal.const_expr.HasField('int64_value')
                and bindings.domains.get(peer.ident_expr.name) == 'number'
            ):
                literal.const_expr.double_value = remaining.pop(literal.id)
        if remaining:
            raise ValueError('A fractional comparison requires a bound characteristic')
    claims, exact = _mandatory(root)
    return Program(expression, frozenset(names), claims, exact, tuple(fractions.items()))


# Explicit Pydantic context for verified packets from before extraction v25.
HISTORICAL_INPUT = object()


def _check(source: str, info: ValidationInfo) -> str:
    compile_condition(source, replay=info.context is HISTORICAL_INPUT)
    return source


Condition = Annotated[str, Field(min_length=1, max_length=_MAX_BYTES), AfterValidator(_check)]
