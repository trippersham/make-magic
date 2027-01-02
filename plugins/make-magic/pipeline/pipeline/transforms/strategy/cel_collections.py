"""Check bounded collection operations on CEL's own tree. Native CEL evaluates the result."""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal, get_args, get_origin

from cel_expr_python import cel
from pydantic.fields import FieldInfo

from pipeline.transforms.strategy.cel_program import Program, _unpack, checked_expression
from pipeline.transforms.strategy.typed_guards import Closed

# Charge every nested iteration, membership scan and worst-case filter copy.
# Allow filtering a 256-card pool once per catalog type, never an unbounded product.
_MAX_WORK = 750_000
_STEPS = {'_?_:_': 'filter', '_||_': 'exists', '_&&_': 'all'}
_COMPARISONS = {'_>=_', '_>_', '_<=_', '_<_', '_==_', '_!=_'}


def _list(field: FieldInfo | None) -> tuple[FieldInfo, int]:
    """A list on the wire must carry its own bound, even inside another list."""
    if field and get_origin(field.annotation) is list:
        for item in field.metadata:
            limit = getattr(item, 'max_length', None)
            if type(limit) is int and limit > 0:
                return FieldInfo.from_annotation(get_args(field.annotation)[0]), limit
    raise ValueError('Use a declared list with a positive size limit')


def _native(field: FieldInfo) -> cel.Type:
    """Only bounded lists, finite string domains and closed records cross this boundary."""
    kind = field.annotation
    if get_origin(kind) is list:
        return cel.Type.List(_native(_list(field)[0]))
    if get_origin(kind) is Literal and all(type(v) is str and '\x00' not in v for v in get_args(kind)):
        return cel.Type.STRING
    if isinstance(kind, type) and issubclass(kind, Closed):
        leaves = [_native(f) for f in kind.model_fields.values() if f.is_required()]
        if leaves and len(leaves) == len(kind.model_fields) and all(t == leaves[0] for t in leaves):
            return cel.Type.Map(cel.Type.STRING, leaves[0])
    raise ValueError('Use finite string lists or closed records with uniformly typed fields')


@dataclass(frozen=True)
class _Bound:
    """Directions a result may move when more elements join the partial input.

    An empty set is independent of completion. Both directions mean no proof.
    This analysis never computes a predicate or supplies a missing value.
    """

    field: FieldInfo | None = None
    work: int = 1
    directions: frozenset[int] = frozenset()

    def reverse(self) -> frozenset[int]:
        return frozenset(-d for d in self.directions)


def _macro(loop: Any) -> tuple[str, Any]:
    """CEL expands the three macros before checking. Inspect only parser-created steps."""
    step = loop.loop_step.call_expr
    op = _STEPS.get(step.function)
    if not op or loop.iter_var2:
        raise ValueError('Use filter, exists or all with one iteration variable')
    if op == 'filter':
        # An arbitrary projection in the append arm would escape the input bound.
        append = step.args[1].call_expr
        items = append.args[1].list_expr.elements
        if append.function != '_+_' or len(items) != 1 or items[0].ident_expr.name != loop.iter_var:
            raise ValueError('Filter the supplied list without transforming its members')
        return op, step.args[0]
    return op, step.args[1]


def _inspect(node: Any, scope: dict[str, _Bound], names: set[str]) -> _Bound:
    """Resolve only declared leaves and bound work over the entire expanded operation."""
    if node.HasField('ident_expr'):
        name = node.ident_expr.name
        if name not in scope:
            raise ValueError(f'Unknown collection operand {name}')
        names.add(name)
        return scope[name]
    if node.HasField('select_expr'):
        select = node.select_expr
        parent = _inspect(select.operand, scope, names)
        kind = parent.field.annotation if parent.field else None
        if (
            select.test_only
            or not isinstance(kind, type)
            or not issubclass(kind, Closed)
            or select.field not in kind.model_fields
        ):
            raise ValueError('Select only a declared collection member property')
        return _Bound(kind.model_fields[select.field], parent.work + 1, parent.directions)
    if node.HasField('comprehension_expr'):
        loop = node.comprehension_expr
        op, predicate = _macro(loop)
        if loop.iter_var in scope:
            raise ValueError('Use a fresh iteration variable')
        source = _inspect(loop.iter_range, scope, names)
        item, limit = _list(source.field)
        body = _inspect(predicate, {**scope, loop.iter_var: _Bound(item)}, names)
        work = source.work + limit * (1 + body.work)
        if op == 'filter':
            return _Bound(source.field, work + limit * limit, source.directions | body.directions)
        # More members may disprove all, or prove exists. A nested predicate
        # that can change in the other direction prevents a partial proof.
        trend = source.reverse() if op == 'all' else source.directions
        return _Bound(None, work, trend | body.directions)
    if node.const_expr.HasField('int64_value') and node.const_expr.int64_value >= 0:
        return _Bound()
    call = node.call_expr
    if call.function == 'size' and len(call.args) + int(call.HasField('target')) == 1:
        operand = _inspect(call.target if call.HasField('target') else call.args[0], scope, names)
        _list(operand.field)
        return _Bound(None, operand.work + 1, operand.directions)
    if call.HasField('target') or len(call.args) != 2 or call.function not in _COMPARISONS | {'@in'}:
        raise ValueError('Use list membership, size, comparisons, filter, exists or all')
    first, second = call.args
    right = _inspect(second, scope, names)
    if call.function == '@in':
        item, limit = _list(right.field)
        if get_origin(item.annotation) is not Literal:
            raise ValueError('Use membership only on a finite string list')
        if first.const_expr.HasField('string_value'):
            if first.const_expr.string_value not in get_args(item.annotation):
                raise ValueError(f'Use a member of {get_args(item.annotation)}')
            left = _Bound()
        else:
            left = _inspect(first, scope, names)
            if not left.field or left.field.annotation != item.annotation:
                raise ValueError('Compare members of the same declared string domain')
        return _Bound(None, left.work + right.work + limit + 1, right.directions)
    left = _inspect(first, scope, names)
    work = left.work + right.work + 1
    if left.field or right.field:
        raise ValueError('Compare sizes, not lists or records')
    if call.function in ('_>_', '_>=_'):
        directions = left.directions | right.reverse()
    elif call.function in ('_<_', '_<=_'):
        directions = left.reverse() | right.directions
    else:
        directions = frozenset({-1, 1}) if left.directions or right.directions else frozenset()
    return _Bound(None, work, directions)


@dataclass(frozen=True)
class CollectionProgram:
    program: Program
    directions: frozenset[int]


@lru_cache(maxsize=128)
def compile_collection(source: str, model: type[Closed], partial: str | None = None) -> CollectionProgram:
    """The host may supply one growing list. Check the whole tree before native optimization."""
    fields = model.model_fields
    if partial is not None:
        _list(fields.get(partial))
    if not fields or any(not field.is_required() for field in fields.values()):
        raise ValueError('Declare each collection input once as a required field')
    env = cel.NewEnv(variables={name: _native(field) for name, field in fields.items()})
    scope = {
        name: _Bound(field, 1, frozenset({1}) if name == partial else frozenset()) for name, field in fields.items()
    }
    names: set[str] = set()

    def check(root: Any) -> _Bound:
        names.clear()
        bound = _inspect(root, scope, names)
        if bound.work > _MAX_WORK:
            raise ValueError('CEL collection exceeds the nested work limit')
        if not names.intersection(fields) or (partial and partial not in names):
            raise ValueError(f'Use the supplied collection {partial or tuple(fields)}')
        return bound

    expression = checked_expression(source, env, check)
    bound = check(_unpack(expression, 'CheckedExpr').expr)
    program = Program(expression, frozenset(names.intersection(fields)), frozenset(), False)
    return CollectionProgram(program, bound.directions)


def evaluate_collection(
    source: str, model: type[Closed], values: Mapping[str, object], *, partial: str | None = None
) -> bool | None:
    """Admit only decisive witnesses while the specified collection can still grow."""
    checked = compile_collection(source, model, partial)
    data = model.model_validate(values, strict=True).model_dump()
    result = checked.program._evaluate(data)
    if (-1 if result else 1) in checked.directions:
        return None
    return result
