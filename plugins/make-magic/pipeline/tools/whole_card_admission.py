"""Offline disposition of one sealed attempt. Admission makes no claim about card fidelity."""

from collections.abc import Iterable
from functools import cache
from time import perf_counter_ns
from typing import Literal

from jsonschema import Draft202012Validator
from pydantic import BaseModel, ValidationError

from pipeline.transforms.strategy import compiler_diagnostics, direct_graph, machine_vocab
from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.extraction_repair import _omissions
from pipeline.transforms.strategy.structured_author import GenerationError, checked_document, decode_document
from tools.codex_receipt import ready
from tools.mechanical_capture import CaptureError, Response, _validate

type Status = Literal[
    'native',
    'missing',
    'interrupted',
    'unverified-session',
    'refused',
    'invalid-transport',
    'invalid-json',
    'schema-invalid',
    'pydantic-invalid',
    'compiler',
    'unsupported',
    'admitted',
]


class Finding(BaseModel, frozen=True):
    """Keep only structural locations and machine codes. Diagnostic operands can contain private text."""

    source: Literal['json', 'schema', 'pydantic', 'compiler', 'author']
    code: str
    line: int | None = None
    pointer: str | None = None


class Retained(BaseModel, frozen=True):
    """One surviving direct edge. Multiple results or payments can share a line."""

    line: int
    result_index: int | None


class Admission(BaseModel, frozen=True):
    """Null gaps mean no graph was produced. Compare replays without the compiler timing."""

    version: Literal['admission-v1'] = 'admission-v1'
    status: Status
    diagnostics: tuple[Finding, ...] = ()
    gaps: tuple[int, ...] | None = None
    retained: tuple[Retained, ...] = ()
    consumer_ns: int | None = None


@cache
def _schema() -> dict:
    """One author installation handles one frozen contract."""
    return Extraction.model_json_schema()


def _pointer(path: Iterable[str | int]) -> str:
    return ''.join('/' + str(part).replace('~', '~0').replace('/', '~1') for part in path)


def _wire_failure(raw: bytes) -> Admission:
    """Recover the validator location on rejection without logging its message or parsing its prose."""
    try:
        document = decode_document(raw)
    except GenerationError:
        return Admission(status='invalid-json', diagnostics=(Finding(source='json', code='invalid-document'),))
    error = next(Draft202012Validator(_schema()).iter_errors(document))
    issue = Finding(source='schema', code=str(error.validator), pointer=_pointer(error.absolute_path))
    return Admission(status='schema-invalid', diagnostics=(issue,))


def _typed_failure(error: ValidationError) -> Admission:
    """Union errors contain model names. Report only their shared path into the wire document."""
    errors = error.errors(include_input=False, include_context=False, include_url=False)
    path = list(errors[0]['loc'])
    for item in errors[1:]:
        while path and tuple(path) != item['loc'][: len(path)]:
            path.pop()
    issue = Finding(
        source='pydantic', code=errors[0]['type'] if len(errors) == 1 else 'invalid-union', pointer=_pointer(path)
    )
    return Admission(status='pydantic-invalid', diagnostics=(issue,))


def assess(data: dict, reply: Response | None, *, model: str, effort: str, seen: set[str]) -> Admission:
    """Check a card_input source against its matching author. The ledger owns session reservations."""
    if reply is None:
        return Admission(status='missing' if data['lines'] else 'native')
    if not data['lines']:
        return Admission(status='invalid-transport')
    if not ready(reply, model=model, effort=effort, seen=seen):
        # A provider may explicitly refuse without sending a document. Check the ledger's
        # refusal contract without manufacturing a successful delivery for ready().
        if reply.status != 'refused' or reply.timed_out or reply.session in seen:
            return Admission(status='invalid-transport')
        try:
            _validate(reply, model, effort)
        except CaptureError:
            return Admission(status='invalid-transport')
        return Admission(status='refused')

    try:
        text = checked_document(reply.raw, _schema())
    except GenerationError:
        return _wire_failure(reply.raw)
    try:
        packet = Extraction.model_validate_json(text)
    except ValidationError as error:
        return _typed_failure(error)

    # A failed shared prerequisite can preempt the compiler's visit to an explicit omission.
    omissions = tuple(
        Finding(source='author', code=d.code, line=d.line, pointer=d.pointer) for _, d in _omissions(packet)
    )
    start = perf_counter_ns()
    try:
        graph = direct_graph.compile_card(packet, data['lines'], data, 0)
    except ValueError:
        return Admission(
            status='compiler',
            consumer_ns=perf_counter_ns() - start,
            diagnostics=(*omissions, Finding(source='compiler', code='rejected-document')),
        )
    elapsed = perf_counter_ns() - start
    findings = tuple(Finding(source=d.source, code=d.code, line=d.line, pointer=d.pointer) for d in graph.diagnostics)
    findings += tuple(d for d in omissions if d not in findings)
    status: Status = 'admitted'
    # The pinned control treats every compiler finding as a rejection. Only newer
    # compilers distinguish their own graph limitations from invalid declarations.
    control = (machine_vocab.EXTRACTION_VERSION, machine_vocab.DERIVATION_VERSION) == (29, 46)
    limitations = frozenset() if control else compiler_diagnostics.GRAPH_LIMITATIONS
    if any(d.source == 'compiler' and d.code not in limitations for d in findings):
        status = 'compiler'
    elif findings or graph.gaps:
        status = 'unsupported'
    return Admission(
        status=status,
        diagnostics=findings,
        gaps=tuple(sorted(graph.gaps)),
        retained=tuple(Retained(line=edge.line, result_index=edge.result_index) for edge in graph.abilities),
        consumer_ns=elapsed,
    )
