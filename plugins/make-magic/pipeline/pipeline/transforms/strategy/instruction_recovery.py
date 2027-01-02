"""Isolate dependent instructions on fresh responses, before publishing a card record."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from pipeline.transforms.strategy.card_rules import Extraction
from pipeline.transforms.strategy.casting_costs import casting_scope
from pipeline.transforms.strategy.instruction_schema import validate_response
from pipeline.transforms.strategy.instructions import Instructions, RejectedGroup, qualify
from pipeline.transforms.strategy.result_table import mode_line


class Envelope(BaseModel):
    """Keep author data separate from cache-only diagnostics. Validate contents per group."""

    model_config = ConfigDict(extra='forbid', strict=True)

    instructions: list[dict[str, Any]] = Field(max_length=128)
    unsupported: list[int]
    ignored: list[int] = Field(default_factory=list)


def _groups(packet: Envelope, lines: list[str]) -> list[tuple[set[int], set[int]]]:
    """Connect instruction positions through shared lines, explicit modes and the source outline.

    Numbering and ownership must be trustworthy even on rejected instructions.
    A malformed reference cannot be removed to make the remaining claims valid.
    """
    headers = {}
    header = None
    for number, text in enumerate(lines, 1):
        if not mode_line(text):
            header = number
        elif header:
            headers[number] = header

    # A declaration and its consumers belong to the same recovery component.
    # Account for all uses before removing any malformed row. Otherwise a
    # repeated name could silently attach to a different producer.
    names: dict[str, set[int]] = {}
    for row in packet.instructions:
        effects = row.get('effects')
        if not isinstance(effects, list):
            continue
        for effect in effects:
            if not isinstance(effect, dict):
                continue
            ref = effect.get('relation')
            uses = ref.get('from') if isinstance(ref, dict) else None
            for name in [effect.get('result_id'), *(uses if isinstance(uses, list) else [])]:
                if isinstance(name, str) and type(row.get('line')) is int:
                    names.setdefault(name, set()).add(row['line'])
    casts = casting_scope(lines)
    groups: list[tuple[set[int], set[int]]] = []
    for position, row in enumerate(packet.instructions, 1):
        effects = row.get('effects', [])
        if (
            not isinstance(effects, list)
            or (not effects and not row.get('keyword'))
            or len(effects) > 64
            or not all(isinstance(e, dict) for e in effects)
        ):
            raise ValueError('Malformed instruction effects')
        refs = [row.get('line'), *(e['line'] for e in effects if e.get('line') is not None)]
        if any(type(n) is not int or not 1 <= n <= len(lines) for n in refs):
            raise ValueError('Instruction outside numbered source lines')
        claimed = set(refs)
        if claimed.intersection(packet.ignored):
            raise ValueError('An ignored line cannot also be claimed')
        claimed.update(headers[n] for n in refs if n in headers)
        # Even a missing link must not let a failed spell result leave its
        # payment behind. Independent activations and triggers can survive.
        if not row.get('trigger') and not row.get('keyword') and row.get('kind') in (None, 'spell'):
            claimed.update(casts[n] for n in refs if n in casts)
        for cited in names.values():
            if row['line'] in cited:
                claimed.update(cited)
        positions = {position}
        # An instruction can link several otherwise separate components.
        for other, sources in groups.copy():
            if claimed.intersection(sources):
                positions.update(other)
                claimed.update(sources)
                groups.remove((other, sources))
        groups.append((positions, claimed))
    return groups


def _reason(error: ValueError, positions: list[int]) -> str:
    """Keep the failure, without persisting an entire untrusted response in the cache."""
    if isinstance(error, ValidationError):
        detail = error.errors(include_input=False, include_url=False)[0]
        location = detail['loc']
        if len(location) > 1 and location[0] == 'instructions' and isinstance(location[1], int):
            location = ('instruction', positions[location[1]], *location[2:])
        field = '.'.join(map(str, location))
        return f'{field}: {detail["msg"]}' if field else detail['msg']
    return str(error)


def review(result: Extraction, lines: list[str], events: set[str]) -> tuple[Extraction, list[int]]:
    """Check every claim before coverage can remove conflicts. Missing lines remain gaps."""
    missing = sorted(result.unaccounted_lines(lines))
    if missing:
        result = result.model_copy(update={'unsupported': [*result.unsupported, *missing]})
    result.validate_source(lines, events)
    result = qualify(result, lines)
    result.validate_source(lines, events)
    return result, missing


def recover(packet: Envelope, lines: list[str], events: set[str]) -> Instructions | None:
    """Retry validation locally. Never edit an instruction or split its payment from a result."""
    groups = _groups(packet, lines)
    if len(groups) < 2:
        return None

    rejected = []
    removed: set[int] = set()
    gaps: set[int] = set()
    for positions, sources in groups:
        indices = sorted(positions)
        rows = [packet.instructions[i - 1] for i in indices]
        try:
            document = {'instructions': rows, 'unsupported': packet.unsupported}
            raw = Instructions.model_validate(document)
            review(raw.compile(lines), lines, events)
            validate_response(document, events)
        except ValueError as error:
            rejected.append(RejectedGroup(positions=indices, lines=sorted(sources), reason=_reason(error, indices)))
            removed.update(positions)
            gaps.update(sources)

    if not removed or len(removed) == len(packet.instructions):
        return None
    return Instructions.model_validate(
        {
            'instructions': [row for i, row in enumerate(packet.instructions, 1) if i not in removed],
            'unsupported': [*packet.unsupported, *sorted(gaps.difference(packet.unsupported))],
            'ignored': packet.ignored,
            'rejected': rejected,
        }
    )
