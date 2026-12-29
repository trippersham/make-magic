"""Resolve names within one author's ordered response, before any Event projections."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Annotated

from jsonschema import Draft202012Validator
from pydantic import BaseModel, ConfigDict, Field, SerializationInfo, SerializerFunctionWrapHandler, WrapSerializer

if TYPE_CHECKING:
    from collections.abc import Iterable, Set

    from pipeline.transforms.strategy.card_rules import Branch
    from pipeline.transforms.strategy.event_evidence import Ability
    from pipeline.transforms.strategy.instructions import Action, Effect


@dataclass(frozen=True)
class ReferenceLabels:
    """Optional display labels for scoped references. Never rename arbitrary strings or CEL."""

    names: dict[str, str]


def _label(name: str, default: SerializerFunctionWrapHandler, info: SerializationInfo) -> str:
    labels = info.context
    if isinstance(labels, ReferenceLabels) and isinstance(name, str) and name in labels.names:
        return labels.names[name]
    return default(name)


ResultName = Annotated[str, Field(pattern=r'^[a-z][a-z0-9_]{0,47}$'), WrapSerializer(_label)]


class ResultReference(BaseModel):
    """Any one listed result can supply the card. All names are local to this card."""

    model_config = ConfigDict(extra='forbid', strict=True, frozen=True, serialize_by_alias=True)
    sources: list[ResultName] = Field(alias='from', min_length=1, json_schema_extra={'uniqueItems': True})


def _check_alternatives(source: Effect, effect: Effect, roll_rows: Set[int]) -> None:
    """Splitting the same printed choice into two instructions cannot join its alternatives."""
    if source.line in roll_rows and effect.line in roll_rows and source.line != effect.line:
        raise ValueError('A result cannot depend on a different roll outcome')
    if source.mode and effect.mode and (source.mode != effect.mode or source.line != effect.line):
        raise ValueError('A result cannot depend on another mode')


def _check_transfer(source: Effect, effect: Effect) -> None:
    """Reject a contradictory direct handoff. A delayed action can move the card again."""
    out = source.output
    if not out or not effect.output or not effect.output.origin:
        return
    destination = out.destination
    # A search names its eventual destination. The selected card can be
    # revealed in the library as part of that search, before it moves.
    if out.event == 'search-library' and effect.output.event == 'card-revealed' and effect.output.origin == 'library':
        return
    from pipeline.transforms.strategy.card_rules import RESULT_ZONE

    destination = RESULT_ZONE.get(out.event, destination)
    if destination and destination != effect.output.origin:
        raise ValueError('A linked result contradicts the previous destination')


def resolve_sources(instructions: Iterable[tuple[int, Action]], roll_rows: Set[int]) -> dict[str, tuple[str, ...]]:
    """Map references to the original numbered branches, never to a projected Event.

    Oracle lines may be cited out of order. Only declarations already encountered
    in this response are in scope. The scoped enum rules out self, forward and
    dangling references. A later extraction may safely use different names.
    """
    seen: dict[str, tuple[str, Action, Effect]] = {}
    links: dict[str, tuple[str, ...]] = {}
    for index, action in instructions:
        for ordinal, effect in enumerate(action.effects, 1):
            branch = f'instruction-{index}-effect-{ordinal}'
            if isinstance(effect.relation, ResultReference):
                allowed = {'enum': list(seen)} if seen else False
                names = effect.relation.sources
                if not Draft202012Validator({'items': allowed, 'uniqueItems': True}).is_valid(names):
                    raise ValueError(f'{branch} requires distinct earlier result names')
                for name in names:
                    _, owner, source = seen[name]
                    if owner.line == action.line:
                        _check_alternatives(source, effect, roll_rows)
                    if owner is action:
                        _check_transfer(source, effect)
                links[branch] = tuple(seen[name][0] for name in names)
            if effect.result_id:
                if effect.result_id in seen:
                    raise ValueError(f'Duplicate result name on {branch}')
                seen[effect.result_id] = (branch, action, effect)
    return links


def bind_result[T: (Branch, Ability)](branch: T, origins: tuple[str, ...], same: bool, lines: list[str] | None) -> T:
    """Preserve the controller restriction on the linked return, independent of who exiled it.

    An explicit owner clause on the cited return is a constraint on
    the entrant. No action, exile, or participant is inferred from the text.
    The graph supplies the owner from the printed card (CR 108.3).
    """
    from pipeline.transforms.strategy.bindings import Guard
    from pipeline.transforms.strategy.corpus_rules import _printed

    out = branch.output
    if out and out.is_battlefield_entry and out.origin == 'exile' and lines and branch.line <= len(lines):
        text = _printed(branch.source_clause or lines[branch.line - 1]).partition('"')[0].casefold()
        phrases = ("under its owner's control", "under their owner's control", "under their owners' control")
        owner = Guard(condition='event.object_owner == event.actor')
        # Additional clauses can ask who controls the returned permanent.
        # Require unambiguous instructions across the cited battlefield moves.
        entries = text.split('to the battlefield ')[1:]
        if (
            entries
            and all(entry.removeprefix('tapped ').startswith(phrases) for entry in entries)
            and owner not in out.guards
        ):
            out = type(out).model_validate({**out.model_dump(), 'guards': [*out.guards, owner]})
    from pipeline.transforms.strategy.event_evidence import Ability

    if isinstance(branch, Ability):
        return replace(branch, from_results=origins, relation='same' if same else None, output=out)
    return branch.model_copy(update={'from_results': origins, 'relation': 'same' if same else None, 'output': out})
