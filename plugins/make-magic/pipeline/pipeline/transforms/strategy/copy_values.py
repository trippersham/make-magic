"""Project a cited copy effect on supplied characteristics (CR 707.2, 707.9).

The graph admits the selection, ability definitions and grant results. Only
the original's copiable face and references pass through to the next copy.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, Self

from pydantic import Field, PositiveInt, model_validator

from pipeline.transforms.strategy.ability_participants import Closed, Fragment, Text
from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction
from pipeline.transforms.strategy.fragments import (
    _CARD_TYPES,
    _SUPERTYPES,
    _TYPES,
    PERMANENT,
    compile_fragment,
    object_fragment,
)
from pipeline.transforms.strategy.provision_characteristics import CharacteristicsBase, CharacteristicsColors
from pipeline.transforms.strategy.result_references import ResultName


def _check_types(words: list[str], allowed: set[str]) -> None:
    names = {word.casefold() for word in words}
    if len(names) != len(words) or not names <= allowed:
        raise ValueError('Copy type terms must be distinct and belong to their declared type category')


class CopyTypes(Closed):
    """Add to existing types or replace card types and subtypes together, preserving supertypes."""

    operation: Literal['add', 'set']
    card_types: list[Text]
    subtypes: list[Text]

    @model_validator(mode='after')
    def check(self) -> Self:
        if not self.card_types and (self.operation == 'set' or not self.subtypes):
            raise ValueError('A replacement requires card types and an addition requires at least one type')
        _check_types(self.card_types, _CARD_TYPES)
        _check_types(self.subtypes, _TYPES - _CARD_TYPES - _SUPERTYPES)
        return self


class EntryChanges(Closed):
    """Only copiable exceptions. Use null, false or an empty list for unaffected dimensions."""

    types: CopyTypes | None
    add_supertypes: list[Text]
    nonlegendary: bool
    base: CharacteristicsBase | None
    colors: CharacteristicsColors | Literal['retain'] | None = Field(
        description="Retain the recipient's colors, set an exact color list, or use null to copy the original."
    )
    name: Text | None

    @model_validator(mode='after')
    def check(self) -> Self:
        _check_types(self.add_supertypes, _SUPERTYPES)
        if self.nonlegendary and any(t.casefold() == 'legendary' for t in self.add_supertypes):
            raise ValueError('Cannot both add and remove legendary')
        if self.name is not None and not self.name.strip():
            raise ValueError('A replacement name cannot be blank')
        return self


class CopyChanges(EntryChanges):
    """An internally bound exception can additionally name admitted grant results."""

    grants: list[ResultName] = Field(
        description='Local result IDs of ability-granted effects on this copy. Exclude separate temporary grants.'
    )

    @model_validator(mode='after')
    def unique_grants(self) -> Self:
        if len(set(self.grants)) != len(self.grants):
            raise ValueError('Each copy grant must have a distinct result')
        return self

    @classmethod
    def granted(cls, name: str, types: CopyTypes | None = None) -> Self:
        return cls(types=types, grants=[name], add_supertypes=[], nonlegendary=False, base=None, colors=None, name=None)


class Entry(Closed):
    """Place counters only on this entry if the resulting face passes the filter."""

    event: Literal['counter-placed']
    counter: Text
    fragment: Fragment
    amount: PositiveInt | Literal['X']


@dataclass(frozen=True)
class Reference:
    """Identity of a supplied definition. A linked choice belongs to the new holder."""

    source: str
    id: str
    defines: Literal['power-toughness', 'types', 'color'] | None = None
    requires_choice: str | None = None


@dataclass(frozen=True)
class CopyRule:
    """The cited instruction, with the original selector separate from any conditional exceptions."""

    issuer: str
    line: int
    clause: str
    fragment: str
    changes: EntryChanges | None = None
    creature_changes: EntryChanges | None = None
    entry: tuple[Entry, ...] = ()

    def cite(self, issuer: dict, grants: Mapping[str, Reference]) -> None:
        """Check all references before choosing a branch, even if the condition is false."""
        lines = [line for line in (issuer.get('oracle_text') or '').splitlines() if line.strip()]
        if (
            not self.issuer.strip()
            or self.issuer != issuer.get('oracle_id')
            or type(self.line) is not int
            or not 1 <= self.line <= len(lines)
            or not self.clause.strip()
            or self.clause not in lines[self.line - 1]
        ):
            raise ValueError('Copy clause must cite its exact issuing line')
        seen = set()
        for change in (self.changes, self.creature_changes):
            if not isinstance(change, CopyChanges):
                continue
            for name in change.grants:
                ref = grants.get(name)
                if not isinstance(ref, Reference) or ref.source != self.issuer:
                    raise ValueError('Missing or foreign copy grant')
                if not ref.id.strip() or ref.id in seen:
                    raise ValueError('Copy grants require distinct admitted definitions')
                seen.add(ref.id)


@dataclass(frozen=True)
class Values:
    """Copiable face and ability definitions with the route and current entry actions kept separately."""

    holder: str
    face: dict
    abilities: tuple[Reference, ...]
    route: tuple[tuple[str, int, str, str], ...] = ()
    entry: tuple[Entry, ...] = ()


def _face(face: dict) -> dict:
    """A keyword index or raw Oracle line may describe an ability granted to another object."""
    from pipeline.transforms.strategy.entrant_copy import copiable_values
    from pipeline.transforms.strategy.token_rules import token_type_line

    row = copiable_values(face)
    for key in ('oracle_text', 'keywords', 'abilities'):
        row.pop(key, None)
    if isinstance(row.get('type_line'), str):
        row['type_line'] = token_type_line(row['type_line'])
    return row


def printed(holder: str, face: dict, abilities: tuple[Reference, ...] = ()) -> Values:
    """Start from one supplied face and its admitted definitions, excluding noncopiable status."""
    return Values(holder, _face(face), tuple(abilities))


def _type_line(face: dict, change: EntryChanges) -> str:
    """A type replacement retains supertypes (CR 205.4b). An addition preserves existing subtypes."""
    from pipeline.transforms.strategy.token_derivation import death_copy_type

    head, _, tail = face['type_line'].partition('—')
    parents, subs = head.split(), tail.split()
    existing = set(head.casefold().split())
    types = change.types
    if types and types.operation == 'set':
        parents = death_copy_type(' '.join(types.card_types), face).split()
        subs = types.subtypes
    elif types:
        parents.extend(t for t in types.card_types if t.casefold() not in existing)
        # Keep catalog entries with multiple words intact.
        present = f' {" ".join(subs).casefold()} '
        subs.extend(t for t in types.subtypes if f' {t.casefold()} ' not in present)
    if change.nonlegendary:
        parents = [t for t in parents if t.casefold() != 'legendary']
    supers = [t for t in change.add_supertypes if t.casefold() not in existing]
    return ' '.join(supers + parents) + (' — ' + ' '.join(subs) if subs else '')


def _apply(
    face: dict, abilities: tuple[Reference, ...], change: EntryChanges, recipient: dict, grants: Mapping[str, Reference]
) -> tuple[Reference, ...] | None:
    """Update the private face. Only a replaced characteristic suppresses its defining ability."""
    exclude = set()
    if change.types or change.nonlegendary or change.add_supertypes:
        if compile_fragment(PERMANENT)(face) is None:
            return None
        face['type_line'] = _type_line(face, change)
        if change.types and change.types.operation == 'set':
            exclude.add('types')
    if change.base:
        face.update(power=str(change.base.power), toughness=str(change.base.toughness))
        exclude.add('power-toughness')
    if change.colors:
        colors = change.colors
        if colors == 'retain':
            if recipient.get('colors') is None:
                return None
            colors = CharacteristicsColors(kind='colors', colors=recipient['colors'])
        face['colors'] = colors.colors.copy()
        face.pop('color_indicator', None)
        exclude.add('color')
    if change.name:
        face['name'] = change.name
    added = tuple(grants[key] for key in change.grants) if isinstance(change, CopyChanges) else ()
    return tuple(a for a in abilities if a.defines not in exclude) + added


def project(
    original: Values,
    holder: str,
    recipient: dict,
    rule: CopyRule,
    issuer: dict,
    *,
    selection: tuple[str, dict] | None = None,
    grants: Mapping[str, Reference] | None = None,
) -> tuple[bool | None, Values | None]:
    """Project one hop using only the supplied, admitted grant results for this recipient.

    The current selection view can qualify the original without contributing
    any values. Missing evidence leaves the dependent projection unknown.
    """
    grants = grants or {}
    rule.cite(issuer, grants)
    identity, view = selection if selection is not None else (original.holder, original.face)
    eligible = conjunction(
        (
            compare_values('ne', holder, original.holder),
            compare_values('eq', identity, original.holder),
            compile_fragment(object_fragment(rule.fragment))(view),
        )
    )
    if eligible is not True:
        return eligible, None

    face = _face(original.face)
    abilities = original.abilities
    for conditional, change in ((False, rule.changes), (True, rule.creature_changes)):
        if not change:
            continue
        if conditional:
            creature = compile_fragment('t:creature')(face)
            if creature is None:
                return None, None
            if not creature:
                continue
        abilities = _apply(face, abilities, change, recipient, grants)
        if abilities is None:
            return None, None
    due = []
    for action in rule.entry:
        applies = compile_fragment(object_fragment(action.fragment))(face)
        if applies is None:
            return None, None
        if applies:
            due.append(action)
    route = (*original.route, (rule.issuer, rule.line, original.holder, holder))
    return True, Values(holder, face, abilities, route, tuple(due))
