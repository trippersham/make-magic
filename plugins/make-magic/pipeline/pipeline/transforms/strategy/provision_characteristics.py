"""Source-bound characteristic setters without game-state or layer simulation.

Base power/toughness and creature subtype replacement remain separate dimensions.
Ordinary Events, including untap and haste grants, keep their existing results.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Self

from pydantic import Field, model_validator

from pipeline.transforms.strategy import ability_participants as p
from pipeline.transforms.strategy.cel_predicates import conjunction, covers
from pipeline.transforms.strategy.compiler_diagnostics import RuleViolation
from pipeline.transforms.strategy.fragments import compile_fragment, object_fragment

if TYPE_CHECKING:
    from pipeline.transforms.strategy.ability_contract import Ability
    from pipeline.transforms.strategy.ability_provisions import BoundProvision
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.event_evidence import Ability as Edge
    from pipeline.transforms.strategy.participant_assignments import CandidatePool, Member
    from pipeline.transforms.strategy.typed_guards import PredicateContext


class CharacteristicsControl(p.Closed):
    """Control changes to the acting player, independently of ownership."""

    kind: Literal['control']
    controller: Literal['you']


class CharacteristicsColors(p.Closed):
    """An exact color set replaces rather than supplements existing colors."""

    kind: Literal['colors']
    colors: list[Literal['W', 'U', 'B', 'R', 'G']] = Field(max_length=5)

    @model_validator(mode='after')
    def distinct(self) -> Self:
        if len(set(self.colors)) != len(self.colors):
            raise ValueError('Characteristic colors must be distinct')
        return self


class CharacteristicsCreatureTypes(p.Closed):
    """Replace creature subtypes only; other types and subtypes stay separate."""

    kind: Literal['creature-types']
    types: list[p.Text] = Field(min_length=1, max_length=32)

    @model_validator(mode='after')
    def distinct(self) -> Self:
        if any(not item.strip() for item in self.types) or len({s.casefold() for s in self.types}) != len(self.types):
            raise ValueError('Creature types must be nonempty and distinct')
        return self


class CharacteristicsBase(p.Closed):
    """A base setter does not consume counters or later additive modifiers."""

    kind: Literal['base-power-toughness']
    power: int
    toughness: int


class CharacteristicsAbilityLoss(p.Closed):
    """Layer-6 removal is separate from a base setter and ability grants."""

    kind: Literal['lose-all-abilities']


type CharacteristicsSetter = (
    CharacteristicsControl
    | CharacteristicsColors
    | CharacteristicsCreatureTypes
    | CharacteristicsBase
    | CharacteristicsAbilityLoss
)


class ParticipantChange(p.Closed):
    """A cited non-Event change on one selector or an existing named identity."""

    kind: Literal['characteristics']
    clause: p.Text
    subject: p.Object | p.DirectRef
    duration: Literal['end-of-turn', 'indefinite', 'while-source-on-battlefield']
    changes: list[CharacteristicsSetter] = Field(min_length=1, max_length=5)

    @model_validator(mode='after')
    def distinct(self) -> Self:
        if not self.clause.strip():
            raise ValueError('Characteristic clause cannot be whitespace')
        kinds = [change.kind for change in self.changes]
        if len(set(kinds)) != len(kinds):
            raise ValueError('One characteristic dimension cannot have competing setters')
        return self


Rule = ParticipantChange


def _reference(rule: Rule, ability: Ability, index: int) -> tuple[str, int | None]:
    """Resolve one earlier result to its declared object; never borrow a sibling."""
    from pipeline.transforms.strategy import ability_events as ev

    subject = rule.subject
    if (
        not isinstance(subject, p.Ref)
        or not isinstance(subject.origin, str)
        or subject.via
        or subject.role not in (None, 'subject')
    ):
        raise ValueError('Characteristics require one direct object identity')
    name = subject.origin
    slots = [s for s in getattr(ability, 'targets', ()) if s.id == name]
    if name == 'self':
        return name, None
    if len(slots) == 1:
        slot = slots[0]
        if slot.mode not in (None, ability.effects[index].mode) or any(o.kind != 'object' for o in slot.options):
            raise ValueError('Characteristic subject must be an object in this mode')
        return name, None
    if slots:
        raise ValueError('Characteristic participant identity is ambiguous')
    prior = [(n, e) for n, e in enumerate(ability.effects[:index]) if e.result_id == name]
    if len(prior) != 1:
        raise ValueError('Characteristic result must identify one earlier object')
    n, supplier = prior[0]
    if not isinstance(supplier, (ev.EntryResult, ev.ReturnToPlay)) or supplier.mode != ability.effects[index].mode:
        raise ValueError('Characteristic supplier must move the same object in this mode')
    underlying = getattr(supplier, 'subject', None)
    if (
        not isinstance(underlying, p.Ref)
        or not isinstance(underlying.origin, str)
        or underlying.via
        or underlying.role not in (None, 'subject')
    ):
        raise ValueError('Characteristic supplier lacks an identified original object')
    slots = [s for s in getattr(ability, 'targets', ()) if s.id == underlying.origin]
    if len(slots) != 1 or any(o.kind != 'object' for o in slots[0].options):
        raise ValueError('Characteristic supplier must preserve a declared object')
    if not any(op.origin == name and op.role in (None, 'action') and not op.via for op in ability.effects[index].after):
        raise ValueError('A changed returned object requires that exact result to succeed')
    return underlying.origin, n


def validate(rule: Rule, ability: Ability, index: int, lines: tuple[str, ...]) -> None:
    """Reject cross-mode identities, unsupported scopes and unbound result setters."""
    from pipeline.transforms.strategy import ability_contract as ac

    if not 0 <= index < len(ability.effects):
        raise ValueError('Characteristic effect index is outside its owning ability')
    effect = ability.effects[index]
    if getattr(effect, 'provision', None) != rule:
        raise ValueError('Characteristic rule does not belong to this effect')
    line = effect.line or ability.line
    if not 1 <= line <= len(lines) or rule.clause not in (ability.source_clause or lines[line - 1]):
        raise ValueError('Characteristic clause must cite its exact owning source')
    if rule.duration == 'while-source-on-battlefield' and not isinstance(ability, ac.StaticAbility):
        raise RuleViolation(
            'A source-qualified continuous change requires a static ability',
            code='characteristic-duration',
            expected='A characteristic change with duration=while-source-on-battlefield requires kind=static.',
            observed=f'kind={ability.kind!r}, duration={rule.duration!r}',
        )
    if isinstance(ability, ac.StaticAbility) and rule.duration != 'while-source-on-battlefield':
        raise ValueError('Static changes require their source to remain on the battlefield')
    if isinstance(rule.subject, p.Object):
        if not isinstance(ability, ac.StaticAbility) or rule.subject.zone != 'battlefield':
            raise ValueError('An inline characteristic selector requires a battlefield static ability')
        if rule.subject.destination is not None:
            raise ValueError('A characteristic selector cannot move its subject')
        compile_fragment(object_fragment(rule.subject.fragment))
        for guard in rule.subject.guards:
            guard.as_guard()
    else:
        _, prior = _reference(rule, ability, index)
        if (
            prior is not None
            and rule.duration == 'indefinite'
            and any(isinstance(change, CharacteristicsControl) for change in rule.changes)
        ):
            raise ValueError('Cite an entry controller on the move, separately from indefinite changes')
    if any(isinstance(change, CharacteristicsControl) for change in rule.changes) and isinstance(
        ability, ac.StaticAbility
    ):
        raise ValueError('This control setter requires a selected resolving action')


@dataclass(frozen=True)
class CharacteristicWitness:
    """A successful earlier result on the same source, route and participant identity."""

    edge: Edge
    members: tuple[Member, ...]
    satisfied: bool | None


@dataclass(frozen=True)
class CharacteristicDelta:
    """Independent setter dimensions; no final power or layer ordering is simulated."""

    controller: str | None = None
    colors: tuple[str, ...] | None = None
    creature_types: tuple[str, ...] | None = None
    base_power: int | None = None
    base_toughness: int | None = None
    abilities_removed: bool = False


@dataclass(frozen=True)
class CharacteristicProjection:
    """Eligibility under the owning action's activation, payment and cited conditions."""

    possible: bool | None
    bound: BoundProvision
    source: str
    members: tuple[str, ...]
    delta: CharacteristicDelta | None
    dependencies: tuple[Edge, ...]
    conditions: tuple[str, ...]
    conditional: Literal[True] = True


def _same_occurrence(left: Member, right: Member, *, moved: bool = False) -> bool:
    """Printed positions cannot replace an occurrence's named identity."""
    if left.kind != right.kind:
        return False
    if left.position is not None and right.position is not None and left.position != right.position:
        return False
    if not moved:
        for name in ('zone', 'controller', 'owner', 'token'):
            before, after = getattr(left, name), getattr(right, name)
            if before is not None and after is not None and before != after:
                return False
    return True


def project(
    graph: CompiledGraph,
    bound: BoundProvision,
    member: Member,
    *,
    source: Member,
    actor: str | None = None,
    assignments: Mapping[str, tuple[Member, ...]] | None = None,
    pools: Mapping[str, CandidatePool] | None = None,
    context: PredicateContext | None = None,
    witnesses: tuple[CharacteristicWitness, ...] = (),
    window: Literal['same-turn', 'later-turn'] | None = None,
) -> CharacteristicProjection:
    """Project a bound non-Event setter for one exact proposed occurrence.

    A positive answer is conditional on the owning action, not a claim that it
    resolved. Earlier moved-object setters additionally require their own typed
    result witness. Missing identities or duration evidence stay unknown.
    """
    from pipeline.transforms.strategy.participant_assignments import _eligible

    edge = bound.edge
    if not bound.belongs_to(graph) or not isinstance(bound.rule, Rule):
        raise ValueError('Characteristic rule must be an admitted provision in this graph')
    if source.identity != edge.object_id or source.position != edge.position or source.kind != 'object':
        raise ValueError('Characteristic source must identify the immutable owning holder')
    if source.controller and actor and source.controller != actor:
        raise ValueError('Characteristic actor must control the cited source')
    if any(type(w.satisfied) is not bool and w.satisfied is not None for w in witnesses):
        raise ValueError('Characteristic witness satisfaction is three-valued')
    rule = bound.rule
    effect = bound.declaration.effects[bound.result_index]
    assignments = assignments or {}
    tests: list[bool | None] = [None if not member.identity else member.kind == 'object']
    dependencies: list[Edge] = []
    identities: tuple[str, ...] = (member.identity,) if member.identity else ()
    if rule.duration == 'while-source-on-battlefield':
        tests.append(None if source.zone is None else source.zone == 'battlefield')
    elif rule.duration == 'end-of-turn':
        tests.append(None if window is None else window == 'same-turn')
    if isinstance(rule.subject, p.Object):
        tests.append(_eligible(graph, edge, rule.subject, member, assignments, actor, context))
    else:
        name, prior = _reference(rule, bound.declaration, bound.result_index)
        if name == 'self':
            tests.append(None if not member.identity else member.identity == edge.object_id)
        else:
            selected = assignments.get(name)
            tests.append(None if selected is None else covers((m.identity for m in selected), (member.identity,)))
            if selected is not None and member.identity:
                tests.extend(
                    _same_occurrence(chosen, member, moved=prior is not None)
                    for chosen in selected
                    if chosen.identity == member.identity
                )
            identities = tuple(m.identity for m in selected if m.identity) if selected is not None else ()
            assignment = graph.participants(edge, assignments, pools=pools, actor=actor, context=context)
            tests.append(assignment.possible)
        if prior is not None:
            tests.append(None if member.zone is None else member.zone == 'battlefield')
            matching = []
            for witness in witnesses:
                supplier = witness.edge
                if (
                    not any(supplier is candidate for candidate in graph.abilities)
                    or supplier.declaration is not bound.declaration
                    or supplier.source_id != edge.source_id
                    or supplier.route_index != edge.route_index
                    or supplier.result_index != prior
                    or supplier.mode != edge.mode
                ):
                    raise ValueError('Characteristic witness belongs to another source, result or route')
                matching.append(witness)
            if len(matching) > 1:
                raise ValueError('Characteristic prerequisite has competing witnesses')
            if not matching:
                tests.append(None)
            else:
                witness = matching[0]
                tests.extend((witness.satisfied, covers((m.identity for m in witness.members), (member.identity,))))
                tests.extend(
                    _same_occurrence(observed, member)
                    for observed in witness.members
                    if observed.identity == member.identity
                )
                dependencies.append(witness.edge)
    fields: dict = {}
    for change in rule.changes:
        if isinstance(change, CharacteristicsControl):
            tests.append(None if not actor or actor == 'either' else True)
            fields['controller'] = actor
        elif isinstance(change, CharacteristicsColors):
            fields['colors'] = tuple(change.colors)
        elif isinstance(change, CharacteristicsCreatureTypes):
            fields['creature_types'] = tuple(change.types)
        elif isinstance(change, CharacteristicsBase):
            fields.update(base_power=change.power, base_toughness=change.toughness)
        else:
            fields['abilities_removed'] = True
    possible = conjunction(tests)
    return CharacteristicProjection(
        possible,
        bound,
        edge.object_id,
        identities,
        CharacteristicDelta(**fields) if possible is True else None,
        tuple(dependencies),
        (*bound.declaration.conditions, *effect.conditions),
    )
