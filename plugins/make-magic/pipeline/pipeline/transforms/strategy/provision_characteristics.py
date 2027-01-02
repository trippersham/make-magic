"""Source-bound characteristic setters without game-state or layer simulation.

Base power/toughness and creature subtype replacement remain separate dimensions.
Ordinary Events, including untap and haste grants, keep their existing results.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal, Self

from pydantic import Field, model_validator

from pipeline.transforms.strategy import ability_participants as p
from pipeline.transforms.strategy.cel_predicates import conjunction, covers
from pipeline.transforms.strategy.compiler_diagnostics import RuleViolation
from pipeline.transforms.strategy.fragments import compile_fragment, object_fragment

if TYPE_CHECKING:
    from pipeline.transforms.strategy.ability_contract import Ability
    from pipeline.transforms.strategy.ability_provisions import BoundProvision
    from pipeline.transforms.strategy.card_rules import Endpoint
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.event_evidence import Ability as Edge
    from pipeline.transforms.strategy.event_evidence import Observation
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
    if getattr(effect, 'rule', None) != rule:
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


def _same_occurrence(left: Member, right: Member, *, moved: bool = False, returned: bool = False) -> bool:
    """Printed positions cannot replace an occurrence's named identity."""
    if left.kind != right.kind:
        return False
    if left.position is not None and right.position is not None and left.position != right.position:
        return False
    if not moved:
        # A battlefield occurrence keeps its identity through a change of control.
        for name in ('zone', 'owner', 'token') if returned else ('zone', 'owner', 'token', 'controller'):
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
                    _same_occurrence(observed, member, returned=True)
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


def _entry_type_line(entrant: dict, types: tuple[str, ...] | None) -> str | None:
    """Replace only creature subtypes, retaining the other types on a mixed permanent."""
    from pipeline.transforms.strategy.tribes import _CREATURE_TYPES_BY_LOWER, _MAX_SPAN

    if not types or compile_fragment('t:creature')(entrant) is not True:
        return None
    if any(t.lower() not in _CREATURE_TYPES_BY_LOWER for t in types):
        return None
    head, _, tail = entrant['type_line'].partition('—')
    words = tail.split()
    kept = []
    i = 0
    while i < len(words):
        for size in range(min(_MAX_SPAN, len(words) - i), 0, -1):
            if ' '.join(words[i : i + size]).lower() in _CREATURE_TYPES_BY_LOWER:
                i += size
                break
        else:
            kept.append(words[i])
            i += 1
    return f'{head.rstrip()} — {" ".join((*kept, *types))}'


def _returned_types(
    graph: CompiledGraph, move: Edge, seen: Observation, bound: BoundProvision, entrant: dict
) -> tuple[str, ...] | None:
    """A completed return witnesses only its own named result on this route."""
    from pipeline.transforms.strategy.participant_assignments import Member

    effect = bound.declaration.effects[bound.result_index]
    evidence = seen.participants
    if (
        seen.completed is not True
        or not evidence
        or evidence.edge is not move
        or not graph._available(bound.edge)
        or effect.payment
        or effect.conditions
        or effect.guards
        or effect.check
        or effect.requires
    ):
        return None
    dependencies = graph.dependency_roles(bound.edge).get('after', ())
    if len(dependencies) != 1 or dependencies[0] is not move:
        return None
    assert isinstance(bound.rule, Rule)
    name, prior = _reference(bound.rule, bound.declaration, bound.result_index)
    if prior != move.result_index:
        return None
    selected = [m for m in evidence.assignments.get(name, ()) if m.identity == seen.facts.get('object')]
    if len(selected) != 1:
        return None
    body = replace(
        selected[0], zone='battlefield', controller=move.controller_on_entry(evidence.actor), resolution=entrant
    )
    result = project(
        graph,
        bound,
        body,
        source=Member(move.object_id, 'object', move.position),
        actor=evidence.actor,
        assignments=evidence.assignments,
        pools=evidence.pools,
        context=seen.context(),
        witnesses=(CharacteristicWitness(move, (body,), seen.completed),),
    )
    return result.delta.creature_types if result.delta else None


def return_view(
    graph: CompiledGraph, move: Edge, proposed: Observation, seen: Observation, listener: Endpoint
) -> Observation:
    """A linked characteristic setter applies as the card enters (CR 611.2e).

    Only the listener sees the changed subtype. The returning card, the
    selection and the successful receipt retain their copiable values.
    """
    from pipeline.transforms.strategy import ability_events as ev
    from pipeline.transforms.strategy.fragments import _tokens
    from pipeline.transforms.strategy.payment_receipts import same_evidence
    from pipeline.transforms.strategy.tribes import _CREATURE_TYPES_BY_LOWER

    result = move.printed_result
    obj = seen.facts.get('object')
    if not move.declaration or not result or not result.result_id or not isinstance(obj, str):
        return seen
    # A missing subtype assignment cannot obscure a plain artifact or land listener.
    if not listener.guards and not any(
        term.removeprefix('-').startswith(('t:', 'type:')) and term.partition(':')[2] in _CREATURE_TYPES_BY_LOWER
        for term in _tokens(listener.fragment)
    ):
        return seen
    # A declaration can identify a missing setter. Only a surviving bound
    # provision can establish its value, even on an otherwise identical route.
    linked = [
        effect.rule
        for effect in move.declaration.effects
        if isinstance(effect, ev.RuleResult)
        and isinstance(effect.rule, Rule)
        and isinstance(effect.rule.subject, p.Ref)
        and effect.rule.subject.origin == result.result_id
        and any(isinstance(c, CharacteristicsCreatureTypes) for c in effect.rule.changes)
    ]
    if not linked:
        return seen
    snapshot = seen.resolution if seen.resolution is not None else seen.objects
    entrant = snapshot.get(obj)
    if not entrant:
        return seen
    candidates = [
        b
        for b in graph.provisions
        if b.rule is linked[0]
        and b.declaration is move.declaration
        and b.edge.source_id == move.source_id
        and b.edge.action_id == move.action_id
        and b.edge.route_index == move.route_index
        and b.edge.mode == move.mode
        and b.edge.payment_id == move.payment_id
    ]
    types = None
    if len(linked) == len(candidates) == 1 and same_evidence(proposed, replace(seen, completed=False)):
        types = _returned_types(graph, move, seen, candidates[0], entrant)
    view = {**snapshot, obj: {**entrant, 'type_line': _entry_type_line(entrant, types)}}
    return replace(seen, resolution=view) if seen.resolution is not None else replace(seen, objects=view)
