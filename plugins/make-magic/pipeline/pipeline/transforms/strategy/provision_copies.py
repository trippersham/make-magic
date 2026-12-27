"""Static copy relationships retain the copy route and the owning declaration.

Entry and spell copy Events remain ordinary results. These provisions add only
copiable exceptions, current name relationships and optional target changes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Literal, cast

from pydantic import Field

from pipeline.transforms.strategy import ability_participants as p
from pipeline.transforms.strategy.cel_predicates import conjunction
from pipeline.transforms.strategy.compiler_diagnostics import RuleViolation

if TYPE_CHECKING:
    from pipeline.transforms.strategy.ability_contract import Ability
    from pipeline.transforms.strategy.ability_provisions import BoundProvision
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.event_evidence import Ability as Edge
    from pipeline.transforms.strategy.participant_assignments import Member
    from pipeline.transforms.strategy.typed_guards import PredicateContext


class EntryCopyValues(p.Closed):
    """The existing copy and grant are one exception to an entry replacement."""

    kind: Literal['copy-values']
    clause: p.Text
    optional: bool
    copied: p.DirectRef
    grant: p.ResultName


class SharedName(p.Closed):
    """One existing result applies only to other objects sharing a current name."""

    kind: Literal['shared-name']
    clause: p.Text
    result: p.ResultName
    relative_to: p.DirectRef
    exclude_self: Literal[True]


class CopyTargets(p.Closed):
    """A copy can keep or replace the listed original target selections."""

    kind: Literal['copy-targets']
    clause: p.Text
    copied: p.DirectRef
    targets: Annotated[list[p.ResultName], Field(min_length=1)]
    optional: bool


type Rule = EntryCopyValues | SharedName | CopyTargets


def _self(value: object) -> bool:
    return isinstance(value, p.Ref) and value.origin == 'self' and value.role in (None, 'subject') and value.via is None


def _result(ability: Ability, name: str, before: int):
    found = [value for value in ability.effects[:before] if value.result_id == name]
    if len(found) != 1:
        raise ValueError('Copy provision requires one earlier named result')
    return found[0]


def entry_original(ability: Ability, original: p.EligibleObject | p.ObjectRef) -> p.EligibleObject:
    """Resolve one local choice without dropping restrictions on the chosen creature."""
    from pipeline.transforms.strategy import ability_contract as ac
    from pipeline.transforms.strategy.ability_selection import slot_bounds

    if isinstance(original, p.Ref):
        if (
            not isinstance(ability, ac.StaticSelection)
            or not ability.modifies
            or not ability.modifies.match.as_endpoint().is_battlefield_entry
            or ability.modifies.match.subject != 'self'
            or len(ability.targets) != 1
            or original.role not in (None, 'subject')
            or original.via is not None
        ):
            raise ValueError('Entry copy needs a direct choice on this entrant')
        slot = ability.targets[0]
        if (
            slot.id != original.origin
            or slot.targeting
            or slot.mode
            or slot.group_by
            or slot.distinct_from
            or slot_bounds(slot) != (1, 1)
            or not isinstance(slot.eligible, p.Object)
            or slot.eligible.destination is not None
            or isinstance(slot.eligible.controller, p.Ref)
        ):
            raise ValueError('Entry copy requires one independent original')
        original = slot.eligible
    if not isinstance(original, p.Object) or original.zone != 'battlefield':
        raise ValueError('Entry copy requires a battlefield original selector')
    return original


def validate(rule: Rule, ability: Ability, index: int, lines: tuple[str, ...]) -> None:
    """Reject identity changes, unrelated grants and newly invented selectors."""
    from pipeline.transforms.strategy import ability_contract as ac
    from pipeline.transforms.strategy import ability_events as ev

    if isinstance(rule, EntryCopyValues):
        if (
            not isinstance(ability, ac.StaticAbility)
            or ability.modifies is None
            or not ability.modifies.match.as_endpoint().is_battlefield_entry
            or ability.modifies.match.subject != 'self'
        ):
            raise ValueError('Copiable values require this entrant replacement')
        if rule.copied.role != 'copy' or rule.copied.via or not isinstance(rule.copied.origin, str):
            raise ValueError('Copiable values must name the copy role')
        copied = _result(ability, rule.copied.origin, index)
        grant = _result(ability, rule.grant, index)
        if not isinstance(copied, ev.CreatureCopy) or not _self(copied.copy_result):
            raise ValueError('Entry copy must preserve this entrant identity')
        entry_original(ability, copied.original)
        if (
            not isinstance(grant, ev.GrantResult)
            or grant.subject != rule.copied
            or not grant.granted_ability
            or grant.granted_keyword is not None
            or grant.inherit is not None
            or grant.until is not None
            or len(grant.after) != 1
            or grant.after[0].origin != rule.copied.origin
            or grant.after[0].role != 'action'
        ):
            raise ValueError('Copiable exception requires the same copy and its permanent ability grant')
    elif isinstance(rule, SharedName):
        if not isinstance(ability, ac.StaticAbility) or not _self(rule.relative_to):
            raise ValueError('Shared names require the active static holder')
        result = _result(ability, rule.result, index)
        if not isinstance(result, ev.ObjectResult) or not isinstance(result.subject, p.Object):
            subject = getattr(result, 'subject', None)
            shape = subject.model_dump_json() if isinstance(subject, p.Ref) else getattr(subject, 'kind', 'absent')
            raise RuleViolation(
                'Shared names must narrow an existing object result',
                code='shared-name-object',
                expected=(
                    'provision.result names an earlier object Event result_id on this declaration. '
                    'Its subject must be a direct selector with subject.kind=object.'
                ),
                observed=f'provision.result={rule.result}, event={getattr(result, "event", None)}, subject={shape}',
            )
    else:
        if not isinstance(ability, ac.SpellAbility):
            raise ValueError('Copy targets require the original spell declaration')
        if rule.copied.role not in ('action', 'copy') or rule.copied.via or not isinstance(rule.copied.origin, str):
            raise ValueError('Copy targets must name the copy action or its stack copy')
        copied = _result(ability, rule.copied.origin, index)
        if not isinstance(copied, ev.SpellCopy) or not _self(copied.original):
            raise ValueError('Copy targets must copy this spell')
        if rule.copied.role == 'copy':
            # Naming the stack object alone does not establish success of its action.
            owner = ability.effects[index] if 0 <= index < len(ability.effects) else None
            if (
                not isinstance(owner, ev.ProvisionResult)
                or owner.provision != rule
                or len(owner.after) != 1
                or owner.after[0].origin != rule.copied.origin
                or owner.after[0].role != 'action'
                or not isinstance(copied.copy_result, p.Spell)
                or copied.copy_result.zone != 'stack'
            ):
                raise ValueError('Retargeting the copy requires its own copy action')
        targets = {
            target.id: target
            for target in ability.targets
            if isinstance(target, p.NamedParticipant) and target.targeting
        }
        if len(set(rule.targets)) != len(rule.targets) or any(name not in targets for name in rule.targets):
            raise ValueError('Copy targets must reuse distinct original target declarations')


def shared_names(left: tuple[str, ...] | None, right: tuple[str, ...] | None) -> bool | None:
    """Current name sets can be empty. Missing name evidence stays unknown."""
    if left is None or right is None:
        return None
    if any(not isinstance(name, str) or not name for name in (*left, *right)):
        raise ValueError('Current names must be nonempty strings')
    return bool(set(left).intersection(right))


@dataclass(frozen=True)
class CopyValues:
    """A conditional copy retains its entrant identity and source-bound ability."""

    possible: bool | None
    identity: str | None
    original_identity: str | None
    ability: str | None
    bound: BoundProvision
    copied: Edge
    accepted: bool


def _bound[T: Rule](bound: BoundProvision, graph: CompiledGraph, wanted: type[T]) -> T:
    if not isinstance(bound.rule, wanted):
        raise ValueError('Wrong copy provision kind')
    if not 0 <= bound.result_index < len(bound.declaration.effects):
        raise ValueError('Copy provision has no owning result')
    effect = bound.declaration.effects[bound.result_index]
    if getattr(effect, 'provision', None) != bound.rule:
        raise ValueError('Copy provision differs from its owning result')
    if not bound.belongs_to(graph):
        raise ValueError('Copy provision is not bound in this graph')
    validate(cast(Rule, bound.rule), bound.declaration, bound.result_index, ())
    if not any(edge.position == bound.position and edge.declaration == bound.declaration for edge in graph.abilities):
        raise ValueError('Copy provision does not belong to this graph')
    return cast(T, bound.rule)


def copy_values(
    bound: BoundProvision,
    graph: CompiledGraph,
    copied: Edge,
    *,
    entrant: Member,
    original: Member | None,
    accept: bool,
    actor: str | None = None,
    context: PredicateContext | None = None,
) -> CopyValues:
    """Bind the existing entry-copy Event and its permanent copiable exception.

    The verdict is conditional on this entrant's cited entry replacement. No
    entry or copy occurs merely because the proposed assignment is eligible.
    """
    from pipeline.transforms.strategy import ability_events as ev
    from pipeline.transforms.strategy.participant_assignments import _eligible

    rule = _bound(bound, graph, EntryCopyValues)
    if not isinstance(rule, EntryCopyValues):
        raise ValueError('Wrong copy provision kind')
    if (
        not any(edge is copied for edge in graph.abilities)
        or copied.position != bound.position
        or copied.declaration != bound.declaration
        or not copied.printed_result
        or copied.printed_result.result_id != rule.copied.origin
        or not copied.output
        or copied.output.event != 'creature-copied'
        or entrant.position != bound.position
        or entrant.kind != 'object'
    ):
        raise ValueError('Entry copy route belongs to another source')
    identity = entrant.identity
    original_id = original.identity if original else None
    if not isinstance(rule.copied.origin, str):
        raise ValueError('Copy requires one named result')
    result = _result(bound.declaration, rule.copied.origin, bound.result_index)
    if not isinstance(result, ev.CreatureCopy):
        raise ValueError('Entry values require a creature copy')
    grant = _result(bound.declaration, rule.grant, bound.result_index)
    possible: bool | None = True if identity else None
    if not accept:
        possible = conjunction((possible, rule.optional))
    elif original is None:
        possible = conjunction((possible, None))
    elif identity and identity == original.identity:
        possible = False
    else:
        selector = entry_original(bound.declaration, result.original)
        possible = conjunction((possible, _eligible(graph, copied, selector, original, {}, actor, context)))
    ability = getattr(grant, 'granted_ability', None) if accept and possible is not False else None
    return CopyValues(possible, identity, original_id, ability, bound, copied, accept)


def namesake(
    bound: BoundProvision,
    graph: CompiledGraph,
    copied: CopyValues,
    candidate: Member,
    *,
    holder_names: tuple[str, ...] | None,
    candidate_names: tuple[str, ...] | None,
    active: bool | None,
    actor: str | None = None,
    context: PredicateContext | None = None,
) -> bool | None:
    """Check one existing result on the accepted copy's active added ability."""
    from pipeline.transforms.strategy import ability_events as ev

    rule = _bound(bound, graph, SharedName)
    _bound(copied.bound, graph, EntryCopyValues)
    if not any(edge is copied.copied for edge in graph.abilities):
        raise ValueError('Copy proof belongs to another graph')
    if copied.bound.position != bound.position or copied.ability != bound.declaration.id:
        return False
    if not copied.accepted or copied.possible is False or active is False:
        return False
    if not copied.identity or not candidate.identity or active is None or copied.possible is None:
        return None
    if copied.identity == candidate.identity:
        return False
    if not isinstance(rule, SharedName):
        raise ValueError('Wrong copy provision kind')
    edges = [
        edge
        for edge in graph.abilities
        if edge.position == bound.position
        and edge.declaration == bound.declaration
        and edge.printed_result
        and edge.printed_result.result_id == rule.result
    ]
    if len(edges) != 1:
        raise ValueError('Shared name result is not admitted on this holder')
    result = _result(bound.declaration, rule.result, bound.result_index)
    if not isinstance(result, ev.ObjectResult):
        raise ValueError('Namesake requires an object result')
    if not isinstance(result.subject, p.Object):
        raise ValueError('Namesake result requires an object selector')
    return conjunction(
        (
            shared_names(holder_names, candidate_names),
            _namesake_eligible(graph, edges[0], result.subject, candidate, copied.identity, actor, context),
        )
    )


def _namesake_eligible(graph, edge, subject, candidate, holder_identity, actor, context):
    """Evaluate existing selectors with the actual copied holder identity.

    Deck positions supply printed characteristics. They never replace the
    distinct occurrence identities used by guards on this copied holder.
    """
    from pipeline.transforms.strategy.fragments import compile_fragment, object_fragment
    from pipeline.transforms.strategy.participant_assignments import _member_card, _side
    from pipeline.transforms.strategy.typed_guards import PredicateContext

    if candidate.kind != 'object':
        return False
    objects = dict(context.objects) if context else {}
    objects[candidate.identity] = _member_card(graph, candidate)
    resolution = dict(context.resolution or {}) if context else {}
    if candidate.resolution is not None:
        resolution[candidate.identity] = candidate.resolution
    facts = {
        **(context.facts if context else {}),
        **candidate.facts,
        'object': candidate.identity,
        'source': holder_identity,
        'object_controller': candidate.controller,
        'object_owner': candidate.owner,
    }
    if actor is not None:
        facts['actor'] = actor
    bound = PredicateContext(
        facts,
        objects,
        resolution,
        context.cause if context else None,
        edge.source_id,
        context.trigger if context else None,
    )
    snapshot = objects if subject.snapshot == 'objects' else resolution
    tests = [
        _side(subject.controller, candidate.controller, actor),
        compile_fragment(object_fragment(subject.fragment))(snapshot.get(candidate.identity, {})),
    ]
    if subject.zone is not None:
        tests.append(None if candidate.zone is None else candidate.zone == subject.zone)
    if subject.token is not None:
        tests.append(None if candidate.token is None else candidate.token is subject.token)
    tests.extend(guard.as_guard().check(facts, objects, resolution, context=bound) for guard in subject.guards)
    return conjunction(tests)


@dataclass(frozen=True)
class CopyTargetChoice:
    """Changing a copy's targets creates no cast and retains the copy dependency."""

    possible: bool | None
    bound: BoundProvision
    copied: Edge
    original_identity: str | None
    copy_identity: str | None
    changed: bool


def retarget(
    bound: BoundProvision,
    graph: CompiledGraph,
    copied: Edge,
    *,
    original_identity: str | None,
    copy_identity: str | None,
    old: dict[str, tuple[Member, ...]],
    new: dict[str, tuple[Member, ...]] | None,
    actor: str | None = None,
    context: PredicateContext | None = None,
) -> CopyTargetChoice:
    """Retain old targets or check new choices with the same original selectors.

    The copy and all its cited conditions remain prerequisites. Keeping a target
    does not reselect it, so this query does not recheck an old target's legality.
    """
    rule = _bound(bound, graph, CopyTargets)
    if not isinstance(rule, CopyTargets):
        raise ValueError('Wrong copy provision kind')
    if (
        not any(edge is copied for edge in graph.abilities)
        or copied.position != bound.position
        or copied.declaration != bound.declaration
        or not copied.printed_result
        or copied.printed_result.result_id != rule.copied.origin
        or not copied.output
        or copied.output.event != 'spell-copied'
    ):
        raise ValueError('Retargeting requires the admitted copy of this spell')
    changed = new is not None
    verdict: bool | None = True
    if not original_identity or not copy_identity:
        verdict = None
    elif original_identity == copy_identity:
        verdict = False
    if set(old) != set(rule.targets) or (new is not None and set(new) != set(rule.targets)):
        raise ValueError('Target assignment must identify every referenced selection')
    from pipeline.transforms.strategy import ability_contract as ac
    from pipeline.transforms.strategy.participant_assignments import _count

    if not isinstance(bound.declaration, ac.SpellAbility):
        raise ValueError('Copy targets require the original spell')
    selections = {
        selection.id: selection for selection in bound.declaration.targets if isinstance(selection, p.NamedParticipant)
    }
    for name, members in old.items():
        verdict = conjunction((verdict, _count(selections[name].count, members, None, {}, graph, context)))
        if new is not None and len(members) != len(new[name]):
            verdict = False
    if any(not member.identity for members in old.values() for member in members):
        verdict = conjunction((verdict, None))
    if new is None:
        verdict = conjunction((verdict, rule.optional))
    else:
        # Reuse the production participant evaluator. No selector is restated.
        verdict = conjunction((verdict, graph.participants(copied, new, actor=actor, context=context).possible))
    return CopyTargetChoice(verdict, bound, copied, original_identity, copy_identity, changed)


def static_definition(row: Ability, lines: list[str]) -> bool:
    """Admit a quoted static definition with a typed current-name restriction."""
    from pipeline.transforms.strategy import ability_contract as ac
    from pipeline.transforms.strategy import ability_events as ev

    if not isinstance(row, ac.StaticAbility) or not row.id or not row.source_clause:
        return False
    if row.modifies or row.payments or row.choices or row.requires:
        return False
    if not 0 < row.line <= len(lines) or '"' + row.source_clause + '"' not in lines[row.line - 1]:
        raise ValueError('Copied static definition requires its exact quoted source')
    rules = [
        (i, value.provision)
        for i, value in enumerate(row.effects)
        if isinstance(value, ev.ProvisionResult) and isinstance(value.provision, SharedName)
    ]
    if not rules:
        return False
    for index, rule in rules:
        validate(rule, row, index, tuple(lines))
    return True


def lower_copy(value, scope, extra):
    """Project the copy port while retaining the original selector in its declaration."""
    from pipeline.transforms.strategy import ability_events as ev
    from pipeline.transforms.strategy.card_rules import Endpoint
    from pipeline.transforms.strategy.instructions import Effect

    if isinstance(value, ev.CreatureCopy):
        if (
            not _self(value.copy_result)
            or not isinstance(value.original, p.Object)
            or value.original.zone != 'battlefield'
        ):
            raise ValueError('Entry copying requires this entrant and a battlefield original selector')
    elif not _self(value.original) or not isinstance(value.copy_result, p.Spell) or value.copy_result.zone != 'stack':
        raise ValueError('Spell copying requires this spell and a separate stack copy')
    kinds = {'object'} if isinstance(value, ev.CreatureCopy) else {'object', 'spell'}
    scope.single(value.original, kinds)
    copy = scope.single(value.copy_result, kinds)
    fields = copy.fields.copy()
    fields.pop('destination', None)
    guards = [*fields.pop('guards', ()), *(g.as_guard() for g in value.guards)]
    guards.extend(extra.pop('_copy_source_guards', ()))
    if isinstance(value, ev.SpellCopy):
        fields['origin'] = 'stack'
    fields['guards'] = guards
    return Effect(output=Endpoint(event=value.event, **fields), **extra), ()


def copy_supplies(value, scope, key):
    """Expose distinct original and copy roles on one successful copy action."""
    from dataclasses import replace

    from pipeline.transforms.strategy import ability_events as ev

    kinds = {'object'} if isinstance(value, ev.CreatureCopy) else {'object', 'spell'}
    original = scope.single(value.original, kinds)
    copied = scope.single(value.copy_result, kinds)
    copied = replace(
        copied,
        kind='object' if isinstance(value, ev.CreatureCopy) else 'spell',
        fields={**copied.fields, 'origin': 'battlefield' if isinstance(value, ev.CreatureCopy) else 'stack'},
        role='copy',
        receipt=key,
        event=value.event,
    )
    original = replace(original, role='original', receipt=key, event=value.event)
    return [copied, original]


def grant_origin(doc, definition, edges):
    """Bind a quoted copied definition to one admitted grant on the same entrant."""
    from pipeline.transforms.strategy import ability_events as ev

    candidates = []
    for ability in doc.abilities:
        for index, value in enumerate(ability.effects):
            if not isinstance(value, ev.ProvisionResult) or not isinstance(value.provision, EntryCopyValues):
                continue
            rule = cast(EntryCopyValues, value.provision)
            validate(rule, ability, index, ())
            grant = _result(ability, rule.grant, index)
            if not isinstance(grant, ev.GrantResult):
                raise ValueError('Copy exception requires a grant')
            if grant.granted_ability != definition.id:
                continue
            if (
                definition.line != ability.line
                or not definition.source_clause
                or '"' + definition.source_clause + '"' not in value.provision.clause
            ):
                raise ValueError('Copied definition must match the cited copiable exception')
            candidates.extend(
                edge
                for edge in edges
                if edge.declaration == ability
                and edge.printed_result == grant
                and edge.output
                and edge.output.event == 'ability-granted'
            )
    if len(candidates) != 1:
        raise ValueError('Copied static definition needs one admitted entry-copy grant')
    return candidates[0]
