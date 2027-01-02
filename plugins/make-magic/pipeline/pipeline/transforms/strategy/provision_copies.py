"""Static copy relationships retain the copy route and the owning declaration.

Entry and spell copy Events remain ordinary results. These provisions add only
copiable exceptions, current name relationships and optional target changes.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Annotated, Literal, cast

from pydantic import ConfigDict, Field

from pipeline.transforms.strategy import ability_participants as p
from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction
from pipeline.transforms.strategy.compiler_diagnostics import RuleViolation
from pipeline.transforms.strategy.graph_builder import CANONICAL

if TYPE_CHECKING:
    from pipeline.transforms.strategy.ability_contract import Ability
    from pipeline.transforms.strategy.ability_provisions import BoundProvision
    from pipeline.transforms.strategy.casting_payments import Assessment
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.event_evidence import Ability as Edge
    from pipeline.transforms.strategy.event_evidence import Observation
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

    model_config = ConfigDict(
        json_schema_extra={
            'examples': [
                {
                    'kind': 'copy-targets',
                    'clause': 'You may choose new targets for the copy.',
                    'copied': {'from': 'duplicate', 'role': 'copy', 'via': None},
                    'targets': 'inherited',
                    'optional': True,
                }
            ]
        }
    )
    kind: Literal['copy-targets']
    clause: p.Text
    copied: p.DirectRole[Literal['copy', 'action']] = Field(
        description=(
            'Name the copy role of spell-copied. Require success of that result in requires.'
            if CANONICAL
            else 'Name the copy role of spell-copied. Use the same result with role action in after.'
        )
    )
    targets: Annotated[list[p.ResultName], Field(min_length=1)] | Literal['inherited'] = Field(
        description="Use inherited for a selected spell. For a self-copy list the original spell's own target ids."
    )
    optional: bool


class ReturnOriginal(p.Closed):
    """After attempting to copy a spell, return the original stack object to its owner's hand."""

    model_config = ConfigDict(
        json_schema_extra={
            'examples': [
                {
                    'kind': 'return-original',
                    'clause': "return it to its owner's hand",
                    'original': {'from': 'duplicate', 'role': 'original', 'via': None},
                    'destination': 'hand',
                    'recipient': 'owner',
                }
            ]
        }
    )
    kind: Literal['return-original']
    clause: p.Text
    original: p.DirectRole[Literal['original']] = Field(
        description=(
            'Name the original role of the earlier spell-copied result. Only add a succeeded requirement '
            'when returning depends on successful copying.'
            if CANONICAL
            else 'Name the original role of the earlier spell-copied result. Leave after empty for ordinary sequence. '
            'Require that result with role action in after only if returning depends on successful copying.'
        )
    )
    destination: Literal['hand']
    recipient: Literal['owner']


type Rule = EntryCopyValues | SharedName | CopyTargets | ReturnOriginal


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
        if CANONICAL and not (ability.id and ability.source_clause):
            raise ValueError('Shared names require the quoted definition of the granted ability')
        result = _result(ability, rule.result, index)
        if not isinstance(result, ev.ObjectResult) or not isinstance(result.subject, p.Object):
            subject = getattr(result, 'subject', None)
            shape = subject.model_dump_json() if isinstance(subject, p.Ref) else getattr(subject, 'kind', 'absent')
            field = 'shared_name' if CANONICAL else 'provision'
            raise RuleViolation(
                'Shared names must narrow an existing object result',
                code='shared-name-object',
                expected=(
                    f'{field}.result names an earlier object Event result_id on this declaration. '
                    'Its subject must be a direct selector with subject.kind=object.'
                ),
                observed=f'{field}.result={rule.result}, event={getattr(result, "event", None)}, subject={shape}',
            )
    elif isinstance(rule, ReturnOriginal) or rule.targets == 'inherited':
        port = rule.original if isinstance(rule, ReturnOriginal) else rule.copied
        role = 'original' if isinstance(rule, ReturnOriginal) else 'copy'
        if port.role != role or not isinstance(port.origin, str) or port.via:
            raise ValueError('Expected the corresponding stack object of the copy action')
        copied = _result(ability, port.origin, index)
        owner = ability.effects[index]
        if (
            not isinstance(copied, ev.SpellCopy)
            or not isinstance(copied.original, p.Ref)
            or _self(copied.original)
            or not isinstance(owner, ev.RuleResult)
            or owner.rule != rule
            or owner.mode != copied.mode
        ):
            raise ValueError('Inherited choices and return require the selected spell copy action')
        if isinstance(rule, ReturnOriginal) and not owner.after:
            if owner.payment != copied.payment:
                raise ValueError('An independent return requires the same payment scope as the copy attempt')
        elif len(owner.after) != 1 or owner.after[0].origin != port.origin or owner.after[0].role != 'action':
            raise ValueError('Inherited choices and return require the selected spell copy action')
    else:
        if not isinstance(ability, ac.SpellAbility):
            raise ValueError('Copy targets require the original spell declaration')
        if rule.copied.role not in ('action', 'copy') or rule.copied.via or not isinstance(rule.copied.origin, str):
            raise ValueError('Copy targets must name the copy action or its stack copy')
        copied = _result(ability, rule.copied.origin, index)
        if not isinstance(copied, ev.SpellCopy) or not _self(copied.original):
            raise ValueError('Copy targets must copy this spell')
        if CANONICAL or rule.copied.role == 'copy':
            # Neither role establishes that the copy actually succeeded.
            owner = ability.effects[index] if 0 <= index < len(ability.effects) else None
            if (
                not isinstance(owner, ev.RuleResult)
                or owner.rule != rule
                or (CANONICAL and owner.mode != copied.mode)
                or len(owner.after) != 1
                or owner.after[0].origin != rule.copied.origin
                or owner.after[0].role != 'action'
                or not isinstance(copied.copy_result, p.Spell)
                or copied.copy_result.zone != 'stack'
            ):
                raise ValueError('Retargeting the copy requires its own copy action')
        targets = {
            target.id
            for target in ability.targets
            if isinstance(target, p.NamedParticipant)
            and target.targeting
            and (not CANONICAL or target.mode in (None, copied.mode))
        }
        named = set(rule.targets)
        if len(named) != len(rule.targets) or not named <= targets or (CANONICAL and named != targets):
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
    # Keep the selected occurrence separate from its printed deck position.
    _selection: tuple[str | None, str | None, int | None] | None = field(default=None, repr=False)


def _bound[T: Rule](bound: BoundProvision, graph: CompiledGraph, wanted: type[T]) -> T:
    if not isinstance(bound.rule, wanted):
        raise ValueError('Wrong copy provision kind')
    if not 0 <= bound.result_index < len(bound.declaration.effects):
        raise ValueError('Copy provision has no owning result')
    effect = bound.declaration.effects[bound.result_index]
    if getattr(effect, 'rule', None) != bound.rule:
        raise ValueError('Copy provision differs from its owning result')
    if not bound.belongs_to(graph):
        raise ValueError('Copy provision is not bound in this graph')
    validate(cast(Rule, bound.rule), bound.declaration, bound.result_index, ())
    if not any(edge.position == bound.position and edge.declaration == bound.declaration for edge in graph.abilities):
        raise ValueError('Copy provision does not belong to this graph')
    return cast(T, bound.rule)


def _same_route(owner: Edge, edge: Edge) -> bool:
    """Local result names can repeat across declarations, granted holders and trigger routes."""
    return (
        edge.declaration is owner.declaration
        and edge.source_id == owner.source_id
        and edge.action_id == owner.action_id
        and edge.route_index == owner.route_index
        and edge.mode == owner.mode
    )


def qualify_links(edge: Edge, earlier: list[Edge], candidates: list[Edge]) -> None:
    """A rejected qualifier cannot free its result. An attempted copy need not have succeeded."""
    from pipeline.transforms.strategy import ability_events as ev

    value = edge.printed_result
    rule = value.rule if isinstance(value, ev.RuleResult) else None
    if isinstance(rule, ReturnOriginal):
        if not any(
            _same_route(edge, source)
            and isinstance(attempt := source.printed_result, ev.SpellCopy)
            and attempt.result_id == rule.original.origin
            for source in earlier
        ):
            raise ValueError('Returning the original needs the selected spell of an admitted copy attempt')
    elif isinstance(rule, SharedName):
        if not edge.granted_by or not any(
            _same_route(edge, source)
            and isinstance(result := source.printed_result, ev.ObjectResult)
            and result.result_id == rule.result
            for source in earlier
        ):
            raise ValueError('Shared names require the admitted object result on the same grant')
    elif isinstance(value, ev.ObjectResult) and value.result_id and edge.declaration:
        for term in edge.declaration.effects:
            if not isinstance(term, ev.RuleResult) or not isinstance(term.rule, SharedName):
                continue
            if term.rule.result == value.result_id and not any(
                edge.granted_by and _same_route(edge, candidate) and candidate.printed_result is term
                for candidate in candidates
            ):
                raise ValueError('The named result requires its granted shared-name condition')


def _copy_grant(edges: Sequence[Edge], bound: BoundProvision) -> Edge | None:
    """Bind the exact admitted exception. A quoted definition alone cannot grant an ability."""
    rule = bound.rule
    if not isinstance(rule, EntryCopyValues):
        raise ValueError('Expected an entry copy')
    grant = _result(bound.declaration, rule.grant, bound.result_index)
    matches = [
        edge
        for edge in edges
        if _same_route(bound.edge, edge)
        and edge.printed_result is grant
        and edge.output
        and edge.output.event == 'ability-granted'
    ]
    return matches[0] if len(matches) == 1 else None


def exception_grant(graph: CompiledGraph, bound: BoundProvision, copied: Edge) -> Edge | None:
    """An added ability needs both admitted results of the same copy operation."""
    grant = _copy_grant(graph.abilities, bound)
    if (
        not grant
        or not _same_route(bound.edge, copied)
        or grant.after != (copied.branch,)
        or not all(graph._available(e) for e in (bound.edge, copied, grant))
    ):
        return None
    return grant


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
    selected = (identity, original_id, original.position) if original else None
    if not isinstance(rule.copied.origin, str):
        raise ValueError('Copy requires one named result')
    result = _result(bound.declaration, rule.copied.origin, bound.result_index)
    if not isinstance(result, ev.CreatureCopy):
        raise ValueError('Entry values require a creature copy')
    grant = exception_grant(graph, bound, copied)
    possible: bool | None = True if identity else None
    if not accept:
        possible = conjunction((possible, rule.optional))
    elif original is None:
        possible = conjunction((possible, None))
    elif identity and identity == original.identity:
        possible = False
    else:
        selector = entry_original(bound.declaration, result.original)
        # The entry choice uses the supplied object at selection time. A
        # resolution snapshot alone cannot replace that view of the original.
        possible = conjunction(
            (possible, _eligible(graph, copied, selector, original, {}, actor, context, at_selection=True))
        )
    ability = (
        grant.printed_result.granted_ability
        if grant and isinstance(grant.printed_result, ev.GrantResult) and accept and possible is not False
        else None
    )
    return CopyValues(possible, identity, original_id, ability, bound, copied, accept, selected)


def entry_proposal(graph: CompiledGraph, edge: Edge, pending: Observation) -> bool | None:
    """Check the face claimed by a copy result independently of the election.

    The original names a concrete graph object here. A modified selection
    snapshot cannot replace its printed values. Counters and status are
    claims on the copy operation alone, independent of other entry effects.
    """
    from pipeline.transforms.strategy import ability_events as ev
    from pipeline.transforms.strategy.entrant_copy import copiable_values
    from pipeline.transforms.strategy.fragments import compile_fragment
    from pipeline.transforms.strategy.participant_assignments import _side

    result = edge.printed_result
    if not isinstance(result, ev.CreatureCopy) or not edge.declaration:
        return True
    if not any(
        isinstance(bound.rule, EntryCopyValues)
        and _same_route(bound.edge, edge)
        and result.result_id == bound.rule.copied.origin
        for bound in graph.provisions
    ):
        return True
    identity = pending.facts.get('original')
    if identity == edge.object_id:
        return False
    if not isinstance(identity, str) or identity not in pending.objects:
        return None
    position = next((i for i in range(len(graph.sources)) if str(i) == identity), None)
    if position is None:
        return None
    proposed = (pending.resolution or {}).get(edge.object_id)
    values = copiable_values(proposed)
    printed = copiable_values(graph.card_at_rest(position))
    checks: list[bool | None] = [True if values else None]
    original = pending.objects[identity]
    selector = entry_original(edge.declaration, result.original)
    checks.append(compile_fragment(selector.fragment)(original))
    if 'zone' in original:
        checks.append(compare_values('eq', original['zone'], selector.zone))
    if 'controller' in original and not isinstance(selector.controller, p.Ref):
        checks.append(_side(selector.controller, original['controller'], pending.facts.get('actor')))
    if pending.trigger and edge.trigger:
        checks.append(pending.trigger.check(edge.trigger, holder=edge.object_id))
    for key, actual in values.items():
        expected = printed.get(key)
        if expected is None or actual is None:
            checks.append(None)
        elif key in ('power', 'toughness'):
            checks.append(str(actual) == str(expected))
        else:
            checks.append(actual == expected)
    for row in (pending.facts, proposed or {}):
        for key, default in (('tapped', False), ('counters', 0)):
            if key in row:
                checks.append(compare_values('eq', row[key], default, strict=True))
    return conjunction(checks)


def copied_face(graph: CompiledGraph, copied: CopyValues, holder: str) -> tuple[bool | None, dict]:
    """Bind an accepted exception to a subsequent copy of that exact holder."""
    from pipeline.transforms.strategy import ability_events as ev
    from pipeline.transforms.strategy.entrant_copy import copiable_values

    bound = copied.bound
    if not (
        copied.accepted
        and copied.identity == holder
        and isinstance(bound.rule, EntryCopyValues)
        and bound.belongs_to(graph)
        and any(edge is copied.copied for edge in graph.abilities)
        and _same_route(bound.edge, copied.copied)
        and copied.copied.printed_result
        and copied.copied.printed_result.result_id == bound.rule.copied.origin
    ):
        return False, {}
    if copied.possible is not True:
        return copied.possible, {}
    grant = _copy_grant(graph.abilities, bound)
    if not grant or not isinstance(grant.printed_result, ev.GrantResult) or not copied._selection:
        return None, {}
    if not all(graph._available(edge) for edge in (bound.edge, copied.copied, grant)):
        return None, {}
    entrant, original, position = copied._selection
    if (
        entrant != holder
        or copied.original_identity != original
        or grant.after != (copied.copied.branch,)
        or grant.printed_result.granted_ability != copied.ability
    ):
        return False, {}
    if not original:
        return None, {}
    parent = graph.copies.get(original)
    if parent:
        if not parent.supported(graph):
            return None, {}
        face = copiable_values(parent.values.face)
        face['abilities'] = [ref.id for ref in parent.values.abilities]
    elif position is not None:
        face = copiable_values(graph.card_at_rest(position))
    else:
        return None, {}
    face['abilities'] = [*face.get('abilities', ()), copied.ability]
    return True, face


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
    entry = _bound(copied.bound, graph, EntryCopyValues)
    if not any(edge is copied.copied for edge in graph.abilities):
        raise ValueError('Copy proof belongs to another graph')
    if copied.bound.position != bound.position or not copied.accepted or copied.possible is False or active is False:
        return False
    if not copied.copied.printed_result or copied.copied.printed_result.result_id != entry.copied.origin:
        raise ValueError('Expected the entry copy named by the grant')
    grant = exception_grant(graph, copied.bound, copied.copied)
    if grant is None:
        return None
    if grant.key != bound.edge.granted_by or copied.ability != bound.declaration.id:
        return False
    if not copied.identity or not candidate.identity or active is None or copied.possible is None:
        return None
    if copied.identity == candidate.identity:
        return False
    if not isinstance(rule, SharedName):
        raise ValueError('Wrong copy provision kind')
    result = _result(bound.declaration, rule.result, bound.result_index)
    edges = [edge for edge in graph.abilities if _same_route(bound.edge, edge) and edge.printed_result is result]
    if len(edges) != 1:
        return None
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


type Targets = dict[str, tuple[Member, ...]]
type Division = dict[str, tuple[int, ...]]


def stack_member(edge: Edge, identity: str | None) -> Member:
    """Bind the acting occurrence independently of the spell whose targets may change."""
    from pipeline.transforms.strategy import ability_contract as ac
    from pipeline.transforms.strategy.participant_assignments import Member

    kind = 'spell' if isinstance(edge.declaration, ac.SpellAbility) else 'ability'
    return Member(identity, kind, edge.position, zone='stack')


def _bind_targets(
    targets: Targets, known: dict[str, Member], *, previous: Targets | None = None, peer: Member | None = None
) -> Targets | None:
    """Keep occurrence identity across choices, even if a later snapshot omits the printing.

    Learn positions in selection order. A replacement cannot supply the
    original's evidence. Only a newly chosen peer needs its current zone
    and controller. A retained target can have left the battlefield.
    """
    from dataclasses import replace

    from pipeline.transforms.strategy.combat_events import _identity

    bound = {}
    for name, group in targets.items():
        members = []
        old = previous.get(name, ()) if previous is not None else ()
        for index, member in enumerate(group):
            if identity := _identity(member.identity):
                prior = known.get(identity)
                if prior is not None:
                    if prior.kind != member.kind:
                        return None
                    if prior.position is not None:
                        if member.position is None:
                            member = replace(member, position=prior.position)
                        elif member.position != prior.position:
                            return None
                retained = index < len(old) and old[index].identity == identity
                if peer is not None and identity == peer.identity and not retained:
                    if peer.zone is not None and member.zone not in (None, peer.zone):
                        return None
                    if peer.controller is not None and member.controller not in (None, peer.controller):
                        return None
                    member = replace(
                        member,
                        zone=peer.zone,
                        controller=peer.controller,
                        resolution=peer.resolution if peer.resolution is not None else member.resolution,
                    )
                known[identity] = member
            members.append(member)
        bound[name] = tuple(members)
    return bound


def check_retarget(
    graph: CompiledGraph,
    spell: Edge,
    *,
    original_identity: str | None,
    stack_identity: str | None,
    old: Targets,
    new: Targets | None,
    actor: str | None,
    original_actor: str | None,
    known: tuple[Member, ...] = (),
    current_peer: Member | None = None,
    division: Division | None = None,
    new_division: Division | None = None,
    context: PredicateContext | None = None,
    original_context: PredicateContext | None = None,
) -> bool | None:
    """Check changes against the original spell, preserving its mode, count and division.

    Use selection-time evidence for old targets, including targets that have
    since become illegal. Amounts follow their original slot and ordinal.
    """
    from pipeline.transforms.strategy import ability_contract as ac
    from pipeline.transforms.strategy import ability_events as ev
    from pipeline.transforms.strategy.ability_selection import is_targeting
    from pipeline.transforms.strategy.participant_assignments import PriorTargets, evaluate_participants

    if not isinstance(spell.declaration, ac.SpellAbility):
        raise ValueError('Target changes require an admitted spell')
    # The new controller can choose targets, never a replacement cast or X.
    if (
        context
        and context.announcement is not None
        and (not original_context or context.announcement is not original_context.announcement)
    ):
        return False
    slots = {slot.id for slot in spell.declaration.targets if slot.mode in (None, spell.mode) and is_targeting(slot)}
    if new is not None and (not slots or new.keys() != old.keys()):
        return False
    occurrences = (*known, stack_member(spell, original_identity), stack_member(spell, stack_identity))
    bindings = {m.identity: m for m in occurrences if m.identity}
    if current_peer is not None and current_peer.identity:
        bindings[current_peer.identity] = current_peer
    previous = _bind_targets(old, bindings)
    if previous is None:
        return False
    proposed = previous if new is None else _bind_targets(new, bindings, previous=previous, peer=current_peer)
    if proposed is None:
        return False
    if new_division is not None and new_division != division:
        return False
    for amounts in (division, new_division):
        for name, values in (amounts or {}).items():
            if name not in slots or name not in old or len(values) != len(old[name]):
                return False
            if any(type(amount) is not int or amount <= 0 for amount in values):
                return False
    # Only a literal amount directed to this divided group establishes its total.
    result = spell.printed_result
    if (
        division
        and isinstance(result, ev.DamageResult)
        and isinstance(result.amount, int)
        and isinstance(result.recipient, p.Ref)
        and not result.recipient.via
        and result.recipient.role in (None, 'subject')
        and isinstance(name := result.recipient.origin, str)
        and name in division
        and sum(division[name]) != result.amount
    ):
        return False
    return evaluate_participants(
        graph,
        spell,
        proposed,
        actor=actor,
        context=context,
        stack_identity=stack_identity,
        prior=PriorTargets(previous, original_identity, original_actor, original_context),
    ).possible


@dataclass(frozen=True)
class SelectedCopy:
    """A possible stack copy, optional target choice and separate original movement."""

    possible: bool | None
    copied: Edge
    spell: Edge
    copy: Member | None
    targets_valid: bool | None
    targets: Targets | None
    division: Division | None
    returned: str | None
    hand_owner: str | None
    card_in_hand: bool | None
    _adventure: CompiledGraph | None = field(default=None, init=False, repr=False, compare=False)


def _legal_original(
    graph: CompiledGraph,
    copied: Edge,
    slot: str,
    spell: Edge,
    selected: Member,
    original: Member,
    actor: str | None,
    stack_identity: str | None,
    context: PredicateContext | None,
) -> bool | None:
    """Recheck the selected occurrence before either instruction (CR 608.2b)."""
    from dataclasses import replace

    from pipeline.transforms.strategy.combat_events import _identity
    from pipeline.transforms.strategy.typed_guards import PredicateContext

    initial = graph.participants(
        copied, {slot: (selected,)}, actor=actor, context=context, stack_identity=stack_identity
    )
    checks = [
        initial.possible,
        compare_values('eq', original.position, spell.position),
        compare_values('eq', selected.position, spell.position),
        compare_values('eq', _identity(original.identity), _identity(selected.identity)),
        True if actor else None,
    ]
    if _identity(selected.owner) and _identity(original.owner):
        checks.append(selected.owner == original.owner)
    snapshot = original.resolution
    if snapshot is None and context and context.resolution and original.identity:
        snapshot = context.resolution.get(original.identity)
    if original.identity and snapshot is not None:
        # Do not fill gaps in a current snapshot from the printed card.
        context = context or PredicateContext({}, {})
        context = replace(context, objects={**context.objects, original.identity: snapshot})
        original = replace(original, position=None)
    if original is not selected:
        current = graph.participants(
            copied, {slot: (original,)}, actor=actor, context=context, stack_identity=stack_identity
        )
        checks.append(current.possible)
    return conjunction(checks)


def selected_copy(
    graph: CompiledGraph,
    copied: Edge,
    *,
    spell: Edge,
    original: Member,
    actor: str | None,
    stack_identity: str | None,
    copy_identity: str | None,
    old: Targets,
    selected: Member | None = None,
    new: Targets | None = None,
    division: Division | None = None,
    new_division: Division | None = None,
    original_is_card: bool | None = None,
    original_cast: Assessment | None = None,
    original_context: PredicateContext | None = None,
    context: PredicateContext | None = None,
) -> SelectedCopy:
    """Bind one selected spell to its actual action. No new cast or payment.

    Supply the original at resolution and, if different, its earlier selection.
    A copyable=False fact on that occurrence prevents only copying (CR 609.3).
    Without that field this tests the ordinary copy proposal. Explicit unknown
    evidence or a missing copy identity cannot establish a failed attempt.

    The controller of the copying effect owns the new spell. The selected
    spell retains its own owner. Missing owner evidence affects only the
    recipient, and a returned spell copy leaves no card in hand (CR 707.10a).
    """
    from pipeline.transforms.strategy import ability_contract as ac
    from pipeline.transforms.strategy import ability_events as ev
    from pipeline.transforms.strategy.combat_events import _identity
    from pipeline.transforms.strategy.participant_assignments import Member

    result = copied.printed_result
    if (
        not any(edge is copied for edge in graph.abilities)
        or not copied.output
        or copied.output.event != 'spell-copied'
        or not isinstance(result, ev.SpellCopy)
        or not isinstance(result.original, p.Ref)
        or _self(result.original)
        or not isinstance(result.original.origin, str)
        or not any(edge is spell for edge in graph.abilities)
        or not isinstance(spell.declaration, ac.SpellAbility)
    ):
        raise ValueError('Expected an admitted copy and the selected spell action in this graph')
    controller = _identity(actor)
    identity = _identity(copy_identity)
    legal = _legal_original(
        graph,
        copied,
        result.original.origin,
        spell,
        selected or original,
        original,
        controller,
        stack_identity,
        context,
    )
    adventure = CANONICAL and graph._outside_stack.get(spell.position, {}).get('adventure') is not None
    if adventure:
        from pipeline.transforms.strategy.adventure_rules import matches

        current = original.resolution
        if current is None and original.identity and context and context.resolution:
            current = context.resolution.get(original.identity)
        legal = conjunction((legal, matches(graph._cards[spell.position], current)))
    copyable = original.facts.get('copyable', True)
    # Only a known prohibition permits omitting the proposed copy occurrence.
    if copy_identity is not None or copyable is not False:
        legal = conjunction(
            (
                legal,
                compare_values('ne', identity, _identity(original.identity)),
                compare_values('ne', identity, _identity(stack_identity)),
            )
        )
    possible = conjunction((legal, copyable if isinstance(copyable, bool) else None))
    if legal is not True or not isinstance(copyable, bool):
        return SelectedCopy(possible, copied, spell, None, possible, None, None, None, None, None)

    choice = None
    move = None
    for bound in graph.provisions:
        if not _same_route(bound.edge, copied):
            continue
        # An ordinary sequence still names this attempt, even without a success receipt.
        if isinstance(bound.rule, ReturnOriginal) and bound.rule.original.origin == result.result_id:
            if not bound.edge.after or (possible is True and bound.edge.after == (copied.branch,)):
                move = _bound(bound, graph, ReturnOriginal)
        elif (
            isinstance(bound.rule, CopyTargets)
            and bound.rule.targets == 'inherited'
            and bound.rule.copied.origin == result.result_id
            and bound.edge.after == (copied.branch,)
        ):
            choice = _bound(bound, graph, CopyTargets)

    returned = original.identity if move else None
    owner = _identity(original.owner) if move else None
    card = original_is_card if move else None
    # The same spell can be copied and returned even when no physical
    # card backs it. A hand claim cannot override either occurrence view.
    if move and any(
        member.facts.get('copy') is True or member.facts.get('is_card') is False
        for member in (selected, original)
        if member is not None
    ):
        card = False
    if move and card is True and original_cast is not None:
        from pipeline.transforms.strategy.casting_payments import stack_exit

        # CR 702.34a changes only the original's destination. The copy and
        # its target choices are independent of the elected cast price.
        facts = original_context.facts if original_context else {}
        valid, exile = stack_exit(
            graph, original_cast, identity=original.identity, spell=spell.object_id, caster=facts.get('caster')
        )
        if valid is not True or facts.get('cast_id') != original.identity or facts.get('object') != spell.object_id:
            card = None
        elif exile:
            returned = owner = None
            card = False
    if possible is not True:
        return SelectedCopy(possible, copied, spell, None, possible, None, None, returned, owner, card)

    duplicate = Member(identity, 'spell', spell.position, controller, controller, 'stack')
    valid = check_retarget(
        graph,
        spell,
        original_identity=original.identity,
        stack_identity=identity,
        old=old,
        new=new,
        actor=controller,
        original_actor=(selected or original).controller,
        known=(stack_member(copied, stack_identity),),
        division=division,
        new_division=new_division,
        original_context=original_context,
        context=context,
    )
    if (new is not None and choice is None) or (new is None and choice is not None and not choice.optional):
        valid = False
    targets = old if new is None else new
    if adventure:
        from dataclasses import replace

        from pipeline.transforms.strategy.entrant_copy import copiable_values

        duplicate = replace(
            duplicate,
            facts={'copy': True, 'is_card': False},
            resolution=copiable_values(graph._cards[spell.position]),
        )
    receipt = SelectedCopy(
        possible,
        copied,
        spell,
        duplicate,
        valid,
        targets if valid is True else None,
        division if valid is True else None,
        returned,
        owner,
        card,
    )
    if adventure and valid is True:
        object.__setattr__(receipt, '_adventure', graph)
    return receipt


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
    if not isinstance(rule, CopyTargets) or rule.targets == 'inherited':
        raise ValueError('Use the selected spell to check inherited targets')
    if (
        not any(edge is copied for edge in graph.abilities)
        or not _same_route(bound.edge, copied)
        or (CANONICAL and bound.edge.after != (copied.branch,))
        or not copied.printed_result
        or copied.printed_result.result_id != rule.copied.origin
        or not copied.output
        or copied.output.event != 'spell-copied'
    ):
        raise ValueError('Retargeting requires the admitted copy of this spell')
    changed = new is not None
    verdict = compare_values('ne', original_identity, copy_identity)
    if set(old) != set(rule.targets) or (new is not None and set(new) != set(rule.targets)):
        raise ValueError('Target assignment must identify every referenced selection')
    from pipeline.transforms.strategy import ability_contract as ac
    from pipeline.transforms.strategy.participant_assignments import _count, stack_target

    if not isinstance(bound.declaration, ac.SpellAbility):
        raise ValueError('Copy targets require the original spell')
    selections = {
        selection.id: selection for selection in bound.declaration.targets if isinstance(selection, p.NamedParticipant)
    }
    for name, members in old.items():
        verdict = conjunction((verdict, _count(selections[name].count, members, None, {}, graph, context)))
        # Check the recorded target's identity and kind without rechecking its current eligibility.
        kinds = {option.kind for option in selections[name].options}
        for member in members:
            verdict = conjunction((verdict, member.kind in kinds, stack_target(original_identity, member)))
            if new is None:
                verdict = conjunction((verdict, stack_target(copy_identity, member)))
        if new is not None and len(members) != len(new[name]):
            verdict = False
    if any(not member.identity for members in old.values() for member in members):
        verdict = conjunction((verdict, None))
    if new is None:
        verdict = conjunction((verdict, rule.optional))
    elif CANONICAL and any(
        before.identity == after.identity for name in old for before, after in zip(old[name], new[name], strict=False)
    ):
        # A partial proposal keeps the retained occurrences at their original selection window.
        valid = check_retarget(
            graph,
            copied,
            original_identity=original_identity,
            stack_identity=copy_identity,
            old=old,
            new=new,
            actor=actor,
            original_actor=actor,
            context=context,
            original_context=context,
        )
        verdict = conjunction((verdict, valid))
    else:
        # Reuse the production participant evaluator. No selector is restated.
        selection = graph.participants(copied, new, actor=actor, context=context, stack_identity=copy_identity)
        verdict = conjunction((verdict, selection.possible))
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
        (i, value.rule)
        for i, value in enumerate(row.effects)
        if isinstance(value, ev.RuleResult) and isinstance(value.rule, SharedName)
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
    elif not isinstance(value.copy_result, p.Spell) or value.copy_result.zone != 'stack':
        raise ValueError('Spell copying requires a separate stack copy')
    kinds = {'object'} if isinstance(value, ev.CreatureCopy) else {'object', 'spell'}
    original = scope.single(value.original, kinds)
    copy = scope.single(value.copy_result, kinds)
    fields = copy.fields.copy()
    fields.pop('destination', None)
    guards = [*fields.pop('guards', ()), *(g.as_guard() for g in value.guards)]
    guards.extend(extra.pop('_copy_source_guards', ()))
    if isinstance(value, ev.SpellCopy):
        if paid := extra.pop('_paid_cast', None):
            if (
                not isinstance(value.original, p.Ref)
                or value.original.origin != 'trigger'
                or value.original.via
                or original.event != 'spell-cast'
                or fields['actor'] != 'you'
                or fields['fragment'] not in ('', paid.fragment)
            ):
                raise ValueError('The original must be the spell cast with this mana')
            fields['fragment'] = paid.fragment
        elif not _self(value.original):
            # The original supplies characteristics. Its controller is independent
            # of the player who puts the new spell on the stack (CR 707.10).
            if (
                not isinstance(value.original, p.Ref)
                or not isinstance(value.original.origin, str)
                or not original.selection
                or not original.single_target
                or original.kind != 'spell'
                or original.fields.get('origin') != 'stack'
                or fields['actor'] != 'you'
                or fields['fragment'] not in ('', original.fields['fragment'])
            ):
                raise ValueError('Expected one selected stack spell and a copy under your control')
            fields['fragment'] = original.fields['fragment']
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


def grant_origin(definition: Ability, edges: list[Edge]) -> Edge:
    """Only a surviving copy exception can grant its quoted definition."""
    from pipeline.transforms.strategy import ability_events as ev
    from pipeline.transforms.strategy.ability_provisions import bound

    candidates = []
    for term in bound(tuple(edges)):
        if not isinstance(term.rule, EntryCopyValues):
            continue
        edge = _copy_grant(edges, term)
        if edge is None or not isinstance(grant := edge.printed_result, ev.GrantResult):
            continue
        if grant.granted_ability != definition.id:
            continue
        if (
            definition.line != term.declaration.line
            or not definition.source_clause
            or '"' + definition.source_clause + '"' not in term.rule.clause
        ):
            raise ValueError('Copied definition must match the cited copiable exception')
        candidates.append(edge)
    if len(candidates) != 1:
        raise ValueError('Copied static definition needs one admitted entry-copy grant')
    return candidates[0]
