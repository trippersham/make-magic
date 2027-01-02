"""Bind a copy's printed actions to its recipient without creating another deck card."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from pipeline.transforms.strategy.event_evidence import Ability, AbilityKey, ActionId

if TYPE_CHECKING:
    from pipeline.transforms.strategy.card_rules import Endpoint
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.copy_values import Values
    from pipeline.transforms.strategy.participant_assignments import Member
    from pipeline.transforms.strategy.provision_copies import CopyValues
    from pipeline.transforms.strategy.token_derivation import Token
    from pipeline.transforms.strategy.typed_guards import PredicateContext


@dataclass(frozen=True)
class CopySource:
    """The supplier and admitted operations behind one copy, including its added abilities."""

    original: str
    recipient: str
    supplier: Ability
    inputs: tuple[Ability, ...]
    outputs: tuple[Ability, ...]
    values: Values
    token: Token | None = None
    parent: CopySource | None = None
    original_maker: Ability | None = None

    def supported(self, graph: CompiledGraph) -> bool:
        """An evidence-removal view cannot borrow a surviving port from another route."""
        # The retained parent is the particular selection that supplied this copy.
        # Do not follow a new chain reconstructed from mutable object positions.
        admitted = {id(e) for e in graph.abilities if e.key not in graph._withheld}
        prices = {id(p) for p in graph.payment_components}
        source: CopySource | None = self
        while source is not None:
            if (
                graph.copies.get(source.recipient) is not source
                or graph.copies.get(source.original) is not source.parent
            ):
                return False
            if not source._has_original(graph):
                return False
            for edge in (source.supplier, *source.inputs, *source.outputs):
                if id(edge) not in admitted or (edge.payment_component and id(edge) not in prices):
                    return False
            source = source.parent
        return True

    def _has_original(self, graph: CompiledGraph) -> bool:
        if self.original_maker and _ordinary_maker(graph, self.original) is not self.original_maker:
            return False
        if self.token:
            key = self.token.maker
            death = graph._observed
            if (
                graph._makers.get(key) is not self.supplier
                or not any(t is self.token for t in graph.tokens)
                or self.token.subject() != graph._subjects.get(key)
                or not death
                or death.facts.get('object') != self.original
                or death.objects.get(self.original) != graph._cards[int(self.original)]
                or not self.supplier.trigger
                or death.check(self.supplier.trigger, holder=self.supplier.object_id) is not True
            ):
                return False
        return True


def _rebind(port: Endpoint, token: Token | None) -> Endpoint:
    """Rebind 'self' to the new object. Preserve selectors on unrelated participants."""
    if port.subject != 'self':
        return port
    return port.model_copy(update={'token': token is not None, 'actor': token.actor if token else 'you'})


def _ordinary_maker(graph: CompiledGraph, identity: str) -> Ability | None:
    """Require the token's own creation route and definition, even on receipt replay."""
    token = next((t for t in graph.tokens if identity == f'token:{t.maker}'), None)
    if not token or token.original is not None or token.unresolved_rule or not token.card_id:
        return None
    maker = graph._makers.get(token.maker)
    if (
        not maker
        or maker.key != token.maker
        or not maker.output
        or maker.output.event != 'token-created'
        or maker.output.token_type != token.type_line
        or maker.rule == 'copy'
        or not any(e is maker for e in graph.abilities)
        or not graph._available(maker)
    ):
        return None
    if maker.holder:
        # expand_tokens admits one custom parent behind a predefined child.
        parent = graph._makers.get(maker.holder)
        if not parent or parent.holder or _ordinary_maker(graph, maker.object_id) is not parent:
            return None
    definition = next((d for d in graph.token_cards if d.card_id == token.card_id), None)
    if (
        not definition
        or definition.unsupported
        or definition.type_line != token.type_line
        or definition.subject() != graph._subjects.get(token.maker)
    ):
        return None
    return maker


_TARGET_PROPERTIES = ('shroud', 'hexproof', 'protection')


def _definition_edges(graph: CompiledGraph, identity: str) -> tuple[Ability, ...]:
    return tuple(
        e
        for e in graph.abilities
        if e.object_id == identity
        and e.oracle_id
        and not e.granted_by
        and (e.declaration or e.property_name in _TARGET_PROPERTIES or e.holder)
        and graph._available(e)
    )


def _printed(graph: CompiledGraph, identity: str, face: dict) -> Values:
    from pipeline.transforms.strategy.copy_values import Reference, printed

    refs = dict.fromkeys(
        Reference(e.oracle_id, str(e.source_id)) for e in _definition_edges(graph, identity) if e.oracle_id
    )
    return printed(identity, face, tuple(refs))


def _death_values(
    graph: CompiledGraph, supplier: Ability, token: Token, intrinsic: tuple[Ability, ...]
) -> Values | None:
    """Use the same projection for a creation exception and an entry exception.

    The current artifact has no creature stats. Its copiable face still carries
    the original definition, independently of what qualifies it for selection.
    """
    from pipeline.transforms.strategy.copy_values import CopyChanges, CopyRule, CopyTypes, Reference, project
    from pipeline.transforms.strategy.fragments import _CARD_TYPES

    if not (isinstance(token.original, int) and supplier.trigger and supplier.oracle_id and supplier.evidence):
        return None
    actions = {e.source_id for e in intrinsic if e.oracle_id == supplier.oracle_id}
    if len(actions) != 1:
        return None
    head, _, subtypes = token.type_line.partition(' — ')
    types = CopyTypes(
        operation='set',
        card_types=[t for t in head.split() if t.casefold() in _CARD_TYPES],
        subtypes=[subtypes] if subtypes else [],
    )
    rule = CopyRule(
        supplier.oracle_id,
        supplier.line,
        supplier.evidence,
        supplier.trigger.fragment,
        CopyChanges.granted('activation', types),
    )
    issuer = graph.card_at_rest(supplier.position)
    _, values = project(
        _printed(graph, str(token.original), graph._cards[token.original]),
        f'token:{token.maker}',
        token.subject(),
        rule,
        issuer,
        grants={'activation': Reference(supplier.oracle_id, str(next(iter(actions))))},
    )
    return values if values and values.face.get('type_line') == token.type_line else None


def bind_actions(
    graph: CompiledGraph,
    supplier: Ability,
    original: str,
    *,
    token: Token | None = None,
    values: Values | None = None,
    dependencies: tuple[Ability, ...] = (),
    original_maker: Ability | None = None,
) -> CompiledGraph:
    """Bind targeting restrictions and complete activations, excluding unrelated grants and derived results.

    A token's added activation and the original can share line numbers, costs and
    Event names. Scope each price by its definition *and* the receiving operation.
    """
    from pipeline.transforms.strategy.conditional_edges import Gap, _withhold_dependents

    recipient = f'token:{token.maker}' if token else supplier.object_id
    if recipient in graph.copies or original == recipient:
        raise ValueError('A copy requires a distinct unbound recipient')
    groups: dict[ActionId, list[Ability]] = defaultdict(list)
    missing: set[int] = set()
    for edge in graph.abilities:
        if edge.object_id != original or edge.kind != 'activated' or edge.granted_by or edge.key in graph._causes:
            continue
        if edge.payment_id is None:
            missing.add(edge.line)
        else:
            groups[edge.payment_id].append(edge)

    bound: dict[AbilityKey, Ability] = {}
    inputs: list[Ability] = []
    for edge in _definition_edges(graph, original):
        if (
            edge.property_name not in _TARGET_PROPERTIES
            or edge.keyword_rule != edge.property_name
            or edge.trigger
            or edge.conditions
            or not edge.action_id
        ):
            continue
        inputs.append(edge)
        bound[edge.key] = replace(
            edge,
            position=supplier.position,
            holder=token.maker if token else None,
            branch=f'copy:{edge.key}',
            card=graph._cards[supplier.position]['name'],
            copy_origin=supplier.key,
            action_id=((supplier.position, edge.line, f'copy:{supplier.branch}:{edge.key}'), edge.action_id[1]),
        )
    for price, edges in groups.items():
        origin = edges[0]
        parts = [e for e in edges if e.payment_component]
        if (
            not graph.complete_payment(price, parts)
            or not any(e.output and not e.payment_component for e in edges)
            or any(
                not graph._available(e)
                or e.declaration is not origin.declaration
                or e.trigger
                or e.created_by
                or e.after
                or e.from_results
                or e.trigger_from
                or e.choice_from
                for e in edges
            )
        ):
            missing.add(origin.line)
            continue
        scope: AbilityKey = supplier.position, origin.line, f'copy:{supplier.branch}:{origin.key}'
        action: ActionId = scope, price[1]
        for edge in edges:
            inputs.append(edge)
            bound[edge.key] = replace(
                edge,
                position=supplier.position,
                holder=token.maker if token else None,
                branch=f'copy:{edge.key}',
                card=graph._cards[supplier.position]['name'],
                source_clause=edge.source_clause or edge.evidence,
                output=_rebind(edge.output, token) if edge.output else None,
                copy_origin=supplier.key,
                action_id=action,
                payment_id=action,
            )

    added = tuple(bound.values())
    prices = tuple(p for p in added if p.payment_component)
    ports = tuple((bound[e.key], _rebind(p, token)) for e, p in graph._ordinary if e.key in bound)
    cards = list(graph._cards)
    resting = dict(graph._outside_stack)
    intrinsic: tuple[Ability, ...] = ()
    if values is not None:
        resting[supplier.position] = graph.card_at_rest(supplier.position)
        cards[supplier.position] = dict(values.face, oracle_id=supplier.oracle_id)
        # The accepted entry replaces printed abilities. Keep the cited entry
        # operation and its exceptions as evidence, and leave external grants alone.
        displaced = {
            a.key
            for a in graph.abilities
            if a.object_id == recipient and a.line and not a.granted_by and a is not supplier and a not in dependencies
        }
        if displaced:
            graph = _withhold_dependents(replace(graph, _withheld=graph._withheld | displaced))
            graph = replace(
                graph,
                abilities=tuple(a for a in graph.abilities if a.key not in displaced),
                payments=tuple(a for a in graph.payments if a.key not in displaced),
            )
    else:
        assert token
        intrinsic = tuple(
            a for a in graph.abilities if a.object_id == recipient and a.kind == 'activated' and not a.granted_by
        )
        values = _death_values(graph, supplier, token, intrinsic)
        if not values:
            return replace(
                graph, gaps=(*graph.gaps, Gap(supplier.position, 'unsupported', (supplier.line,), token.maker))
            )
    proof = CopySource(
        original,
        recipient,
        supplier,
        (*dependencies, *inputs),
        (*added, *intrinsic),
        values,
        token,
        graph.copies.get(original),
        original_maker,
    )
    gaps = graph.gaps
    if missing:
        gaps = (*gaps, Gap(supplier.position, 'unsupported', tuple(sorted(missing)), token.maker if token else None))
    return replace(
        graph,
        abilities=(*graph.abilities, *added),
        payments=(*graph.payments, *prices),
        _admitted_payments=(*graph._admitted_payments, *prices),
        _ordinary=(*graph._ordinary, *ports),
        _cards=tuple(cards),
        _outside_stack=resting,
        gaps=gaps,
        copies={**graph.copies, recipient: proof},
    )


@dataclass(frozen=True)
class EntryChoice:
    """Conditional view of one entry. A permitted decline retains the original graph."""

    possible: bool | None
    graph: CompiledGraph | None = None
    values: Values | None = None
    linked: CopyValues | None = None


def _original(graph: CompiledGraph, member: Member, maker: Ability | None) -> Values | None:
    """Read an admitted occurrence's copiable evidence, independently of a selection snapshot."""
    identity = member.identity
    if not identity:
        return None
    prior = graph.copies.get(identity)
    if prior:
        if not prior.supported(graph):
            return None
        return prior.values
    if member.position is None:
        return _printed(graph, identity, graph._subjects[maker.key]) if maker else None
    position = member.position
    if not 0 <= position < len(graph.cards) or any(g.position == position for g in graph.gaps):
        return None
    if graph.card_at_rest(position).get('adventure') and graph._cards[position].get('adventure') is None:
        # The selected inset supplies no battlefield definition (CR 716.4).
        return None
    return _printed(graph, identity, graph._cards[position])


def choose_entry(
    graph: CompiledGraph,
    supplier: Ability,
    original: Member | None,
    *,
    actor: str | None,
    accept: bool,
    context: PredicateContext | None,
) -> EntryChoice:
    """CR 707.2. Test the original at selection, inherit only its copiable characteristics."""
    from pipeline.transforms.strategy import ability_events as ev
    from pipeline.transforms.strategy import provision_copies as pc
    from pipeline.transforms.strategy.copy_values import CopyChanges, CopyRule, Reference, project
    from pipeline.transforms.strategy.graph_builder import CANONICAL
    from pipeline.transforms.strategy.participant_assignments import Member, _eligible

    if not CANONICAL:
        return EntryChoice(None)
    if not any(a is supplier for a in graph.abilities) or supplier.holder or not graph._available(supplier):
        raise ValueError('Copy choice requires an admitted entry operation')
    target = supplier.object_id
    replacement = supplier.replacement
    rule = replacement.declaration.replace if replacement else None
    link = next((b for b in graph.provisions if b.edge is supplier and isinstance(b.rule, pc.EntryCopyValues)), None)
    if isinstance(rule, ev.EntryCopy):
        if not replacement or not replacement.pending or replacement.pending.subject != 'self':
            return EntryChoice(False)
        # This query supplies a self-entry, with no extra origin, ordinal or occurrence evidence.
        match = rule.match
        if (
            match.guards
            or match.fragment
            or match.origin
            or match.token is not None
            or match.ordinal
            or match.actor not in ('you', 'either')
            or replacement.declaration.guards
            or supplier.conditions
        ):
            return EntryChoice(None)
        optional = rule.optional
    elif link and isinstance(link.rule, pc.EntryCopyValues):
        optional = link.rule.optional
    else:
        raise ValueError('Expected an entry copy modifier')
    if not accept:
        return EntryChoice(optional, graph if optional else None)
    if original is None or not original.identity:
        return EntryChoice(None)
    identity = original.identity
    token = graph.is_token_identity(identity)
    if (
        original.kind != 'object'
        or identity == target
        or target in graph.copies
        or (token and original.token is False)
        or (original.token is True and not token and (original.position is not None or identity in graph.copies))
        or (token and original.position is not None)
        or (original.position is not None and identity != str(original.position))
    ):
        return EntryChoice(False)
    maker = _ordinary_maker(graph, identity) if token and identity not in graph.copies else None
    current = _original(graph, original, maker)
    if current is None:
        return EntryChoice(None)
    if any(target in (source, recipient) for _, _, source, recipient in current.route):
        return EntryChoice(False)
    if original.zone != 'battlefield':
        return EntryChoice(None if original.zone is None else False)
    selection = context.objects.get(identity, current.face) if context else current.face
    card = graph.card_at_rest(supplier.position)
    if not supplier.oracle_id:
        return EntryChoice(None)
    linked = None
    grants: dict[str, Reference] = {}
    dependencies: tuple[Ability, ...] = ()
    if isinstance(rule, ev.EntryCopy):
        eligible = _eligible(graph, supplier, rule.original, original, {}, actor, context, at_selection=True)
        if eligible is not True:
            return EntryChoice(eligible)
        op = CopyRule(
            supplier.oracle_id,
            supplier.line,
            rule.clause,
            rule.original.fragment,
            rule.changes,
            rule.creature_changes,
            tuple(rule.entry),
        )
    else:
        assert link and isinstance(link.rule, pc.EntryCopyValues)
        copied = next(
            (
                a
                for a in graph.abilities
                if a.declaration is link.declaration
                and a.position == supplier.position
                and a.printed_result
                and a.printed_result.result_id == link.rule.copied.origin
            ),
            None,
        )
        if not copied or not graph._available(copied) or not isinstance(copied.printed_result, ev.CreatureCopy):
            return EntryChoice(None)
        grant = pc.exception_grant(graph, link, copied)
        if not grant:
            return EntryChoice(None)
        dependencies = (copied, grant)
        linked = pc.copy_values(
            link,
            graph,
            copied,
            entrant=Member(target, 'object', supplier.position),
            original=original,
            accept=True,
            actor=actor,
            context=context,
        )
        if linked.possible is not True or not linked.ability:
            return EntryChoice(False if linked.possible is False else None)
        selector = pc.entry_original(link.declaration, copied.printed_result.original)
        grants[link.rule.grant] = Reference(supplier.oracle_id, linked.ability)
        op = CopyRule(
            supplier.oracle_id, supplier.line, link.rule.clause, selector.fragment, CopyChanges.granted(link.rule.grant)
        )
    ok, values = project(current, target, card, op, card, selection=(identity, selection), grants=grants)
    if not values:
        return EntryChoice(ok)
    result = bind_actions(graph, supplier, identity, values=values, dependencies=dependencies, original_maker=maker)
    return EntryChoice(True, result, values, linked)
