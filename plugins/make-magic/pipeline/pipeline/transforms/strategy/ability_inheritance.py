"""Link a grant to the exiling permanent, the exiled card and the recipient (CR 607.2a).

Keep donated costs and effects on the original declaration. They are available
to the recipient only through this proof, never as new intrinsic abilities.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy import ability_participants as p
from pipeline.transforms.strategy.bindings import Guard
from pipeline.transforms.strategy.card_rules import Endpoint
from pipeline.transforms.strategy.compiler_diagnostics import RuleViolation
from pipeline.transforms.strategy.fragments import _CARD_TYPES, compile_fragment
from pipeline.transforms.strategy.instructions import InheritedGrantEffect

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pipeline.transforms.strategy.conditional_edges import ConditionalGraph, Path
    from pipeline.transforms.strategy.event_evidence import Ability


@dataclass(frozen=True, slots=True)
class InheritedActivation:
    """One possible loan of a printed action, conditional on the card remaining exiled."""

    grant: Ability
    exile: Ability
    recipient: Path
    results: tuple[Ability, ...]

    @property
    def donor(self) -> Ability:
        """One representative result names the common source and cost."""
        return self.results[0]


def inherited_grant(edge: Ability) -> ev.InheritedGrant | None:
    if (
        edge.output
        and edge.output.event == 'ability-granted'
        and isinstance(effect := edge.printed_result, ev.GrantResult)
    ):
        return effect.inherit
    return None


def _card_type(obj: p.Object) -> str:
    word = obj.fragment.casefold().removeprefix('t:')
    if (
        word not in _CARD_TYPES
        or obj.fragment.casefold() != 't:' + word
        or obj.guards
        or obj.destination
        or obj.snapshot != 'objects'
    ):
        raise ValueError('A linked grant requires an explicit type selector')
    return word


def admit_grant(action: ac.Ability, value: ev.GrantResult, extras: dict) -> InheritedGrantEffect:
    rule = value.inherit
    if (
        not isinstance(action, ac.StaticAbility)
        or action.modifies
        or action.requires
        or action.conditions
        or not rule
        or rule.kind != 'activated'
        or rule.source.origin != 'self'
        or rule.source.role
        or rule.source.via
        or value.granted_ability
        or value.granted_keyword
        or value.grant_amount
        or value.optional
        or value.until != 'while-source-applies'
        or value.guards
        or value.result_id
        or value.after
        or value.check
        or value.payment
    ):
        declaration = [key for key in ('modifies', 'requires', 'conditions') if getattr(action, key, None)]
        fields = (
            'granted_ability',
            'granted_keyword',
            'grant_amount',
            'optional',
            'guards',
            'result_id',
            'after',
            'check',
            'payment',
        )
        active = [key for key in fields if getattr(value, key)]
        source = rule.source.model_dump_json() if rule else 'absent'
        raise RuleViolation(
            'Require a continuous grant of linked activated abilities',
            code='inherited-grant-source',
            expected=(
                'kind=static with no declaration modifies, requires or conditions. inherit.kind=activated, '
                'inherit.source.from=self (the exiling holder), inherit.source.role=null, inherit.source.via=null, '
                'until=while-source-applies. granted_ability, granted_keyword, grant_amount, result_id and payment '
                'are null, optional is false or null, guards, after and check are empty.'
            ),
            observed=(
                f'kind={action.kind}, declaration fields={declaration}, inherit.kind={rule.kind if rule else None}, '
                f'inherit.source={source}, until={value.until}, active effect fields={active}'
            ),
        )
    eligible = rule.eligible
    holder = value.subject
    if (
        eligible.zone != 'exile'
        or eligible.token is not False
        or eligible.controller != 'either'
        or not isinstance(holder, p.Object)
        or holder.zone != 'battlefield'
        or holder.token is not None
        or holder.controller != 'you'
        or len(value.requires) != 1
        or not isinstance(value.requires[0], ev.RequiredEvent)
        or value.requires[0].window != 'on-holder'
    ):
        fields = {'kind', 'zone', 'controller', 'token', 'snapshot', 'origin', 'role', 'via'}
        requires = 'requires=[]' if not value.requires else f'requires count={len(value.requires)}'
        if len(value.requires) == 1:
            req = value.requires[0]
            requires = (
                f'requires[0].window={req.window}'
                if isinstance(req, ev.RequiredEvent)
                else f'requires[0].kind={req.kind}'
            )
        raise RuleViolation(
            'Require an exiled card and a counter on the recipient',
            code='inherited-grant-recipient',
            expected=(
                'inherit.eligible.zone=exile, inherit.eligible.token=false, inherit.eligible.controller=either. '
                'The recipient has subject.kind=object, subject.zone=battlefield, subject.token=null, '
                'subject.controller=you. Both selectors use snapshot=objects and guards=[]. '
                'The effect has exactly one requires entry with requires[0].window=on-holder, '
                'requires[0].endpoint.event=counter-placed and requires[0].endpoint.subject=self.'
            ),
            observed=(
                f'inherit.eligible={eligible.model_dump_json(include=fields)}, '
                f'inherit.eligible.guards count={len(eligible.guards)}, '
                f'subject={holder.model_dump_json(include=fields)}, '
                f'subject.guards count={len(holder.guards) if isinstance(holder, p.Object) else "n/a"}, '
                f'{requires}'
            ),
        )
    _card_type(holder)
    return InheritedGrantEffect(
        output=Endpoint(
            event=value.event, subject='deck', actor=holder.controller, fragment=holder.fragment, origin=holder.zone
        ),
        eligible_type=_card_type(eligible),
        **extras,
    )


def check_grant(effect: InheritedGrantEffect, text: str, card: dict | None) -> None:
    """Both selectors must be cited on the same grant. The counter qualifies its recipient."""
    if not card or not effect.output or not effect.requires:
        raise ValueError('Missing source for the grant')
    need = effect.requires
    if not need.endpoint.guards:
        raise ValueError('Missing the recipient counter condition')
    label = need.endpoint.guards[0].requirements.get('counter_kind')
    recipient = effect.output.fragment.removeprefix('t:') + 's'
    clause = need.clause.casefold()
    links = [s.casefold() for s in effect.conditions if s != need.clause]
    if (
        not isinstance(label, str)
        or not label
        or need.endpoint
        != Endpoint(
            event='counter-placed',
            subject='self',
            actor='either',
            fragment='',
            guards=[Guard.equals('counter_kind', label)],
        )
        or len(links) != 1
        or clause != f'{recipient} you control with {label} counters on them'
        or text.removesuffix('.') != f'{clause} have all activated abilities of {links[0]}'
    ):
        guard = need.endpoint.guards[0]
        extra = sorted(guard.model_dump(exclude={'condition'}, exclude_defaults=True))
        complete = clause == f'{recipient} you control with {label} counters on them'
        matches = len(links) == 1 and text.removesuffix('.') == f'{clause} have all activated abilities of {links[0]}'
        raise RuleViolation(
            'The recipient condition must qualify this grant',
            code='inherited-grant-condition',
            expected=(
                'requires[0].clause covers the complete recipient, controller and counter condition. '
                'requires[0].endpoint.guards[0].condition tests only event.counter_kind. One other entry in conditions '
                'cites the linked cards and completes the printed grant.'
            ),
            observed=(
                f'requires[0].clause complete recipient={complete}, counter_kind present={bool(label)}, '
                f'guard bindings={len(guard.requirements)}, extra guard fields={extra}, '
                f'other conditions={len(links)}, complete grant={matches}'
            ),
        )
    prefix = f'all {effect.eligible_type} cards exiled with '
    source = links[0].removeprefix(prefix)
    names = {card['name'].casefold(), *(f'this {t}' for t in card['type_line'].casefold().split() if t in _CARD_TYPES)}
    if not links[0].startswith(prefix) or source not in names:
        raise ValueError('The eligible cards must be linked to this source')


def _exile(edge: Ability, edges: list[Ability] | tuple[Ability, ...]) -> Ability | None:
    options = [
        a
        for a in edges
        if a.object_id == edge.object_id
        and a.output
        and a.output.event == 'card-exiled'
        and a.declaration
        and not a.holder
        and not a.granted_by
        and not a.unresolved_actor
    ]
    if len(options) != 1:
        return None
    move = options[0]
    out = move.output
    if (
        not out
        or out.token is True
        or out
        != Endpoint(
            event='card-exiled',
            subject='deck',
            actor='either',
            origin='graveyard',
            token=out.token,
            fragment=out.fragment,
        )
    ):
        return None
    return move


def resolve_grants(edges: list[Ability], gaps: set[int]) -> list[Ability]:
    """A grant may precede the exile activation on the card. Link only surviving results."""

    def keep(edge: Ability) -> bool:
        if inherited_grant(edge) and not _exile(edge, edges):
            gaps.add(edge.line)
            return False
        return True

    return [edge for edge in edges if keep(edge)]


def inherited_activations(graph: ConditionalGraph) -> Iterator[InheritedActivation]:
    """Expose each paid action once per assignment, retaining all its qualified results."""
    for support in graph.requirements:
        grant = support.target
        rule = inherited_grant(grant)
        if not rule:
            continue
        exile = _exile(grant, graph.abilities)
        if not exile or not exile.output:
            continue
        eligible = compile_fragment(rule.eligible.fragment)
        selected = compile_fragment(exile.output.fragment)
        actions: dict[tuple, list[Ability]] = {}
        for edge in graph.abilities:
            if (
                edge.position == grant.position
                or edge.holder
                or edge.granted_by
                or not edge.declaration
                or edge.declaration.kind != 'activated'
                or edge.result_index is None
                or edge.action_id is None
            ):
                continue
            card = graph._cards[edge.position]
            if eligible(card) is not True or selected(card) is not True:
                continue
            actions.setdefault(edge.action_id, []).append(edge)

        for results in actions.values():
            for counter in support.witnesses:
                # The very same card cannot be exiled and the battlefield recipient.
                if counter.participant and counter.participant != ('printed', results[0].position):
                    yield InheritedActivation(grant, exile, counter, tuple(results))
