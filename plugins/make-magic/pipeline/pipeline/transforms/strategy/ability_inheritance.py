"""Link a grant to the exiling permanent, the exiled card and the recipient (CR 607.2a).

Keep donated costs and effects on the original declaration. They are available
to the recipient only through this proof, never as new intrinsic abilities.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy import ability_participants as p
from pipeline.transforms.strategy.ability_proof import is_holder_placement
from pipeline.transforms.strategy.bindings import Guard, conjunction
from pipeline.transforms.strategy.card_rules import Endpoint, RequiredEvent
from pipeline.transforms.strategy.compiler_diagnostics import RuleViolation
from pipeline.transforms.strategy.fragments import _CARD_TYPES, compile_fragment
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.instructions import InheritedGrantEffect
from pipeline.transforms.strategy.source_citations import citation_body

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pipeline.transforms.strategy.ability_restrictions import RestrictionFacts
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph, ConditionalGraph, Path
    from pipeline.transforms.strategy.event_evidence import Ability, Observation
    from pipeline.transforms.strategy.participant_assignments import Member
    from pipeline.transforms.strategy.replacement_rules import ReplacementOutcome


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

    def for_recipient(
        self,
        graph: CompiledGraph,
        *,
        current: Observation,
        exile: ReplacementOutcome,
        donor: Member,
        source: RestrictionFacts,
    ) -> tuple[CompiledGraph, Ability, Ability] | None:
        """Bind a single self effect and its self price for a pending query.

        The placement path identifies a possible recipient. A current grant,
        its live issuer and the same linked card must independently qualify.
        The returned view admits only this loan in addition to the original
        edges. It establishes neither payment nor an activation.
        """
        from pipeline.transforms.strategy.participant_assignments import _eligible

        position = self.recipient.position
        rule = inherited_grant(self.grant)
        if not CANONICAL or position is None or not rule or len(self.results) != 1:
            return None
        result = self.donor
        action = result.declaration
        if (
            not isinstance(action, ac.ActivatedAbility)
            or action.targets
            or len(action.effects) != 1
            or action.conditions
            or action.requires
            or result.restrictions
            or result.requires
            or result.conditions
            or result.keyword_rule
            or result.after
            or not result.payment_id
            or result.payment_id != result.action_id
            or not result.output
            or result.output.event not in ('mana-produced', 'untap')
            or not result.cost
            or result.cost.mana
        ):
            return None
        parts = tuple(p for p in graph.payment_components if p.payment_id == result.payment_id)
        if len(parts) != 1 or not graph.complete_payment(result.payment_id, parts):
            return None
        (price,) = parts
        if (
            not price.output
            or price.output.event not in ('became-tapped', 'counter-placed')
            or any(
                port.subject != 'self' or port.actor != 'you' or port.origin not in (None, 'battlefield') or port.token
                for port in (result.output, price.output)
            )
            or any(
                not any(edge is a for a in graph.abilities) or not graph._available(edge)
                for edge in (self.grant, self.exile, self.recipient.source, result, price)
            )
            or self not in graph.traverse().inherited_activations
        ):
            return None

        if (
            not self._linked_card(graph, exile, donor)
            or donor.identity != result.object_id
            or donor.position != result.position
            or _eligible(graph, self.grant, rule.eligible, donor, {}, current.facts.get('actor'), None) is not True
            or current.facts.get('object') != str(position)
            or current.facts.get('actor') != result.output.actor
            or current.facts.get('object_controller') != current.facts.get('actor')
            or current.facts.get('source_controller') != current.facts.get('actor')
            or source.controller not in (None, current.facts.get('source_controller'))
            or current.facts.get('token') is not False
            or graph.bind_pending(self.grant, current)[0] is not True
            or graph.check_restrictions(self.grant, source).possible is not True
        ):
            return None

        # Local instruction numbers can coincide across donors and issuers.
        # Scope the two ports together, retaining the original declaration.
        deposit = exile.proposed.facts.get('activation_id')
        scope = (position, result.line, f'grant@{self.grant.key}-{result.key}-{deposit!r}')
        identity = (scope, result.payment_id[1])
        if any(a.action_id == identity for a in graph.abilities):
            return None

        def bind(edge: Ability) -> Ability:
            assert edge.output
            return replace(
                edge,
                output=edge.output.model_copy(update={'origin': 'battlefield', 'token': False}),
                position=position,
                branch=f'{scope[2]}-{edge.branch}',
                granted_by=self.grant.key,
                action_id=identity,
                payment_id=identity,
            )

        output, component = bind(result), bind(price)
        view = replace(
            graph,
            abilities=(*graph.abilities, output, component),
            payments=(*graph.payments, component),
            _admitted_payments=(*graph._admitted_payments, component),
        )
        return view, output, component

    def _linked_card(self, graph: CompiledGraph, exile: ReplacementOutcome, donor: Member) -> bool:
        """Check the particular exile receipt, including any applied modifiers."""
        from pipeline.transforms.strategy.payment_receipts import same_evidence

        seen = exile.observed
        if (
            exile.producer is not self.exile
            or exile.permitted is not True
            or not seen
            or not seen.completed
            or seen.facts.get('destination') != 'exile'
            or seen.facts.get('face_up') is not True
            or seen.facts.get('object') != donor.identity
            or seen.participants is not exile.proposed.participants
        ):
            return False
        # A participant identity names an occurrence. Its selected card supplies
        # the declaration, even when another occurrence uses that same label.
        proof = seen.participants
        move = self.exile.printed_result
        if not proof or proof.edge is not self.exile or not isinstance(move, ev.ObjectResult):
            return False
        if not isinstance(move.subject, p.Ref) or not isinstance(move.subject.origin, str):
            return False
        selected = [m for m in proof.assignments.get(move.subject.origin, ()) if m.identity == donor.identity]
        if len(selected) != 1 or selected[0].position != donor.position:
            return False
        modifiers = {edge.key: edge for edge in graph.modifiers} if exile.applied else {}
        if any(key not in modifiers for key in exile.applied):
            return False
        replay = graph.replace_pending(self.exile, exile.proposed, [modifiers[key] for key in exile.applied])
        return replay == exile and same_evidence(replay.observed, seen)


def inherited_grant(edge: Ability) -> ev.InheritedGrant | None:
    if (
        edge.output
        and edge.output.event == 'ability-granted'
        and isinstance(effect := edge.printed_result, ev.GrantResult)
    ):
        return effect.inherit
    return None


def current_recipient(edge: Ability, pending: Observation) -> bool | None:
    """A placement witnesses a possible route. Only current evidence qualifies the holder."""
    if not inherited_grant(edge):
        return True
    if len(edge.requires) != 1 or edge.requires[0].window != 'on-holder':
        return None
    port = edge.requires[0].endpoint
    # Admission establishes one exact kind and a positive presence test.
    # Check both spellings when supplied so neither can rescue a contradiction.
    facts = pending.facts
    if len(port.guards) != 1 or port.event != 'counter-placed':
        return None
    checks = [port.guards[0].check(facts, pending.objects, pending.resolution)]
    if 'counter_count' in facts:
        checks.append(Guard(condition='event.counter_count > 0').check(facts, pending.objects))
    if 'has_counter' in facts or 'counter_count' not in facts:
        checks.append(Guard(condition='event.has_counter').check(facts, pending.objects))
    return conjunction(checks)


def _card_type(obj: p.EligibleObject, *, counter: Guard | None = None) -> str:
    """Only the recipient's proven counter predicate can qualify a type selector."""
    word = obj.fragment.casefold().removeprefix('t:')
    if (
        word not in _CARD_TYPES
        or obj.fragment.casefold() != 't:' + word
        or [g.as_guard() for g in obj.guards] != ([counter] if counter else [])
        or obj.destination
        or obj.snapshot != 'objects'
    ):
        raise ValueError('A linked grant requires an explicit type selector')
    return word


def _recipient(action: ac.StaticAbility, value: ev.GrantResult) -> p.EligibleObject | None:
    """An unqualified 'each' group denotes the same domain as an inline selector."""
    subject = value.subject
    if isinstance(subject, p.Object):
        return subject
    if not (CANONICAL and isinstance(subject, p.Ref) and isinstance(action, ac.StaticSelection)):
        return None
    if subject.via or subject.role not in (None, 'subject'):
        return None
    for slot in action.targets:
        if (
            slot.id == subject.origin
            and isinstance(slot.eligible, p.Object)
            and slot.count.kind == 'each'
            and not (slot.mode or slot.group_by or slot.distinct_from)
        ):
            return slot.eligible
    return None


def _recipient_counter(value: ev.GrantResult, holder: p.EligibleObject | None) -> Guard | None:
    """Project an exact positive counter test onto the holder's placement witness.

    A placement can support presence, never a higher threshold or an unrelated
    predicate. The original CEL remains on the declared recipient.
    """
    if value.requires or len(value.conditions) > 1 or not isinstance(holder, p.Object) or len(holder.guards) != 1:
        return None
    guard = holder.guards[0].as_guard()
    program = guard.program
    label = guard.requirements.get('counter_kind')
    if not isinstance(label, str) or not label or not program or not program.exact:
        return None
    if guard.fragment or guard.slot != 'object' or guard.snapshot != 'objects':
        return None
    remaining = program.mandatory - {('event.counter_kind', '==', label)}
    if remaining not in ({('event.has_counter', '==', True)}, {('event.counter_count', '>', 0)}):
        return None
    return guard


def _counter_clause(label: str) -> str:
    """The restriction a positive counter predicate must prove on the printed recipient."""
    return f'with {label} counters on them'


def admit_grant(action: ac.Ability, value: ev.GrantResult, extras: dict) -> InheritedGrantEffect:
    rule = value.inherit
    path = 'grant.inherit' if CANONICAL else 'inherit'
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
        if CANONICAL:
            active = ['requires' if name in ('after', 'check') else name for name in active]
        source = rule.source.model_dump_json() if rule else 'absent'
        raise RuleViolation(
            'Require a continuous grant of linked activated abilities',
            code='inherited-grant-source',
            expected=(
                'kind=static with no declaration modifies, requires or conditions. grant.inherit.kind=activated, '
                'grant.inherit.source.from=self (the exiling holder), role and via null. '
                'until=while-source-applies. result_id and payment are null, optional is false or null. '
                'Keep guards empty. Omit success and scoped tests from requires.'
                if CANONICAL
                else 'kind=static with no declaration modifies, requires or conditions. inherit.kind=activated, '
                'inherit.source.from=self (the exiling holder), inherit.source.role=null, inherit.source.via=null, '
                'until=while-source-applies. granted_ability, granted_keyword, grant_amount, result_id and payment '
                'are null, optional is false or null, guards, after and check are empty.'
            ),
            observed=(
                f'kind={action.kind}, declaration fields={declaration}, {path}.kind={rule.kind if rule else None}, '
                f'{path}.source={source}, until={value.until}, active effect fields={active}'
            ),
        )
    eligible = rule.eligible
    holder = _recipient(action, value)
    counter = _recipient_counter(value, holder)
    explicit = (
        len(value.requires) == 1
        and isinstance(value.requires[0], ev.RequiredEvent)
        and value.requires[0].window == 'on-holder'
    )
    if (
        eligible.zone != 'exile'
        or eligible.token is not False
        or eligible.controller != 'either'
        or not isinstance(holder, p.Object)
        or holder.zone != 'battlefield'
        or holder.token is not None
        or not isinstance(holder.controller, str)
        or holder.controller != 'you'
        or not (counter or (explicit and not holder.guards))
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
                f'{path}.eligible.zone=exile, {path}.eligible.token=false, {path}.eligible.controller=either. '
                'The recipient has subject.kind=object, subject.zone=battlefield, subject.token=null, '
                f'subject.controller=you. Both selectors use snapshot=objects. Keep {path}.eligible.guards empty. '
                'Use an unguarded recipient and one requires entry with requires[0].window=on-holder, '
                'requires[0].endpoint.event=counter-placed and requires[0].endpoint.subject=self. '
                'Alternatively, use one object guard on the recipient testing '
                'event.counter_kind and either event.has_counter or event.counter_count > 0, with requires=[].'
            ),
            observed=(
                f'{path}.eligible={eligible.model_dump_json(include=fields)}, '
                f'{path}.eligible.guards count={len(eligible.guards)}, '
                f'subject={(holder or value.subject).model_dump_json(include=fields)}, '
                f'subject.guards count={len(holder.guards) if isinstance(holder, p.Object) else "n/a"}, '
                f'{requires}'
            ),
        )
    if counter:
        label = counter.requirements['counter_kind']
        kind = Guard.equals('counter_kind', label)
        required = RequiredEvent(
            window='on-holder',
            # Keep authored conditions intact. check_grant verifies the derived
            # restriction against the same printed grant before emission.
            clause=value.conditions[0] if value.conditions else _counter_clause(label),
            endpoint=Endpoint(event='counter-placed', subject='self', actor='either', fragment='', guards=[kind]),
        )
        extras = {**extras, 'requires': required}
    _card_type(holder, counter=counter)
    return InheritedGrantEffect(
        output=Endpoint(
            event=value.event, subject='deck', actor=holder.controller, fragment=holder.fragment, origin=holder.zone
        ),
        eligible_type=_card_type(eligible),
        recipient_guard=counter,
        **extras,
    )


def check_grant(effect: InheritedGrantEffect, text: str, card: dict | None) -> None:
    """Both selectors must be cited on the same grant. The counter qualifies its recipient."""
    if not card or not effect.output or not effect.requires:
        raise ValueError('Missing source for the grant')
    need = effect.requires
    if not need.endpoint.guards:
        raise ValueError('Missing the recipient counter condition')
    label = need.endpoint.guards[0].requirements.get('counter_kind', '')
    recipient = effect.output.fragment.removeprefix('t:') + 's'
    clause = need.clause.casefold()
    printed, _, donor = text.removesuffix('.').partition(' have all activated abilities of ')
    restriction = _counter_clause(label)
    full = f'{recipient} you control {restriction}'
    links = [citation_body(s.casefold(), text) for s in effect.conditions if s != need.clause]
    if effect.recipient_guard:
        complete = clause == restriction
        linked = (
            effect.conditions in ([], [need.clause])
            and effect.recipient_guard.requirements.get('counter_kind') == label
        )
    else:
        complete = clause == full
        linked = links == [donor]
    matches = printed == full and linked
    if (
        not isinstance(label, str)
        or not label
        or not is_holder_placement(need.endpoint, label)
        or not complete
        or not matches
    ):
        guard = need.endpoint.guards[0]
        extra = sorted(guard.model_dump(exclude={'condition'}, exclude_defaults=True))
        raise RuleViolation(
            'The recipient condition must qualify this grant',
            code='inherited-grant-condition',
            expected=(
                'requires[0].clause covers the complete recipient, controller and counter condition. '
                'requires[0].endpoint.guards[0].condition tests only event.counter_kind. One other entry in conditions '
                'cites the linked cards and completes the printed grant. For a typed recipient guard, '
                'omit conditions or cite only the counter restriction on that same recipient.'
            ),
            observed=(
                f'requires[0].clause complete recipient={complete}, counter_kind present={bool(label)}, '
                f'guard bindings={len(guard.requirements)}, extra guard fields={extra}, '
                f'other conditions={len(links)}, complete grant={matches}'
            ),
        )
    prefix = f'all {effect.eligible_type} cards exiled with '
    source = donor.removeprefix(prefix)
    names = {card['name'].casefold(), *(f'this {t}' for t in card['type_line'].casefold().split() if t in _CARD_TYPES)}
    if not donor.startswith(prefix) or source not in names:
        raise ValueError('The eligible cards must be linked to this source')


def _exile(edge: Ability, edges: list[Ability] | tuple[Ability, ...]) -> Ability | None:
    options = [
        a
        for a in edges
        if a.object_id == edge.object_id
        and a.result_port('card-exiled')
        and a.declaration
        and not a.holder
        and not a.granted_by
        and not a.unresolved_actor
    ]
    if len(options) != 1:
        return None
    move = options[0]
    out = move.result_port('card-exiled')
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
        # Keyword actions come from shared definitions. Their costs can
        # also project Events (returning an attacker leaves the battlefield).
        # A loan identifies the ability, not permission to use it in this zone.
        from pipeline.transforms.strategy.corpus_actions import expand

        prices = {
            price.key
            for component in graph.abilities
            if component.keyword_rule and component.payment_component
            for price in expand(component)
        }
        actions: dict[tuple, list[Ability]] = {}
        for edge in graph.abilities:
            if edge.position == grant.position or edge.holder or edge.granted_by or edge.action_id is None:
                continue
            if edge.declaration:
                if edge.declaration.kind != 'activated' or edge.result_index is None:
                    continue
            elif not (edge.kind == 'activated' and edge.keyword_rule and edge.output and edge.key not in prices):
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
