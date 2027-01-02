"""Bind entrant copies and verify scheduled departures of individual copied tokens."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy import ability_participants as p
from pipeline.transforms.strategy.card_rules import Endpoint
from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction, number
from pipeline.transforms.strategy.combat_events import _identity
from pipeline.transforms.strategy.event_evidence import Ability, AbilityKey, Observation
from pipeline.transforms.strategy.instructions import Effect
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.source_citations import cites_only
from pipeline.transforms.strategy.typed_guards import _citation

if TYPE_CHECKING:
    from pipeline.transforms.strategy.casting_payments import Unit
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph


class TemplateCopy(Endpoint):
    """A referenced template supplies the face at resolution, without a fixed token definition."""


class TargetCopy(TemplateCopy):
    """The named selection supplies the template. Only the creation supplies the token."""


class EntrantCopy(TemplateCopy):
    """The trigger supplies the original. Its copiable values can change before resolution."""


def _subject(value: object, name: str) -> bool:
    return isinstance(value, p.Ref) and value.origin == name and value.role in (None, 'subject') and not value.via


def lower_entrant(a: ac.Ability, value: ev.TokenResult, extra: dict, text: str) -> Effect:
    """Keep the paid trigger reference distinct from a fixed token definition."""
    if (
        not isinstance(a, ac.TriggeredAbility)
        or len(a.triggers) != 1
        or not isinstance(a.triggers[0], ac.Trigger)
        or not a.id
        or a.created_by
        or len(a.requires) != 1
        or not isinstance(a.requires[0], ev.SourcePresence)
        or a.targets
        or a.choices
        or len(a.payments) != 1
        or not _subject(value.subject, 'trigger')
        or value.definition
        or value.mode
        or value.line not in (None, a.line)
        or not value.result_id
        or not isinstance(value.quantity, int)
        or value.quantity != 1
        or value.tapped is not None
        or value.guards
        or value.optional
        or value.after
        or value.check
        or value.requires
        or (value.conditions and not cites_only(value.conditions, text, 'If you do'))
    ):
        raise ValueError('Expected a single paid copy of the entering permanent')
    entry = a.triggers[0].match
    fee = a.payments[0]
    if (
        entry.event != 'permanent-enters-battlefield'
        or entry.subject != 'other'
        or entry.token is not False
        or entry.actor != 'you'
        or entry.snapshot != 'objects'
        or not fee.optional
        or fee.id != value.payment
        or not fee.cost.mana
        or fee.cost.events
        or fee.cost.additional
    ):
        raise ValueError('Expected an optional mana payment for another nontoken entrant')
    return Effect(
        output=EntrantCopy(event='token-created', subject='created', actor='you', fragment='', token=True),
        quantity=value.quantity,
        **extra,
    )


def departure_schedule(a: ac.TriggeredAbility, text: str) -> str | None:
    """Verify the full departure citation and the typed step before resolving its creator."""
    from pipeline.transforms.strategy.graph_builder import CANONICAL

    timing = 'at the beginning of the next end step'
    if not a.created_by or not a.source_clause or len(a.effects) != 1 or not isinstance(a.effects[0], ev.ObjectResult):
        return None
    effect = a.effects[0]
    if effect.event == 'card-exiled':
        verb = 'Exile'
        cited = cites_only(a.conditions, text, 'If you do', timing)
    elif CANONICAL and effect.event == 'permanent-sacrificed' and effect.line in (None, a.line):
        verb = 'Sacrifice'
        cited = not a.conditions
    else:
        return None
    if (
        a.source_clause == f'{verb} it {timing}.'
        and (cited or cites_only(a.conditions, a.source_clause, timing))
        and a.triggers == [ac.Step(step='end-step', player='either')]
        and not (
            effect.optional
            or effect.guards
            or effect.requires
            or effect.conditions
            or effect.check
            or effect.mode
            or effect.payment
            or effect.after
        )
        and not (a.targets or a.payments or a.requires or a.choices)
    ):
        return timing
    return None


def departure_creator(a: ac.TriggeredAbility, edges: list[Ability], text: str) -> str | None:
    """The subject and creating action must identify the same earlier branch."""
    if not a.created_by or not departure_schedule(a, text):
        return None
    result = a.effects[0]
    assert isinstance(result, ev.ObjectResult)
    template = EntrantCopy if result.event == 'card-exiled' else TargetCopy
    makers = [
        e.branch
        for e in edges
        if isinstance(e.output, template)
        and e.output.event == 'token-created'
        and e.declaration
        and e.declaration.id == a.created_by.origin
        and e.line == a.line
        and e.printed_result
        and e.printed_result.result_id
        and _subject(result.subject, e.printed_result.result_id)
    ]
    if len(makers) != 1:
        raise ValueError('A scheduled departure needs the creation of this token by the named action')
    return makers[0]


def bind_departure(edge: Ability, maker: Ability) -> Ability:
    """The creator can sacrifice only a token they still control, while exile follows it across control changes."""
    if not isinstance(maker.output, TemplateCopy):
        return edge
    if edge.from_results != (maker.branch,):
        raise ValueError('The scheduled token must be the one created by this action')
    assert edge.output
    if isinstance(maker.output, TargetCopy):
        return replace(edge, created_by=maker.key, output=TargetCopy.model_validate(edge.output.model_dump()))
    # CR 603.7c follows that permanent even when its controller changes.
    return replace(edge, created_by=maker.key, output=edge.output.model_copy(update={'actor': 'either'}))


@dataclass(frozen=True)
class Payment:
    """A single election on one trigger occurrence, including the concrete source."""

    maker: AbilityKey | None
    occurrence: str | None
    entrant: str | None
    actor: str | None
    mana: str | None
    source: str | None
    paid: bool | None = True
    # None only asserts an election. A proposed allocation must cover this
    # trigger's actual fee. Empty is zero, a missing unit is unknown.
    units: tuple[Unit, ...] | None = None


@dataclass(frozen=True)
class Resolution:
    """The concrete use of a printed ability and the evidence available at resolution."""

    maker: Ability
    entry: Observation
    source: Member
    current: Member | None
    occurrence: str | None
    payment: Payment | None
    template: Member | None
    token: str | None
    last_known: bool | None


@dataclass(kw_only=True)
class CopyDeparture(Observation):
    """Identify the surviving permanent and count end-step beginnings since its creation."""

    survivor: Member | None = None
    beginning: int | None = None


@dataclass(kw_only=True)
class CopyObservation(CopyDeparture):
    """Retain the originating proposal when the graph checks downstream results."""

    use: Resolution


def _due(survivor: Member, token: str | None, beginning: int | None) -> bool | None:
    """The same token must survive to the first end step beginning after creation."""
    return conjunction(
        (
            compare_values('eq', beginning, 1, strict=True),
            survivor.kind == 'object',
            compare_values('eq', survivor.token, True, strict=True),
            compare_values('eq', survivor.zone, 'battlefield'),
            compare_values('eq', survivor.identity, token),
        )
    )


@dataclass(frozen=True)
class CopyEvidence:
    """Each stage retains its own proof even when a later condition fails."""

    triggered: bool | None
    available: bool | None
    possible: bool | None
    occurrence: str | None
    created: CopyObservation | None = None
    grant: Ability | None = None
    delayed: Ability | None = None
    last_known: bool | None = None
    # One paid trigger can support a proposed token before we know which
    # entrant supplied its template. Only created is an executable receipt.
    supported_token: str | None = field(default=None, kw_only=True)
    _graph: CompiledGraph | None = field(default=None, repr=False, compare=False, kw_only=True)

    def exile(
        self, survivor: Member, *, beginning: int | None, producer: AbilityKey | None, occurrence: str | None
    ) -> bool | None:
        """Count end-step beginnings after creation from one. Zero is an already begun step."""
        if not self.delayed or not self.created:
            return False if self.possible is not None else None
        if self._graph is None:
            return None
        # The observation and its trigger contain mutable facts. Replay the creation
        # against the issuing graph before accepting the delayed result.
        created = self.created
        maker = created.use.maker
        if (
            not isinstance(maker.output, EntrantCopy)
            or maker.key != self.delayed.created_by
            or not any(edge is maker for edge in self._graph.abilities)
            or not any(edge is self.delayed for edge in self._graph.abilities)
        ):
            return False
        return conjunction(
            (
                self._graph.bind_pending(maker, created)[0],
                self.possible,
                _due(survivor, created.use.token, beginning),
                compare_values('eq', survivor.identity, created.facts.get('object')),
                compare_values('eq', occurrence, self.occurrence),
                compare_values('eq', created.use.occurrence, self.occurrence),
                compare_values('eq', created.facts.get('trigger_occurrence'), self.occurrence),
                None if producer is None else producer == created.producer_key == maker.key,
            )
        )


def _holder(maker: Ability, source: Member | None) -> bool | None:
    if source is None:
        return None
    if not any(isinstance(r, ev.SourcePresence) for r in maker.restrictions):
        return None
    return conjunction(
        (
            source.kind == 'object',
            compare_values('eq', source.position, maker.position, strict=True),
            True if _identity(source.identity) else None,
            *(r.matches(source.zone) for r in maker.restrictions if isinstance(r, ev.SourcePresence)),
        )
    )


def _copiable(template: Member | None) -> dict:
    """CR 707.2. Copy the supplied characteristics, never status, counters or control."""
    return copiable_values(template.resolution) if template else {}


def copiable_values(face: dict | None) -> dict:
    """Project the same fields for a proposed child and its original."""
    if not face:
        return {}
    fields = (
        'name',
        'type_line',
        'mana_cost',
        'cmc',
        'colors',
        'color_indicator',
        'power',
        'toughness',
        'loyalty',
        'defense',
        'oracle_text',
        'keywords',
        'abilities',
        'adventure',  # CR 716.2b. This set remains inactive on an ordinary permanent copy.
    )
    return {k: deepcopy(face[k]) for k in fields if k in face}


def evaluate(
    graph: CompiledGraph,
    maker: Ability,
    entry: Observation,
    *,
    source: Member,
    current: Member | None,
    occurrence: str | None,
    payment: Payment | None,
    template: Member | None,
    token: str | None,
    last_known: bool | None = False,
) -> CopyEvidence:
    """Check one entry and resolution. Supply only copiable values in template.resolution.

    occurrence identifies the triggering entry for this maker and entrant.
    A supplied entry ID must agree. Each downstream Event can have its own ID.
    CR 608.2h uses the original's last battlefield snapshot when it has left.
    Its new incarnation and the earlier entry snapshot cannot stand in for it.
    """
    if (
        not any(e is maker for e in graph.abilities)
        or not isinstance(maker.output, EntrantCopy)
        or not maker.trigger
        or not maker.cost
        or not maker.payment_id
    ):
        raise ValueError('Expected an admitted paid entrant copy')
    entrant = _identity(entry.facts.get('object'))
    actor = source.owner if source.zone == 'command' else source.controller
    tests = [
        _holder(maker, source),
        True if _identity(actor) else None,
        entry.check(maker.trigger, holder=source.identity),
    ]
    if 'object_controller' in entry.facts:
        tests.append(compare_values('eq', entry.facts['object_controller'], actor))
    triggered = conjunction(tests)
    available = conjunction(
        (
            triggered,
            _holder(maker, current),
            compare_values('eq', current.identity if current else None, source.identity),
            compare_values('eq', current.zone if current else None, source.zone),
        )
    )
    paid = (
        conjunction(
            (
                payment.paid,
                None if payment.maker is None else payment.maker == maker.key,
                compare_values('eq', payment.source, source.identity),
                compare_values('eq', payment.occurrence, occurrence),
                compare_values('eq', payment.actor, actor),
                compare_values('eq', payment.mana, maker.cost.mana),
            )
        )
        if payment
        else None
    )
    if payment and payment.units is not None:
        from pipeline.transforms.strategy.casting_payments import allocate_ability_mana

        paid = conjunction((paid, allocate_ability_mana(graph, maker.cost.mana, payment.units, actor=actor)))
    values = _copiable(template)
    original = (
        conjunction(
            (
                template.kind == 'object',
                compare_values('eq', template.identity, entrant),
                compare_values('eq', template.zone, 'battlefield'),
                True if values.get('type_line') and last_known is not None else None,
            )
        )
        if template
        else None
    )
    supported = conjunction(
        (
            available,
            paid,
            original,
            compare_values('eq', entry.facts.get('occurrence', occurrence), occurrence),
            compare_values('ne', token, entrant),
            compare_values('ne', token, source.identity),
            token not in entry.objects and token not in (entry.resolution or {}) if _identity(token) else None,
        )
    )
    bound = compare_values('eq', payment.entrant, entrant) if payment else None
    possible = conjunction((supported, bound))
    if possible is not True:
        anonymous = supported is True and payment and payment.entrant is None and entrant
        return CopyEvidence(triggered, available, possible, occurrence, supported_token=token if anonymous else None)
    assert token
    use = Resolution(maker, entry, source, current, occurrence, payment, template, token, last_known)
    created = CopyObservation(
        'token-created',
        {
            'object': token,
            'token': True,
            'actor': 'you',
            'object_controller': actor,
            'source': maker.object_id,
            'original': entrant,
            'trigger_occurrence': occurrence,
        },
        {token: values},
        trigger=entry,
        producer_key=maker.key,
        action=maker.source_id,
        use=use,
    )
    grant = delayed = None
    for edge in graph.abilities:
        if (
            not edge.output
            or edge.from_results != (maker.branch,)
            or edge.position != maker.position
            or graph.dependency_roles(edge).get('subject') != (maker,)
        ):
            continue
        if (
            edge.output.event == 'ability-granted'
            and isinstance(edge.printed_result, ev.GrantResult)
            and not (
                edge.printed_result.optional
                or edge.printed_result.requires
                or edge.printed_result.guards
                or edge.printed_result.check
                or edge.printed_result.conditions
            )
            and edge.payment_id == maker.payment_id
            and edge.action_id == maker.action_id
            and edge.after == (maker.branch,)
        ):
            grant = edge
        if edge.output.event == 'card-exiled' and edge.created_by == maker.key:
            delayed = edge
    return CopyEvidence(
        triggered,
        available,
        possible,
        occurrence,
        created,
        grant,
        delayed,
        last_known,
        supported_token=token,
        _graph=graph,
    )


def bound_copy(graph: CompiledGraph, edge: Ability, pending: Observation) -> bool | None:
    """Recheck the proposed use, even for a caller entering through bind_pending."""
    maker = edge
    if edge.from_results:
        suppliers = graph.dependency_roles(edge).get('subject', ())
        if len(suppliers) != 1 or not suppliers[0]:
            return None if isinstance(pending, CopyObservation) or edge.created_by else True
        maker = suppliers[0]
    if not isinstance(maker.output, EntrantCopy):
        if isinstance(pending, CopyObservation):
            return False
        if (
            edge is not maker
            and maker.output
            and maker.output.event == 'token-created'
            and isinstance(edge.printed_result, ev.GrantResult)
        ):
            # A graph token identifies its maker even when two makers
            # create identical faces. An external occurrence name still
            # checks only the port, without claiming a creation receipt.
            recipient = pending.facts.get('object')
            if graph.is_token_identity(recipient):
                return compare_values('eq', recipient, f'token:{maker.key}')
        return True
    if not isinstance(pending, CopyObservation):
        return None
    use = pending.use
    if use.maker is not maker or pending.trigger is not use.entry:
        return False
    proof = evaluate(
        graph,
        maker,
        use.entry,
        source=use.source,
        current=use.current,
        occurrence=use.occurrence,
        payment=use.payment,
        template=use.template,
        token=use.token,
        last_known=use.last_known,
    )
    parent = compare_values('eq', pending.facts.get('trigger_occurrence'), use.occurrence)
    if not proof.created:
        return conjunction((parent, proof.possible))
    obj = pending.facts.get('object')
    if not isinstance(obj, str) or obj != use.token:
        return False
    if edge is maker:
        valid = (
            pending.objects.get(obj) == proof.created.objects[obj]
            and pending.facts.get('original') == proof.created.facts['original']
            and pending.facts.get('object_controller') == proof.created.facts['object_controller']
        )
    elif edge is proof.grant:
        valid = compare_values('eq', pending.facts.get('object_controller'), proof.created.facts['object_controller'])
    elif edge is proof.delayed:
        valid = _due(pending.survivor, use.token, pending.beginning) if pending.survivor else None
    else:
        return False
    return conjunction((parent, valid))


@dataclass(frozen=True)
class TapActivation:
    """Target legality at resolution cannot undo a paid cost."""

    paid: bool | None
    possible: bool | None
    recipient: str | None
    quantity: int | None


def tap_activation(
    graph: CompiledGraph,
    edge: Ability,
    *,
    source: Member,
    taps: tuple[Observation, ...],
    target: Member,
    legal: bool | None,
) -> TapActivation:
    """Check a single written tap selection and its one targeted player result."""
    from pipeline.transforms.strategy.ability_costs import TapSelection
    from pipeline.transforms.strategy.casting_payments import _tappable

    action = edge.declaration
    result = edge.printed_result
    if (
        not any(e is edge for e in graph.abilities)
        or not isinstance(action, ac.ActivatedAbility)
        or len(action.cost.events) != 1
        or not isinstance(action.cost.events[0], TapSelection)
        or action.cost.mana
        or action.cost.additional
        or action.cost.loyalty is not None
        or action.conditions
        or action.requires
        or action.choices
        or action.payments
        or not isinstance(result, ev.CountedResult)
        or result.conditions
        or result.requires
        or result.optional
        or result.guards
        or result.check
        or result.after
        or not isinstance(result.subject, p.Ref)
        or not isinstance(result.subject.origin, str)
        or not edge.single_target
        or not edge.quantity
    ):
        raise ValueError('Expected a tap selection and one targeted player result')
    components = [
        p for p in graph.payment_components if p.payment_id == edge.payment_id and p.source_id == edge.source_id
    ]
    if len(components) != 1:
        return TapActivation(None, None, None, None)
    price = components[0]
    assert price.output
    selected = graph.participants(edge, {result.subject.origin: (target,)}, actor=source.controller)
    checks = [
        selected.possible,
        source.kind == 'object',
        compare_values('eq', source.zone, 'battlefield'),
        compare_values('eq', source.position, edge.position, strict=True),
        True if _identity(source.identity) and _identity(source.controller) else None,
        compare_values('eq', len(taps), price.quantity, strict=True),
    ]
    # A selection can be proposed as a group. Once any member names an
    # activation, all must identify it, independent of their own Event IDs.
    if any('activation_id' in tap.facts for tap in taps):
        uses = {_identity(tap.facts.get('activation_id')) for tap in taps}
        checks.append(len(uses - {None}) <= 1)
        if None in uses:
            checks.append(None)
    seen = set()
    for tap in taps:
        identity = _identity(tap.facts.get('object'))
        checks.extend(
            (
                None if tap.producer_key is None else tap.producer_key == price.key,
                tap.cause is None or _citation(tap.cause) == price.source_id,
                tap.action is None or _citation(tap.action) == price.source_id,
                compare_values('eq', tap.facts.get('source', price.object_id), price.object_id),
                _tappable(tap),
                tap.check(price.output, holder=source.identity, producer=True),
                identity not in seen if identity else None,
            )
        )
        if identity:
            seen.add(identity)
    paid = conjunction(checks)
    possible = conjunction((paid, legal))
    return TapActivation(paid, possible, target.identity if possible else None, edge.quantity if possible else None)


def last_self(maker: Ability, pending: CopyObservation) -> tuple[bool | None, dict]:
    """CR 608.2h. Verify the departed self against the triggering holder.

    The caller supplies only copiable values on the last battlefield member.
    An empty current snapshot alone does not identify a departed original.
    """
    use = pending.use
    source, template = use.source, use.template
    if use.maker is not maker or pending.trigger is not use.entry or not maker.trigger:
        return False, {}
    if template is None or not template.resolution:
        return None, {}
    checks = [
        source.kind == template.kind == 'object',
        compare_values('eq', source.identity, maker.object_id),
        compare_values('eq', template.identity, source.identity),
        compare_values('eq', source.position, maker.position, strict=True),
        compare_values('eq', template.position, source.position, strict=True),
        compare_values('eq', template.zone, 'battlefield'),
        compare_values('eq', source.zone, 'battlefield'),
        compare_values('eq', use.token, pending.facts.get('object')),
        compare_values('ne', use.token, source.identity),
        compare_values('eq', use.last_known, True, strict=True),
        use.current is None,
        maker.object_id not in pending.resolution if pending.resolution is not None else None,
        use.entry.check(maker.trigger, holder=maker.object_id),
    ]
    if maker.object_id in pending.objects:
        checks.append(template.resolution == pending.objects[maker.object_id])
    if maker.object_id in use.entry.objects:
        checks.append(source.resolution == use.entry.objects[maker.object_id])
    values = _copiable(template)
    checks.append(True if values.get('type_line') else None)
    checks.append(copy_details(values, pending.objects.get(use.token) if use.token else None))
    return conjunction(checks), values


def same_mana_value(left: object, right: object) -> bool | None:
    """Compare supplied numeric values without rounding or treating booleans as numbers."""
    if not number(left) or not number(right) or left < 0 or right < 0:
        return None
    return compare_values('eq', left, right)


def copy_details(template: dict, proposed: dict | None) -> bool | None:
    """Compare supplied copiable values even when a dynamic copy has no fixed token type."""
    from pipeline.transforms.strategy.token_rules import token_type_line

    child = copiable_values(proposed)
    if not child:
        return None
    checks: list[bool | None] = []
    for key, value in child.items():
        if value is None or template.get(key) is None:
            checks.append(None)
        elif key == 'type_line':
            known = all(isinstance(t, str) and t.strip() for t in (value, template[key]))
            checks.append(token_type_line(value) == token_type_line(template[key]) if known else None)
        elif key == 'colors':
            known = all(
                isinstance(colors, (list, tuple)) and all(isinstance(c, str) for c in colors)
                for colors in (value, template[key])
            )
            checks.append(set(value) == set(template[key]) if known else None)
        elif key == 'cmc':
            checks.append(same_mana_value(value, template[key]))
        elif key in ('power', 'toughness'):
            checks.append(str(value) == str(template[key]))
        else:
            checks.append(value == template[key])
    return conjunction(checks)
