"""Bind selected objects once for costs, modifiers and dependent results.

A number does not identify the objects used to pay. Keep individual eligibility
separate from proving an entire group. Improvise and {T} have their own rules.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from pipeline.transforms.strategy.action_values import ActionValues
from pipeline.transforms.strategy.bindings import Guard
from pipeline.transforms.strategy.card_rules import requires_chosen_type
from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction, covers
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.payment_expressions import RepeatedExile, VariableSacrifice
from pipeline.transforms.strategy.typed_guards import OBJECT_FIELDS

if TYPE_CHECKING:
    from pipeline.transforms.strategy.event_evidence import Ability, Observation


def selected(edge: Ability, proposal: Observation | None = None) -> bool:
    """Only a bound price can turn a move into a fixed selection. Keywords can pay by unit."""
    port = edge.output
    if not CANONICAL or not edge.payment_component or not port or port.subject != 'deck':
        return False
    if proposal is not None and proposal.participants is not None:
        # A group offered for a per-unit price must agree with the receipt too.
        return True
    if port.event == 'discard':
        # A receipt can describe an anonymous discard. Once it names a
        # group, every member must qualify for the same payment.
        return proposal is not None and _has_second(edge, proposal)
    if edge.cost and isinstance(edge.cost.additional, RepeatedExile):
        return True
    if port.event in ('permanent-sacrificed', 'became-tapped'):
        return edge.keyword_rule != 'improvise'
    # A bound selection needs its participant even for a single card or permanent.
    return edge.payment_evidence is not None and (
        port.origin in ('battlefield', 'graveyard') or (port.event == 'card-exiled' and port.origin == 'hand')
    )


def sacrifice_x(edge: Ability) -> bool:
    """The selected X sacrifices share the action's choice. A self price or repeated N does not."""
    return bool(
        CANONICAL
        and edge.payment_component
        and edge.output
        and edge.output.event == 'permanent-sacrificed'
        and edge.output.subject == 'deck'
        and (
            (edge.payment_evidence and edge.payment_evidence.variable_sacrifice)
            or (edge.cost and isinstance(edge.cost.additional, VariableSacrifice))
        )
    )


def quantity(edge: Ability, proposal: Observation) -> int | None:
    """A payment cannot set its own price. Only a verified variable cost reads X."""
    if edge.quantity is not None or proposal.event == 'discard':
        return edge.quantity
    from pipeline.transforms.strategy.payment_evidence import fixed_unit

    if fixed_unit(edge):
        return 1
    proof = edge.payment_evidence
    if proposal.event == 'became-tapped':
        # The selected count is independent of the group's power. An omitted
        # count (including a single Convoke contribution) still means one.
        taps = proof.tap_count if proof else None
        if taps == 'any':
            if proposal.participants:
                return len(proposal.participants.assignments.get('object', ()))
            return 2 if proposal.facts.get('second') is not None else 1
        return taps or 1
    # Admission corroborates the singular article when the declaration omits a count.
    if proof and proposal.event == 'permanent-returned':
        return proof.return_count or 1
    if proof and proposal.event != 'permanent-sacrificed':
        return 1
    if CANONICAL and edge.cost and isinstance(edge.cost.additional, RepeatedExile):
        # N is freely chosen. Check the proposed count against every selected
        # card, or use the explicit assignment when no total was supplied.
        for key in ('amount', 'quantity'):
            count = proposal.facts.get(key)
            if type(count) is int:
                return count
        return len(proposal.participants.assignments.get('object', ())) if proposal.participants else None
    if sacrifice_x(edge):
        use = proposal.announcement
        if isinstance(use, ActionValues) and use.owns(use.graph, edge) and use.chosen_x is not None:
            return use.chosen_x
    if proof and proof.variable_sacrifice:
        x = proposal.facts.get('x')
        return x if type(x) is int else None
    return edge.cost.sacrifice_count if edge.cost else None


def minimum_discards(edge: Ability, proposal: Observation) -> int:
    """Count only identified payments. An anonymous whole hand can be empty."""
    if not (
        CANONICAL
        and edge.payment_component
        and proposal.event == 'discard'
        and edge.payment_evidence
        and edge.payment_evidence.discard_hand
    ):
        return 0
    return sum(bool(isinstance(obj, str) and obj.strip()) for obj in identities(edge, proposal))


def _has_second(edge: Ability, proposal: Observation) -> bool:
    """A fixed group or a whole-hand discard can supply the second Event role."""
    if 'second' not in proposal.facts:
        return False
    count = quantity(edge, proposal)
    return count >= 2 if count is not None else proposal.event == 'discard'


def _with_member_facts(member: Member, index: int, proposal: Observation) -> Member:
    """Bind only this member's aliases. _project checks all redundant values."""
    facts = proposal.facts

    def supplied[T](value: T | None, key: str, *aliases: str) -> T | None:
        if value is not None:
            return value
        for name in (key, *aliases):
            if member.facts.get(name) is not None:
                return member.facts[name]
        if index > 1:
            return None
        return facts.get(_SECOND[key] if index else key)

    evidence = member.facts
    owner = supplied(member.owner, 'object_owner', 'owner')
    if index == 0 and proposal.event in ('discard', 'card-exiled'):
        # The receipt's unqualified aliases describe the first card only.
        if owner is None:
            owner = facts.get('owner')
        if evidence.get('origin_player') is None and facts.get('origin_player') is not None:
            evidence = {**evidence, 'origin_player': facts['origin_player']}
    if evidence.get('tapped') is None and (state := supplied(None, 'tapped')) is not None:
        evidence = {**evidence, 'tapped': state}
    return replace(
        member,
        facts=evidence,
        controller=supplied(member.controller, 'object_controller', 'controller'),
        owner=owner,
        zone=supplied(member.zone, 'origin'),
    )


def _members(edge: Ability, proposal: Observation) -> tuple[Member, ...]:
    """Read the assignment, falling back to the existing first and second Event roles."""
    if proposal.participants:
        members = proposal.participants.assignments.get('object', ())
        return tuple(_with_member_facts(m, i, proposal) for i, m in enumerate(members))
    facts = proposal.facts
    first = Member(
        facts.get('object'),
        'object',
        controller=facts.get('object_controller'),
        owner=facts.get('object_owner') if facts.get('object_owner') is not None else facts.get('owner'),
        token=facts.get('token'),
        zone=facts.get('origin'),
        facts=facts,
    )
    if not _has_second(edge, proposal):
        return (first,)
    second = Member(
        facts.get('second'),
        'object',
        controller=facts.get('second_controller'),
        owner=facts.get('second_owner'),
        token=facts.get('second_token'),
        zone=facts.get('second_origin'),
        facts={'tapped': facts.get('second_tapped')},
    )
    return first, second


def identities(edge: Ability, proposal: Observation) -> tuple[str | None, ...]:
    """Read precisely the identities that the payment proof uses."""
    obj = proposal.facts.get('object')
    if selected(edge, proposal):
        if proposal.participants:
            return tuple(member.identity for member in proposal.participants.assignments.get('object', ()))
        second = _has_second(edge, proposal)
    else:
        second = edge.output and any(guard.slot == 'second' for guard in edge.output.guards)
    if second:
        return obj, proposal.facts.get('second')
    return (obj,)


@dataclass
class _Material:
    """Evidence about one physical input to a price, keyed by its occurrence identity."""

    origin: str | None = None
    named_owner: str | None = None
    relative_owner: str | None = None
    token: bool | None = None
    moved: bool = False
    tapped: bool = False

    def owner_agrees(self, owner: object, payer: str | None) -> bool:
        # Control never implies ownership. A named and a relative owner can
        # be compared only when the price also identifies the paying seat.
        if owner is None:
            return True
        if not isinstance(owner, str) or not owner.strip():
            return False
        if owner in ('you', 'opponent'):
            if self.relative_owner not in (None, owner):
                return False
            self.relative_owner = owner
        else:
            if self.named_owner not in (None, owner):
                return False
            self.named_owner = owner
        if (
            payer in (None, 'you', 'opponent', 'either', 'player')
            or self.named_owner is None
            or self.relative_owner is None
        ):
            return True
        return (payer == self.named_owner) == (self.relative_owner == 'you')

    def use(self, origin: str | None, moves: bool, token: object, *, taps: bool) -> bool:
        if origin is not None:
            if self.origin not in (None, origin):
                return False
            self.origin = origin
        # One object can be tapped and sacrificed, but cannot pay two taps.
        if (moves and self.moved) or (taps and self.tapped):
            return False
        self.moved |= moves
        self.tapped |= taps
        if token is not None:
            if type(token) is not bool or (self.token is not None and self.token is not token):
                return False
            self.token = token
        return True


def bind_materials(pairs: Sequence[tuple[Ability, Observation]], *, payer: str | None) -> dict[str, _Material] | None:
    """Reconcile all paid members before applying individual restrictions.

    A proposed tap and sacrifice can share a permanent. Returning and
    sacrificing both move it, so they need distinct objects. Only supplied
    identities participate. Missing identity belongs to the component check.
    """
    materials: dict[str, _Material] = {}
    if not CANONICAL:
        return materials
    for edge, proposal in pairs:
        port = edge.output
        if not port or port.subject == 'player':
            continue
        origin = port.origin
        if port.event in ('became-tapped', 'permanent-sacrificed'):
            origin = 'battlefield'
        moves = port.event in ('permanent-sacrificed', 'permanent-returned', 'card-exiled', 'discard')
        proof = proposal.participants
        members = proof.assignments.get('object', ()) if proof and selected(edge, proposal) else ()
        for i, obj in enumerate(identities(edge, proposal)):
            if not isinstance(obj, str) or not obj.strip() or obj == 'player':
                continue
            material = materials.setdefault(obj, _Material())
            token = proposal.facts.get('token' if i == 0 else 'second_token') if i < 2 else None
            if members:
                member = members[i]
                if token is None:
                    token = _object_facts(member)['token']
                if not all(material.owner_agrees(owner, payer) for owner in _owners(member)):
                    return None
            if not material.use(origin, moves, token, taps=port.event == 'became-tapped'):
                return None
            slots = ('owner', 'object_owner') if i == 0 else ('second_owner',) if i == 1 else ()
            if not all(material.owner_agrees(proposal.facts.get(slot), payer) for slot in slots):
                return None
    return materials


@dataclass(frozen=True)
class PaymentRoles:
    """Relative player bindings for CEL. Receipts retain the original seat evidence."""

    owners: tuple[tuple[str, str | None], ...]
    payer: str | None
    casting: bool

    def project(self, facts: dict) -> dict:
        # A group member may have moved from the second slot to the
        # candidate slot. Scope the role by object, never by ordinal.
        projected = facts.copy()
        for identity, role in self.owners:
            if identity == facts.get('object'):
                projected['owner'] = projected['object_owner'] = role
            if identity == facts.get('second'):
                projected['second_owner'] = role
        if self.casting and self.payer is not None:
            projected['caster'] = 'you'
        return projected


def payment_roles(materials: dict[str, _Material], payer: str | None, *, casting: bool) -> PaymentRoles:
    """A seat alone says nothing about ownership relative to an unnamed payer."""
    bindings = []
    for obj, material in materials.items():
        name = material.named_owner
        role = material.relative_owner
        if name is not None and payer not in (None, 'you', 'opponent', 'player', 'either'):
            role = 'you' if name == payer else 'opponent'
        if role is not None or name is not None:
            bindings.append((obj, role))
    return PaymentRoles(tuple(bindings), payer, casting)


def with_materials(edge: Ability, proposal: Observation, materials: dict[str, _Material]) -> Observation:
    """Supply invariant status on a copy. Never give another role the selected object's evidence."""
    if not materials or not edge.output or edge.output.subject == 'player':
        return proposal
    proof = proposal.participants
    if proof and selected(edge, proposal):
        # A price can contain arbitrarily many members. The named Event slots
        # are projections of the first two, so supply the group itself and let
        # the normal binding path validate every member again.
        members = proof.assignments.get('object', ())
        group = []
        for member in members:
            value = materials.get(member.identity) if member.identity else None
            if value:
                token = value.token if member.token is None else member.token
                owner = member.owner if member.owner is not None else value.relative_owner or value.named_owner
                if token is not member.token or owner != member.owner:
                    member = replace(member, token=token, owner=owner)
            group.append(member)
        if any(a is not b for a, b in zip(members, group, strict=True)):
            proof = replace(proof, assignments={**proof.assignments, 'object': tuple(group)})
            return replace(proposal, participants=proof)
        return proposal
    facts = proposal.facts.copy()
    for slots, obj in zip(
        (('token', 'object_owner'), ('second_token', 'second_owner')), identities(edge, proposal), strict=False
    ):
        if not isinstance(obj, str) or obj not in materials:
            continue
        material = materials[obj]
        token, owner = slots
        if material.token is not None and facts.get(token) is None:
            facts[token] = material.token
        known = material.relative_owner or material.named_owner
        if known is not None and facts.get(owner) is None:
            facts[owner] = known
    return replace(proposal, facts=facts)


def unit_object(edge: Ability, proposal: Observation) -> str | None:
    """Color and reuse checks must agree about the contributed permanent."""
    objects = identities(edge, proposal)
    return objects[0] if len(objects) == 1 else None


def _object_facts(member: Member) -> dict[str, object]:
    """Project only participant attributes. A member cannot choose the actor or action."""
    return {
        **{name: value for name, value in member.facts.items() if name in OBJECT_FIELDS},
        'object': member.identity,
        'object_controller': member.controller,
        'object_owner': member.owner,
        'token': member.token if member.token is not None else member.facts.get('token'),
        'origin': member.zone,
        'tapped': member.facts.get('tapped'),
        'chosen_type': member.facts.get('chosen_type'),
        'origin_player': member.facts.get('origin_player'),
    }


_SECOND = {
    'object': 'second',
    'object_controller': 'second_controller',
    'object_owner': 'second_owner',
    'token': 'second_token',
    'origin': 'second_origin',
    'tapped': 'second_tapped',
}


def _owners(member: Member):
    """A relative role and a named seat can describe the same card owner."""
    return member.owner, member.facts.get('owner'), member.facts.get('object_owner')


def _card_owner(member: Member, index: int, facts: dict, actor: str) -> bool | None:
    """Check relative owners here and keep a named owner for the payer's seat check."""
    slots = ('owner', 'object_owner') if index == 0 else ('second_owner',) if index == 1 else ()
    owners = [*_owners(member), *(facts.get(key) for key in slots)]
    checks = []
    named = None
    for owner in owners:
        if owner in ('you', 'opponent'):
            checks.append(compare_values('eq', owner, actor))
        elif owner is not None:
            if named is not None:
                checks.append(compare_values('eq', named, owner))
            named = owner
    if member.owner is None and member.facts.get('origin_player') is None:
        checks.append(None)
    # Keep the two Event aliases consistent for the source-exclusion guard.
    for key in slots:
        facts[key] = named if named is not None else member.owner
    return conjunction(checks)


def _project(member: Member, index: int, facts: dict, *, card_payment: bool) -> bool | None:
    """Corroborate redundant facts before filling the two named Event roles."""
    checks = []
    values = _object_facts(member)
    values.update(owner=member.owner, controller=member.controller)
    for key, value in values.items():
        if value is None:
            continue
        if key in ('owner', 'object_owner'):
            # bind_materials has reconciled all owner aliases, including
            # relative and named evidence of the same seat.
            if not card_payment and index < 2:
                slot = _SECOND['object_owner'] if index else key
                if facts.get(slot) is None:
                    facts[slot] = value
            continue
        if member.facts.get(key) is not None:
            checks.append(compare_values('eq', member.facts[key], value, strict=True))
        if index > 1 or (index == 1 and key not in _SECOND):
            continue
        slot = _SECOND[key] if index else key
        if facts.get(slot) is None:
            facts[slot] = value
        else:
            checks.append(compare_values('eq', facts[slot], value, strict=True))
    return conjunction(checks)


def views(edge: Ability | None, proposal: Observation) -> tuple[Observation, ...]:
    """Selectors and prohibitions must not borrow another member's owner or other facts."""
    if edge is None or not selected(edge, proposal):
        return (proposal,)
    return _views(_members(edge, proposal), proposal)


def _views(group: tuple[Member, ...], proposal: Observation) -> tuple[Observation, ...]:
    if len(group) < 2:
        return (proposal,)
    result = [proposal]
    # The flat Event describes the first object. Subsequent members start
    # with just the shared action and named roles. Missing state is unknown.
    shared = {k: v for k, v in proposal.facts.items() if k not in OBJECT_FIELDS}
    for index, member in enumerate(group[1:], 1):
        facts = dict(shared, owner=member.owner, controller=member.controller)
        facts.update(_object_facts(member))
        if index == 1:
            for key, slot in _SECOND.items():
                if proposal.facts.get(slot) is not None:
                    facts[key] = proposal.facts[slot]
            facts['owner'] = facts['object_owner']
        elif proposal.event in ('card-exiled', 'discard'):
            # Later members have no named slot. Carry their concrete seat to
            # the same payer check that the first and second card receive.
            for owner in _owners(member):
                if owner not in (None, 'you', 'opponent'):
                    facts['owner'] = facts['object_owner'] = owner
                    break
        result.append(replace(proposal, facts=facts))
    return tuple(result)


def _crew_power(edge: Ability, group: tuple[Member, ...], proposal: Observation) -> bool | None:
    """CR 702.122a. Compare the exact signed sum at payment, without reading later snapshots."""
    number = edge.printed_number
    if not number or number.name != 'crew':
        return None
    total = 0
    for member in group:
        power = proposal.objects.get(member.identity, {}).get('power') if member.identity else None
        if type(power) is not int:
            return None
        total += power
    return compare_values('gte', total, number.value, strict=True)


def bind(edge: Ability, proposal: Observation) -> tuple[bool | None, Observation]:
    """Require distinct eligible members. Keep named restrictions on their original roles."""
    from pipeline.transforms.strategy.payment_evidence import cast_bound

    port = edge.output
    assert port and selected(edge, proposal)
    count = quantity(edge, proposal)
    assignment = proposal.participants
    if assignment and (assignment.edge is not edge or set(assignment.assignments) != {'object'}):
        return False, proposal
    group = _members(edge, proposal)
    if count is not None and (count < 1 or len(group) > count):
        return False, proposal
    facts = dict(proposal.facts)
    tapping = port.event == 'became-tapped'
    if len(group) < 2:
        if edge.requires_creature_tap and facts.get('second') is not None:
            return False, proposal
        # Only a paid partner can supply the second role. Leave it absent
        # so CEL can still prove an independent arm of a disjunction.
        for slot in _SECOND.values():
            facts.pop(slot, None)
    actor = facts.get('actor')
    # The whole-hand guard proves completeness independently of the group size.
    whole_hand = port.event == 'discard' and edge.payment_evidence and edge.payment_evidence.discard_hand
    complete = bool(group) if whole_hand else len(group) == count
    checks: list[bool | None] = [True if complete else None]
    if assignment:
        checks.append(compare_values('eq', assignment.actor, actor, strict=True))
        pool = assignment.pools.get('object')
        if (port.event == 'permanent-sacrificed' or edge.requires_creature_tap) and pool and pool.complete:
            # A complete pool can rule out a payment, but never selects a payer.
            candidates = [m.identity for m in pool.members if m.kind == 'object']
            if count is not None and len(candidates) < count:
                return False, proposal
            checks.append(covers(candidates, (m.identity for m in group)))
    if port.event != 'card-exiled' and facts.get('controller') is not None:
        checks.append(compare_values('eq', facts['controller'], actor, strict=True))
    card_payment = port.event in ('card-exiled', 'discard')
    # A spell on the stack cannot also supply a card or permanent for its own price.
    used = {edge.object_id} if cast_bound(edge) else set()
    if edge.cost and (
        (tapping and edge.cost.tap) or (port.event == 'permanent-sacrificed' and edge.cost.sacrifice_self)
    ):
        used.add(edge.object_id)
    for i, member in enumerate(group):
        if member.kind != 'object':
            return False, proposal
        obj = member.identity
        if not isinstance(obj, str) or not obj.strip() or obj == 'player':
            checks.append(None)
        elif obj in used:
            return False, proposal
        else:
            used.add(obj)
        if card_payment:
            checks.append(_card_owner(member, i, facts, port.actor))
        else:
            checks.append(compare_values('eq', member.controller, actor, strict=True))
        # Discard and sacrifice imply their origins. Supplied evidence must still agree.
        if port.event not in ('permanent-sacrificed', 'discard') or member.zone is not None:
            checks.append(compare_values('eq', member.zone, port.origin or 'battlefield', strict=True))
        if tapping:
            checks.append(compare_values('eq', member.facts.get('tapped'), False, strict=True))
            if obj and edge.requires_creature_tap:
                # A member cannot override contradictory pre-tap evidence for that occurrence.
                subject = proposal.objects.get(obj, {})
                for key, expected in (('zone', 'battlefield'), ('tapped', False), ('controller', actor)):
                    if key in subject:
                        checks.append(compare_values('eq', subject[key], expected, strict=True))
        if assignment:
            checks.append(_project(member, i, facts, card_payment=card_payment))
    if not card_payment and facts.get('controller') is None:
        facts['controller'] = facts.get('object_controller')
    bound = replace(proposal, facts=facts)
    # Move exclusions apply to every card. The full CEL program on the original
    # proposal owns named roles. Only the shared type restriction follows each
    # additional member of an X sacrifice, with independent evidence.
    selector = port
    if tapping and edge.payment_evidence and edge.payment_evidence.tap_count == 'any':
        # Every selected creature must pass the same source exclusion.
        checks.append(_crew_power(edge, group, proposal))
    elif not card_payment and port.event != 'permanent-returned':
        shared = (
            port.event == 'permanent-sacrificed'
            and edge.payment_evidence is not None
            and edge.payment_evidence.variable_sacrifice
            and requires_chosen_type(port.guards)
        )
        selector = port.model_copy(update={'guards': [Guard(condition='event.chosen_type')] if shared else []})
    for index, view in enumerate(_views(group, bound)):
        if card_payment and view.facts.get('token') is not None:
            checks.append(compare_values('eq', view.facts['token'], False, strict=True))
        if index:
            checks.append(view.check(selector, holder=edge.object_id, producer=True))
    return conjunction(checks), bound
