"""Bind a consumed mana occurrence to a spell's optional resolution replacement.

These queries compare supplied occurrences. They do not spend mana, schedule a
trigger, resolve a spell, or emit an exile or cast without its required action.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from pydantic import field_validator

from pipeline.transforms.strategy import ability_participants as p
from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction
from pipeline.transforms.strategy.compiler_diagnostics import RuleViolation
from pipeline.transforms.strategy.fragments import compile_fragment
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.provision_exile import CastOffer, _Waiver
from pipeline.transforms.strategy.result_references import ResultName

if TYPE_CHECKING:
    from pipeline.transforms.strategy.ability_contract import Ability, Cost
    from pipeline.transforms.strategy.ability_provisions import BoundProvision
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.event_evidence import Ability as Edge
    from pipeline.transforms.strategy.event_evidence import Observation
    from pipeline.transforms.strategy.participant_assignments import Member


class PaidSpellResolutionExile(p.Closed):
    """A mana activation installs a payment-bound, optional delayed replacement."""

    kind: Literal['paid-spell-resolution-exile']
    clause: p.Text
    if TYPE_CHECKING or CANONICAL:
        mana: p.Operation[Literal['subject']]

        @field_validator('mana')
        @classmethod
        def mana_subject(cls, ref: p.Operation[Literal['subject']]) -> p.Operation[Literal['subject']]:
            # A mana port has one subject, including when the author names it explicitly.
            return ref if ref.role is None else ref.model_copy(update={'role': None})
    else:
        mana: p.DirectRef
    spell: p.Spell
    exile_group: ResultName
    optional: p.TrueFlag
    displacement: Literal['resolution-owner-graveyard']


class LinkedPaidExileOffer(p.Closed):
    """A later activation offers the same holder's still-linked cards for casting."""

    kind: Literal['linked-paid-exile-offer']
    clause: p.Text
    producer: p.Operation[Literal['action']]

    if TYPE_CHECKING or CANONICAL:

        @field_validator('producer')
        @classmethod
        def producer_action(cls, ref: p.Operation[Literal['action']]) -> p.Operation[Literal['action']]:
            return ref if ref.role else ref.model_copy(update={'role': 'action'})

    exile_group: ResultName
    optional: p.TrueFlag
    window: Literal['during-resolution']
    mana_cost: Literal['waived']


type Rule = PaidSpellResolutionExile | LinkedPaidExileOffer


def has_producer(offer: LinkedPaidExileOffer, earlier: list[Edge]) -> bool:
    """The linked group must have a surviving definition on the same card.

    This is a reference between declarations, not a prerequisite on activating
    the second ability. A player may activate it with nothing in exile.
    """
    from pipeline.transforms.strategy.ability_events import RuleResult

    return (
        sum(
            1
            for edge in earlier
            if edge.declaration
            and edge.declaration.id == offer.producer.origin
            and isinstance(effect := edge.printed_result, RuleResult)
            and isinstance(effect.rule, PaidSpellResolutionExile)
            and effect.rule.exile_group == offer.exile_group
        )
        == 1
    )


def validate(rule: Rule, ability: Ability, index: int, lines: tuple[str, ...]) -> None:
    """Only a prior local mana output can install this replacement.

    Citation and common Outcome fields belong to the shared admission layer.
    The later offer resolves its producer against another bound provision.
    """
    from pipeline.transforms.strategy import ability_contract as ac
    from pipeline.transforms.strategy import ability_events as ev

    if not isinstance(ability, ac.ActivatedAbility):
        raise ValueError('A paid-spell replacement or linked offer requires an activation')
    if not 0 <= index < len(ability.effects):
        raise ValueError('Provision result index is outside its ability')
    effect = ability.effects[index]
    if not isinstance(effect, ev.RuleResult) or effect.rule != rule:
        raise ValueError('Provision does not belong to the selected result')
    if isinstance(rule, LinkedPaidExileOffer):
        if rule.producer.role not in (None, 'action') or rule.producer.via is not None:
            raise ValueError('A linked offer requires a producer action')
        if rule.producer.origin == ability.id:
            raise ValueError('A linked offer cannot install its own earlier exile')
        return
    if not ability.id:
        raise ValueError('A linked mana producer requires an action identity')
    if not isinstance(rule.mana.origin, str) or rule.mana.role not in (None, 'subject') or rule.mana.via is not None:
        raise RuleViolation(
            'The mana receipt must identify one direct result',
            code='mana-receipt-reference',
            expected=(
                'provision.mana.from names one earlier mana-produced result_id in this activation, '
                'provision.mana.role=null or subject, provision.mana.via=null. '
                + (
                    'requires must name the same successful result in succeeded.'
                    if CANONICAL
                    else 'after[0].from names the same result with after[0].role=action.'
                )
            ),
            observed=f'provision.mana={rule.mana.model_dump_json()}',
        )
    prior = [e for e in ability.effects[:index] if e.result_id == rule.mana.origin]
    if len(prior) != 1 or not isinstance(prior[0], ev.ManaResult):
        raise ValueError('The receipt must name one earlier local mana output')
    if (
        len(effect.after) != 1
        or effect.after[0].origin != rule.mana.origin
        or effect.after[0].role != 'action'
        or effect.after[0].via is not None
        or prior[0].mode != effect.mode
    ):
        raise ValueError('The replacement requires the same successful mana result and mode')
    subject = prior[0].subject
    if (
        not isinstance(subject, p.Ref)
        or subject.origin != 'self'
        or subject.role not in (None, 'subject')
        or subject.via is not None
    ):
        raise ValueError('The mana output must belong to this holder')
    field = None
    if rule.spell.controller != 'you':
        field = 'controller'
    elif rule.spell.zone != 'stack':
        field = 'zone'
    elif rule.spell.guards:
        field = 'guards'
    if field:
        operand = 'replace.spell' if CANONICAL else 'provision.spell'
        raise RuleViolation(
            'The paid spell needs its caster and stack snapshot without unsupported guards',
            code='paid-spell-snapshot',
            expected=f'{operand}.controller=you, {operand}.zone=stack, {operand}.guards=[]',
            observed=(
                f'{operand}.controller={rule.spell.controller}, {operand}.zone={rule.spell.zone}, '
                f'{operand}.guards count={len(rule.spell.guards)}'
            ),
            suffix=f'/replace/spell/{field}' if CANONICAL else '',
        )
    compile_fragment(rule.spell.fragment)


@dataclass(frozen=True)
class ProductionIdentity:
    """Printed origin and runtime occurrence both identify the consumed mana."""

    holder: str | None
    action: str | None
    result: str | None
    position: int | None


@dataclass(frozen=True)
class CastPayment:
    """This identity belongs to the consuming cast, before it becomes cast."""

    mana: ProductionIdentity
    spell: str | None
    caster: str | None
    paid: bool | None
    purpose: Literal['casting', 'activation'] | None
    stage: Literal['payment', 'cast'] | None


@dataclass(frozen=True)
class ResolutionMove:
    """One proposed default move, including whose graveyard receives the card."""

    spell: str | None
    owner: str | None
    destination_owner: str | None
    origin: str | None
    destination: str | None
    is_card: bool | None
    cause: Literal['resolution', 'counter', 'other'] | None
    trigger_resolved: bool | None
    choose_exile: bool | None
    exile_occurrence: str | None = None

    def _default(self, spell: Member, *, copy: bool = False) -> bool | None:
        """Bind the proposed ordinary departure before any replacement."""
        return conjunction(
            (
                compare_values('eq', spell.identity, self.spell),
                compare_values('eq', self.origin, 'stack'),
                compare_values('eq', self.destination, 'graveyard'),
                compare_values('eq', self.owner, self.destination_owner),
                compare_values('eq', spell.owner, self.owner) if spell.owner is not None else True,
                compare_values('eq', self.is_card, not copy),
                compare_values('eq', self.cause, 'resolution'),
            )
        )

    def pending(self, graph: CompiledGraph, spell: Member, *, copy: bool = False) -> Observation | None:
        """CR 608.2. The default move of a resolving instant or sorcery also applies to a spell copy."""
        from pipeline.transforms.strategy.combat_events import _identity
        from pipeline.transforms.strategy.event_evidence import Observation

        pos = spell.position
        is_card = not copy
        identity = _identity(spell.identity)
        if (
            spell.kind != 'spell'
            or spell.zone != 'stack'
            or not identity
            or not _identity(spell.owner)
            or spell.facts.get('copy') is not copy
            or spell.facts.get('is_card') is not is_card
            or spell.token is True
            or self._default(spell, copy=copy) is not True
            or type(pos) is not int
            or not any(e.position == pos and p.event == 'spell-cast' for e, p in graph.native)
        ):
            return None
        face = graph._cards[pos]
        eligible = compile_fragment('t:instant or t:sorcery')
        if not eligible(face) or (spell.resolution is not None and not eligible(spell.resolution)):
            return None
        facts = {
            'object': spell.identity,
            'kind': spell.kind,
            'origin': self.origin,
            'destination': self.destination,
            'owner': self.owner,
            'destination_owner': self.destination_owner,
            'is_card': is_card,
            'copy': copy,
        }
        return Observation('card-enters-graveyard', facts, {identity: deepcopy(face)})


@dataclass(frozen=True)
class PaymentResolution:
    """Preserve the paid spell, exact producer, owning result, and dependencies."""

    bound: BoundProvision
    source: ProductionIdentity
    spell: str | None
    payment_linked: bool | None
    trigger_created: bool | None
    replacement: bool | None
    destination: str | None
    exile_occurrence: str | None
    dependencies: tuple[str, ...] = ('casting-payment', 'delayed-trigger-resolution', 'optional-choice')
    # Replacing any field must drop the original spell binding.
    _paid_face: tuple[int, dict] | None = field(init=False, default=None, repr=False, compare=False)


def _identity(left: ProductionIdentity, right: ProductionIdentity) -> bool | None:
    return conjunction(
        compare_values('eq', getattr(left, key), getattr(right, key))
        for key in ('holder', 'action', 'result', 'position')
    )


def payment_resolution(
    bound: BoundProvision,
    *,
    source: ProductionIdentity,
    payment: CastPayment,
    move: ResolutionMove,
    spell: Member,
    actor: str | None,
) -> PaymentResolution:
    """Check payment and replacement separately; declining does not undo the trigger.

    The caller supplies the paid spell's stack characteristics. A missing fact
    stays unknown. Contradictory known evidence rejects the proposed use.
    """
    from pipeline.transforms.strategy.participant_assignments import Member

    if not isinstance(spell, Member):
        raise ValueError('A payment requires a typed spell occurrence')
    rule = bound.rule
    if not isinstance(rule, PaidSpellResolutionExile):
        raise ValueError('Expected a bound paid-spell replacement')
    validate(rule, bound.declaration, bound.result_index, ())
    linked = conjunction(
        (
            bound.authentic(),
            compare_values('eq', source.position, bound.position),
            compare_values('eq', source.result, rule.mana.origin),
            # Token activations share the printed position and local result names.
            # Bind their creation route as well as the runtime activation receipt.
            compare_values('eq', source.holder, bound.edge.object_id) if bound.edge.holder else True,
            compare_values('eq', payment.mana.holder, bound.edge.object_id) if bound.edge.holder else True,
            _identity(source, payment.mana),
            compare_values('eq', payment.paid, True),
            compare_values('eq', payment.purpose, 'casting'),
            compare_values('eq', payment.stage, 'payment'),
            compare_values('eq', payment.caster, actor),
            compare_values('eq', payment.spell, payment.spell),
            compare_values('eq', spell.kind, 'spell'),
            compare_values('eq', spell.zone, 'stack'),
            compare_values('eq', spell.identity, payment.spell),
            compare_values('eq', spell.controller, payment.caster),
            compile_fragment(rule.spell.fragment)(spell.resolution or {}),
        )
    )
    applied = conjunction(
        (
            linked,
            move._default(spell),
            compare_values('eq', move.trigger_resolved, True),
            compare_values('eq', move.choose_exile, True),
        )
    )
    destination = 'exile' if applied is True else move.destination if applied is False else None
    occurrence = move.exile_occurrence if applied is True else None
    receipt = PaymentResolution(bound, source, payment.spell, linked, linked, applied, destination, occurrence)
    if type(spell.position) is int and spell.identity == str(spell.position) and spell.resolution is not None:
        object.__setattr__(receipt, '_paid_face', (spell.position, deepcopy(dict(spell.resolution))))
    return receipt


@dataclass(frozen=True)
class LinkedExile:
    """An occurrence must still occupy the exile produced by this replacement."""

    spell: str | None
    source_holder: str | None
    source_group: str | None
    exile_occurrence: str | None
    zone: str | None


def linked_exile(
    applied: PaymentResolution,
    exile: LinkedExile,
    *,
    holder: str | None,
    group: str | None,
    occurrence: str | None,
) -> bool | None:
    """Check one linked occurrence; multiple activations may populate one group."""
    rule = applied.bound.rule
    if not isinstance(rule, PaidSpellResolutionExile):
        raise ValueError('A linked exile requires a payment-bound replacement')
    return conjunction(
        (
            applied.payment_linked,
            applied.trigger_created,
            applied.replacement,
            compare_values('eq', applied.destination, 'exile'),
            compare_values('eq', applied.spell, exile.spell),
            compare_values('eq', applied.source.holder, exile.source_holder),
            compare_values('eq', holder, exile.source_holder),
            compare_values('eq', rule.exile_group, exile.source_group),
            compare_values('eq', group, rule.exile_group),
            compare_values('eq', applied.exile_occurrence, exile.exile_occurrence),
            compare_values('eq', occurrence, exile.exile_occurrence),
            compare_values('eq', exile.zone, 'exile'),
        )
    )


@dataclass(frozen=True, kw_only=True)
class LinkedCastOffer(CastOffer):
    """The offer waives only the selected spell's mana cost, conditional on activation."""

    bound: BoundProvision
    activation_cost: Cost
    dependencies: tuple[str, ...] = ('activation-payment', 'same-holder-linked-exile', 'during-resolution')


def cast_offer(
    bound: BoundProvision,
    applied: PaymentResolution,
    exile: LinkedExile,
    *,
    holder: str | None,
    occurrence: str | None,
    activated: bool | None,
    resolving: bool | None,
    graph: CompiledGraph | None = None,
    activator: str | None = None,
) -> LinkedCastOffer:
    """Check one proposed free cast against its exact holder and surviving exile.

    This permission adds no type, ownership, or mana-value filter to the linked
    group. Activation and additional spell costs remain separate dependencies.
    For allocation pass the graph and the player activating this release. The
    earlier spell's caster need not be the player who exercises the offer.
    """
    from pipeline.transforms.strategy.ability_contract import ActivatedAbility

    rule = bound.rule
    if not isinstance(rule, LinkedPaidExileOffer):
        raise ValueError('Expected a bound linked-exile casting offer')
    validate(rule, bound.declaration, bound.result_index, ())
    if not isinstance(bound.declaration, ActivatedAbility):
        raise ValueError('A linked offer requires its original activation price')
    possible = conjunction(
        (
            compare_values('eq', bound.position, applied.bound.position),
            bound.authentic(),
            applied.bound.authentic(),
            compare_values('eq', bound.edge.oracle_id, applied.bound.edge.oracle_id),
            compare_values('eq', bound.edge.object_id, applied.bound.edge.object_id),
            compare_values('eq', rule.producer.origin, applied.bound.declaration.id),
            linked_exile(applied, exile, holder=holder, group=rule.exile_group, occurrence=occurrence),
            compare_values('eq', activated, True),
            compare_values('eq', resolving, True),
        )
    )
    offer = LinkedCastOffer(possible, True, bound=bound, activation_cost=bound.declaration.cost)
    # As with an immediate exile offer, a position alone cannot stand for a
    # particular native spell. Discovery alone does not supply a waiver.
    face = applied._paid_face
    if (
        graph is not None
        and face is not None
        and 0 <= face[0] < len(graph._cards)
        and face[1] == graph._cards[face[0]]
        and bound.belongs_to(graph)
        and applied.bound.belongs_to(graph)
        and any(
            supplier and supplier.key == applied.bound.edge.created_by
            for supplier in graph.dependencies(applied.bound.edge)
        )
    ):
        actor = activator if activator and activator.strip() and activator != 'either' else None
        object.__setattr__(offer, '_waiver', _Waiver(graph, actor, frozenset({str(face[0])})))
    return offer
