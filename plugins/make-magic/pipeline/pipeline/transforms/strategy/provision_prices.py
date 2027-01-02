"""Declared alternative prices and generic discounts, conditional on an action.

These provisions select a starting price or modify its generic component. They
never establish an action, affordability, a payment, or a mana-value change.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

from pipeline.transforms.strategy import ability_participants as p
from pipeline.transforms.strategy.casting_costs import mana_symbols
from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction, disjoint
from pipeline.transforms.strategy.compiler_diagnostics import RuleViolation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.result_references import ResultName

if TYPE_CHECKING:
    from pipeline.transforms.strategy.ability_contract import Ability, Cost


class AlternativeManaPayment(p.Closed):
    """One existing optional payment replaces only this source's mana cost."""

    kind: Literal['alternative-mana-payment']
    clause: p.Text
    payment: ResultName
    when: Literal['not-your-turn']


class ControlledPriceCount(p.Closed):
    """Count qualifying controlled objects when determining this price."""

    kind: Literal['controlled-objects']
    eligible: p.Object


class CommanderPriceCount(p.Closed):
    """Count casts of the payer's commanders from the command zone this game."""

    kind: Literal['commander-casts']
    player: Literal['you']
    origin: Literal['command']
    period: Literal['game']


class GenericPriceReduction[Count: ControlledPriceCount | CommanderPriceCount](p.Closed):
    """Reduce by one generic mana per witness, with a floor of zero generic."""

    kind: Literal['generic-price-reduction']
    clause: p.Text
    if TYPE_CHECKING or not CANONICAL:
        scope: Literal['activation', 'blitz']
        per: ControlledPriceCount | CommanderPriceCount
    else:
        per: Count

        @property
        def scope(self) -> Literal['activation', 'blitz']:
            return 'activation' if isinstance(self.per, ControlledPriceCount) else 'blitz'


class GrantedKeywordPrice(p.Closed):
    """The particular earlier blitz grant uses its spell's own mana cost."""

    kind: Literal['granted-keyword-price']
    clause: p.Text
    grant: p.DirectRef
    basis: Literal['spell-mana-cost']


type Rule = AlternativeManaPayment | GenericPriceReduction | GrantedKeywordPrice


def validate(rule: Rule, ability: Ability, index: int, lines: tuple[str, ...]) -> None:
    """Check executable relationships on the entire owning declaration.

    The shared provision compiler checks exact citations and ordinary Outcome
    proof. This validator adds price-specific scope and supplier checks.
    """
    from pipeline.transforms.strategy import ability_contract as ac
    from pipeline.transforms.strategy import ability_events as ev
    from pipeline.transforms.strategy.fragments import compile_fragment

    if not 0 <= index < len(ability.effects):
        raise ValueError('Price result must belong to its owning ability')
    if isinstance(rule, AlternativeManaPayment):
        if not isinstance(ability, ac.StaticAbility):
            raise RuleViolation(
                'An alternative price is a static casting option',
                code='alternative-price-owner',
                expected='The optional payment and its alternative-mana-payment provision share a static ability.',
                observed=f'kind={ability.kind}, payment={rule.payment!r}',
            )
        payments = [payment for payment in ability.payments if payment.id == rule.payment]
        if len(payments) != 1 or not payments[0].optional:
            raise ValueError('Alternative price must reference one existing optional payment')
        effect = ability.effects[index]
        if effect.payment != rule.payment or payments[0].line != (effect.line or ability.line):
            raise ValueError('Alternative price must retain its same-line payment dependency')
    elif isinstance(rule, GenericPriceReduction):
        if rule.scope == 'activation':
            if not isinstance(ability, ac.ActivatedAbility) or not isinstance(rule.per, ControlledPriceCount):
                raise ValueError('This activation needs its own controlled-object discount')
            if ability.cost.mana is None:
                raise ValueError('An activation discount needs a mana component')
            mana_symbols(ability.cost.mana)
            eligible = rule.per.eligible
            if eligible.zone != 'battlefield' or eligible.controller != 'you' or eligible.destination is not None:
                raise ValueError('Count controlled battlefield objects without moving them')
            if eligible.snapshot != 'objects' or eligible.guards:
                raise ValueError('Count at price determination with an executable selector')
            compile_fragment(eligible.fragment)
        elif not isinstance(ability, ac.StaticAbility) or not isinstance(rule.per, CommanderPriceCount):
            raise ValueError('The blitz modifier uses the payer commander-cast history')
    else:
        if not isinstance(ability, ac.StaticAbility) or rule.grant.role is not None:
            field = 'grant.keyword' if CANONICAL else 'granted_keyword'
            operand = 'regulate.disposition.grant' if CANONICAL else 'provision.grant'
            raise RuleViolation(
                'Starting price must reference its granted keyword result',
                code='granted-price-reference',
                expected=(
                    f'kind=static. {operand}.from names one earlier ability-granted result_id with '
                    f'{field}=blitz on this declaration, {operand}.role=null, {operand}.via=null.'
                ),
                observed=f'kind={ability.kind}, {operand}={rule.grant.model_dump_json()}',
                suffix='/regulate/disposition/grant/role' if CANONICAL and rule.grant.role is not None else '',
            )
        grants = [result for result in ability.effects[:index] if result.result_id == rule.grant.origin]
        if len(grants) != 1 or not isinstance(grants[0], ev.GrantResult) or grants[0].granted_keyword != 'blitz':
            raise ValueError('Starting price needs one earlier blitz grant on this declaration')
        if not isinstance(grants[0].subject, (p.Spell, p.Ref)):
            raise ValueError('The granted price belongs to a spell identity')


def alternative_eligible(rule: AlternativeManaPayment, *, payer: str | None, turn_player: str | None) -> bool | None:
    """Only the alternative route is turn-gated; the ordinary route stays available."""
    if not payer or not turn_player or payer == 'either' or turn_player == 'either':
        return None
    return compare_values('ne', payer, turn_player)


def _player_equal(left: str | None, right: str | None) -> bool | None:
    """Side placeholders and blank strings do not establish player identity."""
    if not left or not right or not left.strip() or not right.strip() or 'either' in (left, right):
        return None
    return compare_values('eq', left, right)


def discount_eligible(
    rule: GenericPriceReduction, *, route: str, payer: str | None, controller: str | None
) -> bool | None:
    """Native and granted blitz share the discount, without the grant's MV test."""
    matches = route == 'activation' if rule.scope == 'activation' else route in ('native-blitz', 'granted-blitz')
    return conjunction((matches, _player_equal(payer, controller)))


def reduce_price(cost: Cost, count: int | None) -> Cost | None:
    """Return a locked conditional price while retaining every other cost field.

    A missing count cannot prove a total. Variable, colored, hybrid, snow and
    Phyrexian symbols stay intact. The caller supplies cost-determination evidence;
    no later change in the board or history mutates the returned frozen price.
    """
    if count is None:
        return None
    if type(count) is not int or count < 0:
        raise ValueError('A price count must be a nonnegative integer')
    if not cost.mana:
        raise ValueError('Generic reduction requires a mana component')
    symbols = mana_symbols(cost.mana)
    generic = max(0, sum(int(symbol) for symbol in symbols if symbol.isdecimal()) - count)
    rest = ''.join('{' + symbol + '}' for symbol in symbols if not symbol.isdecimal())
    mana = ('{' + str(generic) + '}' if generic else '') + rest
    return type(cost).model_validate({**cost.model_dump(), 'mana': mana or '{0}'})


if TYPE_CHECKING:
    from pipeline.transforms.strategy.ability_provisions import BoundProvision
    from pipeline.transforms.strategy.event_evidence import SourceAbilityId


@dataclass(frozen=True)
class PriceAction:
    """Host-supplied proposal; a source citation never establishes an occurrence.

    The action identity and actor refer to one proposed cast or activation. The
    optional spell snapshot belongs to that identity; native blitz supplies its
    selected printed base price separately from the spell's mana cost.
    """

    source: SourceAbilityId
    identity: str | None
    actor: str | None
    controller: str | None
    route: Literal['activation', 'mana', 'alternative', 'native-blitz', 'granted-blitz', 'other-alternative']
    turn_player: str | None = None
    card: Mapping[str, Any] | None = None
    base_price: Cost | None = None
    additional: tuple[Cost, ...] = ()
    dependencies: bool | None = None


@dataclass(frozen=True)
class PriceCountSnapshot:
    """A complete host count at cost determination, tied to its exact predicate."""

    player: str | None
    amount: int | None
    per: ControlledPriceCount | CommanderPriceCount


@dataclass(frozen=True)
class PriceQuote:
    """Static conditional price, retaining its bound proof and mandatory payments.

    possible reports whether this provision applies, not whether a cast is legal
    or affordable. The unchanged source mana cost is never a mana-value update.
    """

    possible: bool | None
    cost: Cost | None
    mandatory: tuple[Cost, ...]
    bound: BoundProvision


def quote(
    bound: BoundProvision,
    action: PriceAction,
    *,
    count: PriceCountSnapshot | None = None,
    other_elections: tuple[PriceAction, ...] = (),
) -> PriceQuote:
    """Evaluate one source-bound price without paying or simulating an action.

    A false answer excludes only this provision's route. Unproved ordinary
    Outcome requirements stay unknown and remain attached through bound.
    For a starting price, supply other elected prices only, never unselected
    offers. Each identity names one proposed cast (CR 118.9a, 702.152b).
    """
    from pipeline.transforms.strategy import ability_contract as ac
    from pipeline.transforms.strategy import ability_events as ev
    from pipeline.transforms.strategy.event_evidence import SourceAbilityId
    from pipeline.transforms.strategy.fragments import compile_fragment

    if not isinstance(action.source, SourceAbilityId) or action.source != bound.edge.source_id:
        raise ValueError('A price proposal must name the exact bound source ability')
    if not bound.authentic():
        raise ValueError('The price proof must retain its cited source and owning result')
    effect = bound.declaration.effects[bound.result_index]
    if not isinstance(bound.rule, (AlternativeManaPayment, GenericPriceReduction, GrantedKeywordPrice)):
        raise ValueError('Expected a price provision')
    rule = cast(Rule, bound.rule)
    validate(rule, bound.declaration, bound.result_index, ())
    owning = bound.declaration
    mandatory = tuple(payment.cost for payment in owning.payments if not payment.optional) + action.additional
    dependencies = bool(
        owning.conditions
        or owning.requires
        or effect.conditions
        or effect.requires
        or effect.guards
        or effect.after
        or effect.check
        or (effect.payment and not (isinstance(rule, AlternativeManaPayment) and effect.payment == rule.payment))
        or effect.mode
        or owning.choices
    )
    proof = action.dependencies if dependencies else True
    identity = True if action.identity and action.identity.strip() else None
    possible: bool | None
    cost: Cost | None = None
    if isinstance(rule, AlternativeManaPayment):
        possible = conjunction(
            (
                action.route == 'alternative',
                identity,
                proof,
                alternative_eligible(rule, payer=action.actor, turn_player=action.turn_player),
                _player_equal(action.actor, action.controller),
            )
        )
        payment = next(payment for payment in owning.payments if payment.id == rule.payment)
        cost = payment.cost
    elif isinstance(rule, GenericPriceReduction):
        possible = conjunction(
            (
                identity,
                proof,
                discount_eligible(rule, route=action.route, payer=action.actor, controller=action.controller),
            )
        )
        count_matches = count is not None and count.per == rule.per
        if not count_matches:
            amount = None
        else:
            assert count is not None
            player = _player_equal(count.player, action.actor)
            possible = conjunction((possible, player))
            amount = count.amount
        base = owning.cost if isinstance(owning, ac.ActivatedAbility) else action.base_price
        cost = reduce_price(base, amount) if base is not None else None
        if cost is None:
            possible = conjunction((possible, None))
    else:
        grant_rule = cast(GrantedKeywordPrice, rule)
        grant_name = grant_rule.grant.origin
        grant = next(result for result in owning.effects[: bound.result_index] if result.result_id == grant_name)
        assert isinstance(grant, ev.GrantResult)
        subject = grant.subject
        if not isinstance(subject, p.Spell):
            # A named selection needs its own proven assignment; this consumer
            # cannot replace that proof with an arbitrary spell snapshot.
            possible = None
        else:
            same_player = _player_equal(action.actor, action.controller)
            if subject.controller in (None, 'either'):
                controller = True
            elif subject.controller == 'you':
                controller = same_player
            elif subject.controller == 'opponent':
                controller = None if same_player is None else not same_player
            else:
                controller = None
            facts = {
                'object': action.identity,
                'object_controller': action.actor,
                'actor': action.actor,
                'caster': None if same_player is None else 'you' if same_player else 'opponent',
            }
            objects = {action.identity: dict(action.card or {})} if action.identity else {}
            guards = [guard.as_guard().check(facts, objects) for guard in (*subject.guards, *grant.guards)]
            grant_dependencies = bool(
                grant.conditions or grant.requires or grant.after or grant.check or grant.payment or grant.mode
            )
            possible = conjunction(
                (
                    action.route == 'granted-blitz',
                    identity,
                    proof,
                    action.dependencies if grant_dependencies else True,
                    controller,
                    subject.zone in (None, 'stack'),
                    compile_fragment(subject.fragment)(action.card or {}),
                    *guards,
                )
            )
            mana = (action.card or {}).get('mana_cost')
            if isinstance(mana, str) and mana:
                cost = ac.Cost(mana=mana, events=(), loyalty=None, crew_power=None, additional=None)
            else:
                possible = conjunction((possible, None))
    if other_elections and isinstance(rule, (AlternativeManaPayment, GrantedKeywordPrice)):
        # A reduction can coexist with a chosen starting price. Two elected
        # alternatives cannot, even when both offers have identical costs.
        competing = (other.identity for other in other_elections if other.route != 'activation')
        possible = conjunction((possible, disjoint((action.identity,), competing)))
    return PriceQuote(possible, cost, mandatory, bound)


def owns_alternative_payment(ability: Ability, payment: object) -> bool:
    """Distinguish a typed alternative starting price from a contingent payment.

    The compiler still creates ordinary payment ports and validates their cost.
    This hook only avoids applying the unrelated 'if you do' offer grammar to a
    source-cited alternative price. A malformed typed claim is rejected.
    """
    from pipeline.transforms.strategy import ability_events as ev

    alternatives = [
        (index, effect)
        for index, effect in enumerate(ability.effects)
        if isinstance(effect, ev.RuleResult) and isinstance(effect.rule, AlternativeManaPayment)
    ]
    if not alternatives:
        return False
    if len(alternatives) != 1 or len(ability.payments) != 1 or ability.payments[0] is not payment:
        raise ValueError('Alternative price must own one unambiguous payment')
    index, effect = alternatives[0]
    alternative = effect.rule
    assert isinstance(alternative, AlternativeManaPayment)
    validate(alternative, ability, index, ())
    if effect.payment != alternative.payment:
        raise ValueError('The alternative price result must retain its payment dependency')
    return True
