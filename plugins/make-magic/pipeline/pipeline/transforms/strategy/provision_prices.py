"""Declared alternative prices and generic discounts, conditional on an action.

These provisions select a starting price or modify its generic component. They
never establish an action, affordability, a payment, or a mana-value change.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self, cast

from pydantic import ConfigDict, Field, PositiveInt, model_validator

from pipeline.transforms.strategy import ability_participants as p
from pipeline.transforms.strategy.casting_costs import mana_symbols
from pipeline.transforms.strategy.cel_predicates import (
    compare_values,
    conjunction,
    disjoint,
    population_size,
)
from pipeline.transforms.strategy.cel_program import compile_scoped, evaluate_scoped
from pipeline.transforms.strategy.compiler_diagnostics import RuleViolation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.provision_regulation import Timing, names
from pipeline.transforms.strategy.result_references import ResultName

if TYPE_CHECKING:
    from pipeline.transforms.strategy.ability_contract import Ability, Cost


class AlternativeManaPayment(p.Closed):
    """One existing optional payment replaces only this source's mana cost."""

    kind: Literal['alternative-mana-payment']
    clause: p.Text
    payment: ResultName
    when: Literal['not-your-turn']


class WaiverEligibility(Timing):
    """The caster's battlefield at the time of the alternative cost election."""

    controls_commander: bool


class ManaCostWaiver(p.Closed):
    """A separate static ability lets the caster omit only this spell's mana cost.

    Use regulate.operation cast. Keep the spell's effects and additional costs
    on the spell ability. The election is optional. Leave payment and optional null.
    """

    model_config = ConfigDict(
        json_schema_extra={
            'examples': [
                {
                    'kind': 'mana-cost-waiver',
                    'clause': 'If you control a commander, you may cast this spell without paying its mana cost.',
                    'eligibility': 'controls_commander',
                }
            ]
        }
    )
    self_cast: ClassVar[bool] = True
    kind: Literal['mana-cost-waiver']
    clause: p.Text = Field(description='Cite the complete printed option, including its condition.')
    eligibility: p.Text = Field(
        description=f'Boolean CEL over {names(WaiverEligibility)}. '
        'Use controls_commander for any commander the caster controls as they cast this spell, regardless of owner.'
    )

    @model_validator(mode='after')
    def checked(self) -> Self:
        compile_scoped(self.eligibility, WaiverEligibility)
        return self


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


type OwnSpell = p.Spell[Literal['you']]


# Pydantic emits rightmost base fields first. Let the provider select the
# price kind before filling the CEL operand, as on the other price variants.
class _Threshold(p.Closed):
    kind: Literal['threshold']


class PriceThreshold(p.CountCondition, _Threshold):
    """Reduce once when the count qualifies at cost determination.

    regulate.disposition.clause already cites the threshold. Encode it once in per (kind threshold).
    Leave conditions empty on both the ability and the result for this predicate."""

    spell: Literal['self'] | OwnSpell
    eligible: p.Object[Literal['battlefield', 'graveyard'], None, Literal['you', 'either']]
    amount: PositiveInt


type CastPriceCount = (
    CommanderPriceCount | OwnSpell | p.Object[Literal['battlefield'], None, Literal['you', 'either']] | PriceThreshold
)


class GenericPriceReduction[Count: ControlledPriceCount | CastPriceCount](p.Closed):
    """Reduce by one generic mana per witness, with a floor of zero generic."""

    if CANONICAL:
        __doc__ = """Reduce generic mana only. For a discount per battlefield match, use an object in per.
        For a static cast discount use regulate.operation cast, disposition generic-price-reduction.
        Put the qualifying spell selector in per for a fixed one-mana discount on your spells.
        Use controller you, zone stack, guards [] and a Scryfall color or type fragment.
        For a fixed discount conditional on a count, use threshold with amount and a CEL condition on count.
        Cost determination reads eligible objects at snapshot objects."""

    kind: Literal['generic-price-reduction']
    clause: p.Text
    if TYPE_CHECKING:
        per: Count
        scope: Literal['activation', 'blitz', 'cast']
    elif not CANONICAL:
        scope: Literal['activation', 'blitz']
        per: ControlledPriceCount | CommanderPriceCount
    else:
        per: Count

        @property
        def scope(self) -> Literal['activation', 'blitz', 'cast']:
            if isinstance(self.per, (p.Spell, p.Object, PriceThreshold)):
                return 'cast'
            return 'activation' if isinstance(self.per, ControlledPriceCount) else 'blitz'

    @property
    def self_cast(self) -> bool:
        """The issuer is on the stack while determining its own price."""
        return isinstance(self.per, p.Object) or (isinstance(self.per, PriceThreshold) and self.per.spell == 'self')


class GrantedKeywordPrice(p.Closed):
    """The particular earlier blitz grant uses its spell's own mana cost."""

    kind: Literal['granted-keyword-price']
    clause: p.Text
    grant: p.DirectRef
    basis: Literal['spell-mana-cost']


if TYPE_CHECKING or CANONICAL:
    type Rule = AlternativeManaPayment | ManaCostWaiver | GenericPriceReduction | GrantedKeywordPrice
else:
    type Rule = AlternativeManaPayment | GenericPriceReduction | GrantedKeywordPrice


def validate(rule: Rule, ability: Ability, index: int, lines: tuple[str, ...]) -> None:
    """Check executable relationships on the entire owning declaration.

    The shared provision compiler checks exact citations and ordinary Outcome
    proof. This validator adds price-specific scope and supplier checks.
    """
    from pipeline.transforms.strategy import ability_contract as ac
    from pipeline.transforms.strategy import ability_events as ev
    from pipeline.transforms.strategy.bindings import Guard
    from pipeline.transforms.strategy.fragments import compile_fragment, object_fragment

    if not 0 <= index < len(ability.effects):
        raise ValueError('Price result must belong to its owning ability')
    if isinstance(rule, ManaCostWaiver):
        effect = ability.effects[index]
        if not isinstance(ability, ac.StaticAbility) or effect.payment or effect.optional is not None:
            raise ValueError('A self waiver is a static casting option without a separate payment or election')
    elif isinstance(rule, AlternativeManaPayment):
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
        elif rule.scope == 'cast':
            if not isinstance(ability, ac.StaticAbility):
                raise ValueError('A spell discount needs a static ability')
            per = rule.per
            spell = per.spell if isinstance(per, PriceThreshold) else per
            if isinstance(spell, p.Spell):
                if spell.controller != 'you' or spell.zone not in (None, 'stack') or spell.guards:
                    raise ValueError('Select your proposed spell with a stack fragment')
                compile_fragment(spell.fragment)
            if isinstance(per, (p.Object, PriceThreshold)):
                eligible = per.eligible if isinstance(per, PriceThreshold) else per
                if eligible.snapshot != 'objects':
                    raise ValueError('Count objects at cost determination')
                if eligible.zone == 'graveyard':
                    owner = Guard(condition='event.object_owner == event.actor')
                    if not (
                        eligible.controller == 'either'
                        and eligible.token is False
                        and len(eligible.guards) == 1
                        and eligible.guards[0].as_guard().same_constraints(owner)
                    ):
                        raise ValueError('Count cards in your graveyard by ownership')
                elif eligible.guards:
                    raise ValueError('Select battlefield objects with a price-time fragment')
                compile_fragment(object_fragment(eligible.fragment))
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
    from pipeline.transforms.strategy.ability_restrictions import _same_seat

    return _same_seat(left, right)


def discount_eligible(
    rule: GenericPriceReduction,
    *,
    route: str,
    payer: str | None,
    controller: str | None,
    card: Mapping[str, Any] | None = None,
) -> bool | None:
    """A spell filter follows the proposed cast across starting prices. Blitz only matches its own routes."""
    if rule.scope == 'cast':
        from pipeline.transforms.strategy.fragments import compile_fragment

        casting = route in ('mana', 'alternative', 'native-blitz', 'granted-blitz', 'other-alternative')
        spell = rule.per.spell if isinstance(rule.per, PriceThreshold) else rule.per
        matches_spell = compile_fragment(spell.fragment)(card or {}) if isinstance(spell, p.Spell) else True
        return conjunction((casting, _player_equal(payer, controller), matches_spell))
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
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.event_evidence import SourceAbilityId
    from pipeline.transforms.strategy.participant_assignments import CandidatePool


@dataclass(frozen=True)
class PriceAction:
    """Host-supplied proposal; a source citation never establishes an occurrence.

    The action identity and actor refer to one proposed cast or activation. The
    spell snapshot belongs to that identity. For a cast discount, supply the
    selected base price separately from the spell's printed mana cost.
    For a self discount, identity is the proposed Cast.subject on the bound holder.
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


def _waiver_eligible(
    rule: ManaCostWaiver,
    bound: BoundProvision,
    action: PriceAction,
    graph: CompiledGraph | None,
    battlefield: CandidatePool | None,
) -> bool | None:
    """Bind control at casting. Conflicting witnesses invalidate even a negated test."""
    from pipeline.transforms.strategy.combat_events import _identity

    if graph is None:
        return None
    if not bound.belongs_to(graph):
        raise ValueError('Price must belong to the supplied graph')
    from pipeline.transforms.strategy.action_values import controls_commander

    if (
        action.card is not None
        and 'mana_cost' in action.card
        and action.card['mana_cost'] != graph._cards[bound.position].get('mana_cost')
    ):
        return False
    try:
        control = controls_commander(graph, action.actor, bound.edge.object_id, battlefield)
    except ValueError:
        # A contradictory roster cannot authorize an alternative price, even under negation.
        return False
    facts = {
        'actor': _identity(action.actor),
        'controller': _identity(action.controller),
        'turn_player': _identity(action.turn_player),
        'controls_commander': control,
    }
    return evaluate_scoped(rule.eligibility, WaiverEligibility, {k: v for k, v in facts.items() if v is not None})


def _price_counts(
    graph: CompiledGraph | None,
    bound: BoundProvision,
    eligible: p.Object,
    action: PriceAction,
    pool: CandidatePool | None,
) -> range | None:
    """Bound the count in a complete pool without guessing unresolved current characteristics."""
    from pipeline.transforms.strategy.participant_assignments import _eligible

    if graph is None or pool is None or pool.complete is not True:
        return None
    if not bound.belongs_to(graph):
        raise ValueError('Price must belong to the supplied graph')
    seen: set[str] = set()
    matches: list[str] = []
    unresolved: list[str] = []
    for member in pool.members:
        if not member.identity or not member.identity.strip():
            return None
        if member.identity in seen:
            raise ValueError('Price pool repeats an occurrence identity')
        seen.add(member.identity)
        # Read Member.resolution as the supplied current view, including changed power.
        match = _eligible(graph, bound.edge, eligible, member, {}, action.actor, None, at_resolution=True)
        if match is None:
            if member.identity == action.identity:
                return None
            unresolved.append(member.identity)
        elif match:
            if member.identity == action.identity:
                raise ValueError('The proposed spell cannot also count as an object in another zone')
            matches.append(member.identity)
    minimum = population_size(tuple(matches))
    maximum = population_size((*matches, *unresolved)) if unresolved else minimum
    return range(minimum, maximum + 1)


def quote(
    bound: BoundProvision,
    action: PriceAction,
    *,
    count: PriceCountSnapshot | None = None,
    graph: CompiledGraph | None = None,
    pool: CandidatePool | None = None,
    other_elections: tuple[PriceAction, ...] = (),
) -> PriceQuote:
    """Evaluate one source-bound price without paying or simulating an action.

    A false answer excludes only this provision's route. Unproved ordinary
    Outcome requirements stay unknown and remain attached through bound.
    For a starting price, supply other elected prices only, never unselected
    offers. Each identity names one proposed cast (CR 118.9a, 702.152b).
    For discounts, supply the owning graph and a complete pool with current
    characteristics in Member.resolution. For a waiver, supply the battlefield
    at casting. The graph supplies commander designation by Member.position.
    A known commander controlled by the caster suffices in a partial pool.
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
    if not isinstance(bound.rule, (AlternativeManaPayment, ManaCostWaiver, GenericPriceReduction, GrantedKeywordPrice)):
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
    if isinstance(rule, (AlternativeManaPayment, ManaCostWaiver)):
        if isinstance(rule, ManaCostWaiver):
            eligible = _waiver_eligible(rule, bound, action, graph, pool)
            if action.card is not None:
                eligible = conjunction(
                    (eligible, compare_values('eq', action.card.get('oracle_id'), bound.edge.oracle_id))
                )
            cost = ac.Cost.mana_price('{0}')
        else:
            eligible = alternative_eligible(rule, payer=action.actor, turn_player=action.turn_player)
            cost = next(payment.cost for payment in owning.payments if payment.id == rule.payment)
        possible = conjunction(
            (
                action.route == 'alternative',
                identity,
                proof,
                eligible,
                _player_equal(action.actor, action.controller),
            )
        )
    elif isinstance(rule, GenericPriceReduction):
        possible = conjunction(
            (
                identity,
                proof,
                discount_eligible(
                    rule, route=action.route, payer=action.actor, controller=action.controller, card=action.card
                ),
            )
        )
        if isinstance(rule.per, p.Spell):
            amount = 1 if possible else None
        elif isinstance(rule.per, (p.Object, PriceThreshold)):
            per = rule.per
            if rule.self_cast:
                possible = conjunction(
                    (
                        possible,
                        compare_values('eq', action.identity, bound.edge.object_id),
                        compare_values('eq', (action.card or {}).get('oracle_id'), bound.edge.oracle_id),
                    )
                )
            eligible = per.eligible if isinstance(per, PriceThreshold) else per
            counts = _price_counts(graph, bound, eligible, action, pool) if possible is not False else None
            if isinstance(per, PriceThreshold):
                # CEL can test equality or a nonmonotone condition. The endpoints alone cannot settle it.
                outcomes = {per.matches(n) for n in counts} if counts else set()
                possible = conjunction((possible, outcomes.pop() if len(outcomes) == 1 else None))
                amount = per.amount if possible else None
            else:
                amount = counts[0] if possible and counts and len(counts) == 1 else None
        elif count is None or count.per != rule.per:
            amount = None
        else:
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
                cost = ac.Cost.mana_price(mana)
            else:
                possible = conjunction((possible, None))
    if other_elections and isinstance(rule, (AlternativeManaPayment, ManaCostWaiver, GrantedKeywordPrice)):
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
