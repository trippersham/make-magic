"""Action-local announced values annotate existing payments and Event results.

These rules establish symbolic equalities, not payment or resolution. The ordinary
Event owns its participant and dependencies; the annotation only supplies a scalar.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import Field

from pipeline.transforms.strategy import ability_participants as p
from pipeline.transforms.strategy import cel_predicates as cel
from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pipeline.transforms.strategy import ability_contract as ac
    from pipeline.transforms.strategy.ability_contract import Ability
    from pipeline.transforms.strategy.ability_provisions import BoundProvision
    from pipeline.transforms.strategy.action_values import ActionValues
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.event_evidence import Ability as Edge
    from pipeline.transforms.strategy.event_evidence import SourceAbilityId
    from pipeline.transforms.strategy.participant_assignments import AssignmentResult, CandidatePool, Member
    from pipeline.transforms.strategy.typed_guards import PredicateContext


class SacrificeValue(p.Closed):
    """The exact count supplements the owning cost's sacrifice selector."""

    kind: Literal['activation-sacrifice-count']
    clause: p.Text
    amount: p.ChosenX = Field(description='Use the original choice for the locked sacrifice price.')


class StatValue(p.Closed):
    """A signed modifier on the participant of one earlier stat-change Event."""

    kind: Literal['signed-stat-value']
    clause: p.Text
    amount: p.EffectiveX = Field(description='Use effective X for this result, even if fewer results succeed.')
    result_index: Annotated[int, Field(ge=0)]
    power: Literal[-1, 1]
    toughness: Literal[-1, 1]
    until: Literal['end-of-turn']


class QuantityValue(p.Closed):
    """An exact multiplicity on an earlier Investigate operation."""

    kind: Literal['event-quantity']
    clause: p.Text
    amount: p.EffectiveX = Field(description='Use effective X for this result, even if fewer results succeed.')
    result_index: Annotated[int, Field(ge=0)]


type Rule = SacrificeValue | StatValue | QuantityValue


def project_values(action: Ability) -> Ability:
    """Derive the existing graph rules once, leaving the authored operations and indices intact."""
    from pipeline.transforms.strategy import ability_contract as ac
    from pipeline.transforms.strategy import ability_events as ev
    from pipeline.transforms.strategy.ability_costs import ChosenSacrifice

    if any(isinstance(effect, ev.DerivedValue) for effect in action.effects):
        return action
    derived = []

    def bind(value: Rule, owner: ev.Outcome | None = None) -> None:
        derived.append(
            ev.DerivedValue.model_validate(
                {
                    'value': value,
                    'line': owner.line if owner else None,
                    'payment': owner.payment if owner else None,
                    'mode': owner.mode if owner else None,
                    'conditions': [],
                    'requires': [],
                    'guards': [],
                    'result_id': None,
                    'optional': None,
                }
            )
        )

    if isinstance(action, ac.ActivatedAbility):
        for op in action.cost.events:
            if isinstance(op, ChosenSacrifice):
                bind(SacrificeValue(kind='activation-sacrifice-count', clause=op.clause, amount=op.quantity))
    for index, result in enumerate(action.effects):
        if isinstance(result, ev.SignedStatResult):
            delta = result.delta
            bind(
                StatValue(
                    kind='signed-stat-value',
                    clause=delta.clause,
                    result_index=index,
                    amount=delta.per,
                    power=delta.power,
                    toughness=delta.toughness,
                    until=delta.until,
                ),
                result,
            )
        elif isinstance(result, ev.InvestigateResult):
            bind(
                QuantityValue(kind='event-quantity', clause=result.clause, amount=result.quantity, result_index=index),
                result,
            )
    if not derived:
        return action
    return action.model_copy(update={'effects': [*action.effects, *derived]})


def validate(rule: Rule, ability: Ability, index: int, lines: tuple[str, ...]) -> None:
    """Require a compatible operation on this action and a backward local link."""
    from pipeline.transforms.strategy import ability_contract as ac
    from pipeline.transforms.strategy import ability_events as ev

    if isinstance(rule, SacrificeValue):
        if not isinstance(ability, ac.ActivatedAbility) or ability.kind != 'activated':
            raise ValueError('A variable activation sacrifice needs its owning activation')
        if ability.cost.sacrifice is None or ability.cost.sacrifice_count is not None or ability.cost.additional:
            raise ValueError('A variable sacrifice must annotate one uncounted sacrifice component')
        return
    if not 0 <= rule.result_index < index or rule.result_index >= len(ability.effects):
        raise ValueError('A value must reference an earlier result on this action')
    result = ability.effects[rule.result_index]
    if isinstance(result, (ev.SignedStatResult, ev.InvestigateResult)) and ability.kind not in ('activated', 'spell'):
        raise ValueError('An action value needs its owning spell or activation')
    if isinstance(rule, StatValue):
        if not isinstance(result, ev.ObjectResult) or result.event != 'power-toughness-changed':
            raise ValueError('A signed modifier needs its existing stat-change Event')
        if not isinstance(result.subject, p.Ref) or not isinstance(result.subject.origin, str):
            raise ValueError('A signed modifier needs one named participant')
        targets = getattr(ability, 'targets', ())
        if not any(t.id == result.subject.origin for t in targets):
            raise ValueError('The modified participant must belong to this action')
        if isinstance(ability, ac.ActivatedAbility) and ability.cost.sacrifice is not None:
            prices = [
                (i, e.rule)
                for i, e in enumerate(ability.effects[:index])
                if isinstance(e, ev.RuleResult) and isinstance(e.rule, SacrificeValue)
            ]
            if len(prices) != 1:
                raise ValueError('A shared variable sacrifice needs one earlier exact price annotation')
            validate(prices[0][1], ability, prices[0][0], lines)
    elif not (
        isinstance(result, ev.InvestigateResult)
        or (isinstance(result, ev.KeywordEffect) and result.rule == 'investigate' and result.quantity is None)
        or (isinstance(result, ev.PlayerResult) and result.event == 'investigate')
    ):
        raise ValueError('An exact Investigate quantity needs its existing uncounted operation')
    if index < len(ability.effects):
        annotation = ability.effects[index]
        if annotation.mode != result.mode or annotation.payment != result.payment:
            raise ValueError('A value must retain its operation mode and payment scope')


def price_citations(ability: ac.ActivatedAbility, price: str) -> tuple[str, ...]:
    """A typed X count can cite the exact price without repeating it in conditions."""
    from pipeline.transforms.strategy import ability_events as ev
    from pipeline.transforms.strategy.payment_selectors import price_clauses

    claims = [
        (i, e, e.rule)
        for i, e in enumerate(ability.effects)
        if isinstance(e, ev.RuleResult) and isinstance(e.rule, SacrificeValue)
    ]
    if not claims:
        return tuple(ability.conditions)
    index, claim, rule = claims[0]
    if (
        len(claims) != 1
        or not rule.clause.startswith('Sacrifice X ')
        or rule.clause not in price_clauses(price)
        or (claim.line or ability.line) != ability.line
        or claim.payment
        or claim.mode
        or claim.after
        or claim.check
        or claim.guards
        or claim.requires
        or claim.optional
        or claim.result_id
    ):
        raise ValueError('An announced sacrifice count must belong to the whole activation')
    validate(rule, ability, index, ())
    return (*ability.conditions, rule.clause)


def signed_amount(amount: int | None, sign: Literal[-1, 1]) -> int | None:
    """Keep zero and an unavailable announcement distinct. An unchanged quantity needs no arithmetic."""
    if amount is not None and (type(amount) is not int or amount < 0):
        raise ValueError('Announced X must be a nonnegative integer')
    if type(sign) is not int or sign not in (-1, 1):
        raise ValueError('A signed scalar needs a unit sign')
    return amount if amount is None or sign == 1 else cel.scale(amount, sign)


@dataclass(frozen=True, slots=True)
class ValueContext:
    """A proposed use of the exact source action; unknown facts stay explicit."""

    source: SourceAbilityId
    announced_x: int | None = None
    sacrificed: int | None = None
    resolves: bool | None = None
    action: ActionValues | None = None

    def amount(self, edge: Edge, *, effective: bool) -> int | None:
        """A legacy scalar can never overwrite an occurrence or establish a modifier."""
        legacy = signed_amount(self.announced_x, 1)
        use = self.action
        if use is None:
            return None
        if not use.owns(use.graph, edge) or (legacy is not None and legacy != use.chosen_x):
            raise ValueError('Value evidence must belong to one action and choice')
        return use.effective_x if effective else use.chosen_x


@dataclass(frozen=True, slots=True)
class ValueProof:
    """A conditional scalar result with the complete original route provenance.

    ``possible`` checks the scalar relationship only. Mana payment, participant
    eligibility and action timing remain the owning route's prerequisites.
    """

    bound: BoundProvision
    possible: bool | None
    amount: int | None
    power: int | None = None
    toughness: int | None = None
    result_index: int | None = None


def evaluate(bound: BoundProvision, context: ValueContext) -> ValueProof:
    """Inspect static values conditional on the cited activation or resolving spell.

    ``resolves`` is evidence supplied by a caller, never inferred from the count
    of successful exiles. Missing resolution evidence cannot prove a consequence.
    """
    rule = bound.rule
    if not isinstance(rule, (SacrificeValue, StatValue, QuantityValue)):
        raise ValueError('Expected a bound action value')
    if context.source != bound.edge.source_id or context.source.position != bound.position:
        raise ValueError('Value context belongs to a different source action')
    if not bound.authentic():
        raise ValueError('Bound value does not match its owning result')
    validate(rule, bound.declaration, bound.result_index, ())
    amount = context.amount(bound.edge, effective=rule.amount.property == 'effective_x')
    if isinstance(rule, SacrificeValue):
        paid = signed_amount(context.sacrificed, 1)
        possible = compare_values('eq', amount, paid)
        return ValueProof(bound, possible, amount)
    possible = False if context.resolves is False else None if amount is None else context.resolves
    if isinstance(rule, StatValue):
        return ValueProof(
            bound,
            possible,
            amount,
            signed_amount(amount, rule.power),
            signed_amount(amount, rule.toughness),
            rule.result_index,
        )
    return ValueProof(bound, possible, amount, result_index=rule.result_index)


@dataclass(frozen=True, slots=True)
class Proposal:
    """Joint evidence for a proposed action, before replacing any individual results."""

    possible: bool | None
    selection: AssignmentResult
    values: tuple[ValueProof, ...]


def propose(
    graph: CompiledGraph,
    edge: Edge,
    proposal: ValueContext,
    assignments: Mapping[str, tuple[Member, ...]],
    *,
    actor: str | None = None,
    context: PredicateContext | None = None,
    pools: Mapping[str, CandidatePool] | None = None,
) -> Proposal:
    """Bind X once across selection, the cost and every dependent value on this route.

    The caller supplies a single announcement. Neither a later success count nor
    an independently computed result can substitute for it. The joint verdict
    concerns only selection and value requirements, not full ability resolution.
    """
    from pipeline.transforms.strategy import ability_contract as ac
    from pipeline.transforms.strategy import ability_events as ev
    from pipeline.transforms.strategy.participant_assignments import AssignmentResult

    if not any(candidate is edge for candidate in graph.abilities) or edge.source_id != proposal.source:
        raise ValueError('The action must be an admitted route of the proposed source')
    if edge.declaration is None:
        raise ValueError('An announcement needs its owning declaration')

    use = proposal.action
    if use is not None:
        if not use.owns(graph, edge) or actor not in (None, use.actor):
            raise ValueError('This choice belongs to a different action or actor')
        actor = use.actor
        expected_context = use.context()
        if context is None:
            context = expected_context
        else:
            if (
                context.action not in (None, use.source)
                or context.announcement not in (None, use)
                or any(context.facts.get(k, v) != v for k, v in expected_context.facts.items())
            ):
                raise ValueError('The guard must check the same action occurrence')
            context = replace(
                context, action=use.source, announcement=use, facts={**context.facts, **expected_context.facts}
            )
    elif context and context.announcement is not None:
        raise ValueError('Pass the action receipt on the proposal')
    if isinstance(edge.declaration, ac.Selecting) and edge.declaration.targets:
        selection = graph.participants(
            edge, assignments, actor=actor, pools=pools, context=context, stack_identity=use.identity if use else None
        )
    elif assignments or pools:
        raise ValueError('No selections on this action')
    else:
        selection = AssignmentResult(True, {})
    expected = {
        i
        for i, effect in enumerate(edge.declaration.effects)
        if isinstance(effect, ev.RuleResult)
        and isinstance(effect.rule, (SacrificeValue, StatValue, QuantityValue))
        and effect.mode in (None, edge.mode)
    }
    proofs = tuple(
        evaluate(bound, proposal)
        for bound in graph.provisions
        if bound.declaration is edge.declaration
        and bound.edge.source_id == edge.source_id
        and bound.edge.action_id == edge.action_id
        and bound.edge.mode in (None, edge.mode)
        and bound.result_index in expected
    )
    complete = {proof.bound.result_index for proof in proofs} == expected
    checks = [selection.possible, True if complete else None, *(proof.possible for proof in proofs)]
    result = edge.printed_result
    if context and isinstance(result, ev.SignedStatResult) and isinstance(result.subject, p.Ref):
        from pipeline.transforms.strategy.ability_selection import is_targeting
        from pipeline.transforms.strategy.participant_assignments import current_target, named_participant

        # A resolution snapshot qualifies the stat change alone. The original
        # selection and the amount already paid remain independently observable.
        for slot in getattr(edge.declaration, 'targets', ()):
            if slot.id == result.subject.origin and slot.mode in (None, edge.mode) and is_targeting(slot):
                for member in assignments.get(slot.id, ()):
                    if context.resolution is not None or member.resolution is not None:
                        checks.append(
                            current_target(graph, edge, context, assignments, actor, named_participant(slot), member)
                        )
    possible = conjunction(checks)
    return Proposal(possible, selection, proofs)
