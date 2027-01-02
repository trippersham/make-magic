"""Find action rules without treating a grant, quote or linked offer as a use.

The executor still needs its own evidence. A cast proposal alone cannot supply
an exile receipt, a turn window, a price count or an activation payment.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from pipeline.transforms.strategy import adventure_rules, cleave_rules, companion_rules, fuse_rules, splice_rules
from pipeline.transforms.strategy import provision_permissions as permissions
from pipeline.transforms.strategy import provision_prices as prices
from pipeline.transforms.strategy.ability_events import PlayResult
from pipeline.transforms.strategy.cel_predicates import conjunction
from pipeline.transforms.strategy.provision_exile import ExileCast
from pipeline.transforms.strategy.provision_foundry import LinkedPaidExileOffer
from pipeline.transforms.strategy.provision_land import LandOrigin, LandRule
from pipeline.transforms.strategy.provision_regulation import ActivationLimit
from pipeline.transforms.strategy.regulations import Action, Activate, BanEvidence, Cast, Regulation

if TYPE_CHECKING:
    from pipeline.transforms.strategy.ability_provisions import BoundProvision
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.event_evidence import Ability
    from pipeline.transforms.strategy.participant_assignments import Member
    from pipeline.transforms.strategy.provision_schema import Rule

type Proposal = Action | permissions.ProposedAction | companion_rules.SpecialAction
type Operation = Literal['cast', 'activate', 'attack', 'block', 'assign-combat-damage', 'untap']


@dataclass(frozen=True, slots=True)
class ProvisionRegulation:
    """Pass the original bound result to evaluate, quote, offers or cast_offer."""

    bound: BoundProvision
    operation: Operation
    verb: Literal['regulate'] = 'regulate'

    @property
    def edge(self) -> Ability:
        return self.bound.edge

    @property
    def role(self) -> str:
        """Identify the admitted term without evaluating its prerequisites."""
        return self.bound.rule.kind


@dataclass(frozen=True, slots=True)
class LandRegulation:
    """The printed play permission stays on its own edge, including its exact land selector."""

    edge: Ability
    operation: Literal['play-land'] = 'play-land'
    verb: Literal['regulate'] = 'regulate'
    bound: BoundProvision | None = None

    @property
    def role(self) -> str:
        """Expose the same discovery roles for both author contracts."""
        if self.bound and isinstance(self.bound.rule, LandRule):
            disposition = self.bound.rule.disposition
            if isinstance(disposition, LandOrigin) and disposition.origin == 'library-top':
                return 'from-top'
            return disposition.kind
        play = self.edge.permission
        if not isinstance(play, PlayResult):
            raise ValueError('Missing land permission')
        return 'from-top' if play.from_top else 'additional-plays'

    def evaluate(
        self,
        graph: CompiledGraph,
        action: permissions.ProposedAction,
        card: Member,
        facts: permissions.PermissionFacts,
        *,
        charge_counters: int | None = None,
    ) -> bool | None:
        """Use only the canonical rule admitted on this exact edge."""
        from pipeline.transforms.strategy.provision_land import evaluate

        if self.bound is None or self.edge is not self.bound.edge:
            raise ValueError('Expected the bound land regulation for this edge')
        return evaluate(graph, self.bound, action, card, facts, charge_counters=charge_counters)


type Route = (
    Regulation
    | ProvisionRegulation
    | LandRegulation
    | adventure_rules.Adventure
    | cleave_rules.Cleave
    | companion_rules.Companion
    | fuse_rules.SplitSpell
    | splice_rules.Splice
)


def _operation(rule: Rule) -> Operation | None:
    if isinstance(rule, (permissions.ActivationProhibition, permissions.ActivationManaAnyColor)):
        return 'activate'
    if isinstance(rule, permissions.CombatProhibition):
        return rule.operation
    if isinstance(rule, permissions.BlockingProhibition):
        return 'block'
    if isinstance(rule, permissions.UntapProhibition):
        return 'untap'
    if isinstance(rule, permissions.AttackAlone):
        return 'attack'
    if isinstance(rule, permissions.CombatAssignmentProhibition):
        return 'assign-combat-damage'
    if isinstance(rule, prices.GenericPriceReduction):
        return 'activate' if rule.scope == 'activation' else 'cast'
    if isinstance(
        rule,
        (
            permissions.CastingAsFlash,
            permissions.CastProhibition,
            permissions.CastManaValueProhibition,
            prices.AlternativeManaPayment,
            prices.ManaCostWaiver,
            prices.GrantedKeywordPrice,
            ExileCast,
            LinkedPaidExileOffer,
        ),
    ):
        return 'cast'
    return None


def _candidates(graph: CompiledGraph, action: Proposal | None) -> Iterator[Route]:
    if action is None or isinstance(action, companion_rules.SpecialAction):
        yield from companion_rules.bound(graph, action)
        if action is not None:
            return
    if action is None or (
        isinstance(action, (Cast, permissions.ProposedAction))
        and action.kind == 'cast'
        and (action.origin if isinstance(action, Cast) else action.source_zone) in (None, 'exile')
    ):
        yield from adventure_rules.bound(graph, action.subject if action else None)
    if action is None or isinstance(action, Cast):
        yield from cleave_rules.bound(graph, action)
        yield from fuse_rules.bound(graph, action)
        yield from splice_rules.bound(graph, action)
    if isinstance(action, (Cast, Activate)):
        yield from graph.regulations_for(action)
    else:
        for route in graph.regulations:
            if action is None or (not isinstance(route.rule, ActivationLimit) and route.rule.operation == action.kind):
                yield route

    if action is None or action.kind == 'play-land':
        for edge in graph.abilities:
            if isinstance(edge.permission, PlayResult):
                yield LandRegulation(edge)
    for item in graph.provisions:
        if isinstance(item.rule, LandRule):
            if action is None or action.kind == item.rule.operation:
                yield LandRegulation(item.edge, bound=item)
            continue
        operation = _operation(item.rule)
        if not operation or (action and operation != action.kind):
            continue
        if isinstance(item.rule, (ExileCast, LinkedPaidExileOffer)) and isinstance(
            action, (Cast, permissions.ProposedAction)
        ):
            origin = action.origin if isinstance(action, Cast) else action.source_zone
            if origin not in (None, 'exile'):
                continue
        if isinstance(item.rule, (prices.GenericPriceReduction, prices.ManaCostWaiver)):
            if isinstance(action, Activate) and action.ability is not None and action.ability != item.edge.source_id:
                continue
            if item.rule.self_cast and action and action.subject not in (None, item.edge.object_id):
                continue
        yield ProvisionRegulation(item, operation)


def discover(graph: CompiledGraph, action: Proposal | None, source: Ability | None) -> tuple[Route, ...]:
    """Filter the same admitted edges by proposal, issuing Ability or both."""
    if source is not None and not any(edge is source for edge in graph.abilities):
        raise ValueError('Unbound regulation source')
    return tuple(
        route
        for route in _candidates(graph, action)
        if source is None
        or route.edge.source_id == source.source_id
        or (isinstance(route, fuse_rules.SplitSpell) and source is route.citations[1])
    )


def _proposal(action: Action) -> permissions.ProposedAction:
    """Carry the exact proposal into the permission evaluator without a second caller-supplied identity."""
    if isinstance(action, Cast):
        return permissions.ProposedAction(
            action.kind, action.actor, action.subject, source_zone=action.origin, mana_value=action.mana_value
        )
    return permissions.ProposedAction(
        action.kind,
        action.actor,
        action.subject,
        source_zone=action.source_zone,
        source_types=action.source_types,
        mana_ability=action.mana_ability,
    )


def check_prohibitions(graph: CompiledGraph, actions: Sequence[Action], bans: Sequence[BanEvidence]) -> bool | None:
    """Only the admitted edge can supply a rule. Missing facts can still exclude a nonmatching ban."""
    evidence: dict[tuple[int, int], permissions.PermissionFacts] = {}
    for action, edge, facts in bans:
        key = id(action), id(edge)
        if key in evidence:
            raise ValueError('Supply at most one set of facts per proposal and prohibition')
        evidence[key] = facts

    allowed = []
    for action in actions:
        for route in graph.discover_regulations(action):
            if not isinstance(route, ProvisionRegulation) or not isinstance(
                route.bound.rule,
                (permissions.CastProhibition, permissions.CastManaValueProhibition, permissions.ActivationProhibition),
            ):
                continue
            edge = route.edge
            facts = evidence.pop((id(action), id(edge)), None)
            if facts is None:
                facts = permissions.PermissionFacts(edge.position, None, None)
            elif facts.source is not None and facts.source != edge.object_id:
                raise ValueError('Prohibition evidence belongs to another holder')
            decision = permissions.evaluate(route.bound, _proposal(action), facts)
            allowed.append(None if decision.applies is None else not decision.applies)
    if evidence:
        raise ValueError('Prohibition evidence needs this proposal and its admitted prohibition edge')
    return conjunction(allowed)
