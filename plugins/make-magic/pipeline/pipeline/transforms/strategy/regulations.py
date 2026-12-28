"""Qualify proposals through one bound regulation. Looking up a rule never exercises it."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from pydantic import Field

from pipeline.transforms.strategy import provision_permissions as permissions
from pipeline.transforms.strategy import provision_regulation as terms
from pipeline.transforms.strategy.ability_participants import Closed, Text, Zone
from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction, covers, disjunction
from pipeline.transforms.strategy.cel_program import evaluate_scoped
from pipeline.transforms.strategy.event_evidence import Ability, SourceAbilityId

if TYPE_CHECKING:
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph


class Proposal(Closed):
    """Proposed occurrence and actor. The subject identifies the selected object, never its card name."""

    actor: Text
    subject: Text


class Cast(Proposal):
    """Supply characteristics of the proposed spell face. A zone label alone cannot establish ownership."""

    kind: Literal['cast']
    origin: terms.Origin | None
    origin_player: Text | None
    mana_value: int | None = Field(ge=0)
    permanent_spell: bool | None


class Activate(Proposal):
    """Mana status belongs to the selected ability, not its source permanent."""

    kind: Literal['activate']
    mana_ability: bool | None
    ability: SourceAbilityId | None = None
    source_zone: Zone | Literal['command'] | None = None
    source_types: tuple[permissions.PermanentType, ...] | None = None


type Action = Cast | Activate
type BanEvidence = tuple[Action, Ability, permissions.PermissionFacts]


class Source(Closed):
    """Supplied source and lifetime evidence. A missing window leaves the use conditional."""

    holder: Text
    controller: Text | None
    active: bool | None
    turn_player: Text | None = None
    opponents: tuple[Text, ...] | None = Field(
        default=None, description='Complete opponents of this controller. Omit when team membership is unknown.'
    )

    def opponent(self, actor: str) -> bool | None:
        """A different player may be a teammate. A controller cannot oppose itself."""
        if self.controller in (None, 'either') or actor == 'either':
            return None
        if actor == self.controller:
            return False
        if self.opponents is None:
            return None
        return covers((None if player == 'either' else player for player in self.opponents), (actor,))


def _test(condition: str | None, scope: type[Closed], facts: dict) -> bool | None:
    if condition is None:
        return True
    return evaluate_scoped(
        condition,
        scope,
        {name: facts[name] for name in scope.model_fields if facts.get(name) is not None and facts[name] != 'either'},
    )


@dataclass(frozen=True, slots=True)
class Regulation:
    """A view of the owning edge, shared across a price and the results of one operation."""

    edge: Ability
    rule: terms.CastRule | terms.ActivationRule | terms.ActivationLimit
    verb: Literal['regulate'] = 'regulate'

    def bind(self, graph: CompiledGraph, action: Action, source: Source) -> Decision:
        if isinstance(self.rule, terms.ActivationLimit) and action.subject != self.edge.object_id:
            raise ValueError('An activation limit applies only to its actual holder')
        if source.holder != self.edge.object_id or not any(
            r.edge is self.edge and r.rule is self.rule for r in graph.regulations_for(action)
        ):
            raise ValueError('The proposal needs an admitted regulation on this exact holder')
        return Decision(self, action, source)


def bound(graph: CompiledGraph) -> tuple[Regulation, ...]:
    offered = [
        Regulation(item.edge, item.rule)
        for item in graph.provisions
        if isinstance(item.rule, (terms.CastRule, terms.ActivationRule))
    ]
    # A single activation can expose many ports. Any one is sufficient evidence of its owner.
    limits = {}
    for edge in graph.abilities:
        for rule in edge.restrictions:
            if isinstance(rule, terms.ActivationLimit):
                limits.setdefault(edge.source_id, Regulation(edge, rule))
    return (*offered, *limits.values())


@dataclass(frozen=True, slots=True)
class Decision:
    """Check the route separately from the availability of another use."""

    regulation: Regulation
    action: Action
    source: Source

    @property
    def applicable(self) -> bool | None:
        rule = self.regulation.rule
        if isinstance(rule, terms.ActivationLimit):
            return self.source.active
        facts = self.action.model_dump() | self.source.model_dump()
        facts['opponent'] = self.source.opponent(self.action.actor)
        scope = terms.Casting if isinstance(rule, terms.CastRule) else terms.Activating
        match = _test(rule.eligibility, scope, facts)
        timing = _test(rule.timing, terms.Timing, facts)
        origin = True
        if isinstance(rule.consequence, terms.AllowOrigin):
            origin = compare_values('eq', facts.get('origin'), rule.consequence.origin)
        return conjunction((self.source.active, match, timing, origin))

    @property
    def limit(self) -> terms.Allowance | terms.ActivationLimit | None:
        rule = self.regulation.rule
        return rule if isinstance(rule, terms.ActivationLimit) else rule.limit

    def permits(self, *, prior: int | None = None) -> bool | None:
        """A limited prohibition forbids only excess uses. It cannot authorize an action."""
        rule = self.regulation.rule
        check = self.applicable
        limit = self.limit
        room = True if limit is None else terms.under_limit(prior, limit.maximum)
        if not isinstance(rule, terms.ActivationLimit) and isinstance(rule.consequence, terms.Prohibit):
            return _unless_matched(check, False if limit is None else room)
        return conjunction((check, room))


def _unless_matched(match: bool | None, room: bool | None) -> bool | None:
    """A restriction is satisfied if it does not apply or there is room for the use."""
    return disjunction((None if match is None else not match, room))


def _requirements(
    graph: CompiledGraph, actions: Sequence[Action], decisions: Sequence[Decision], bans: Sequence[BanEvidence]
) -> bool | None:
    """Every route must fit the same turn and clear every existing prohibition."""
    from pipeline.transforms.strategy.regulation_discovery import check_prohibitions

    players = {d.source.turn_player for d in decisions}
    players.update(facts.turn_player for _, _, facts in bans)
    turns = {facts.current_turn for _, _, facts in bans if facts.current_turn is not None}
    consistent = len(players - {None, 'either'}) <= 1 and len(turns) <= 1
    return conjunction((consistent, check_prohibitions(graph, actions, bans)))


def resolve(
    graph: CompiledGraph,
    action: Action,
    decisions: Sequence[Decision],
    *,
    ordinary: bool | None,
    timing: bool | None = True,
    prior: Sequence[tuple[Decision, int | None]] = (),
    bans: Sequence[BanEvidence] = (),
) -> bool | None:
    """Combine all routes. Pair prior counts with the exact decisions for this proposal.

    Omit a count to leave it unknown. A grant changes only origin or timing, but
    a player limit applies to matching actions through every route. Supply
    existing bans as (action, admitted edge, PermissionFacts) triples.
    """
    expected = graph.regulations_for(action)
    if len(decisions) != len(expected) or {id(r.edge) for r in expected} != {id(d.regulation.edge) for d in decisions}:
        raise ValueError('Supply every relevant rule exactly once, including prohibitions')
    counts = {}
    for decision, count in prior:
        if decision.limit is None or id(decision) in counts or not any(decision is d for d in decisions):
            raise ValueError('Supply at most one prior count per bound limit on this proposal')
        counts[id(decision)] = count
    origins = [ordinary]
    windows = [timing]
    required = [_requirements(graph, [action], decisions, bans)]
    for d in decisions:
        if d.action is not action:
            raise ValueError('Regulation addresses a different proposed action')
        result = d.regulation.bind(graph, action, d.source)
        rule = d.regulation.rule
        count = counts.get(id(d))
        allowed = result.permits(prior=count)
        if isinstance(rule, terms.ActivationLimit) or isinstance(rule.consequence, terms.Prohibit):
            required.append(allowed)
            continue
        if rule.limit and rule.limit.scope == 'player':
            required.append(_unless_matched(result.applicable, terms.under_limit(count, rule.limit.maximum)))
        if isinstance(rule.consequence, terms.AllowOrigin):
            origins.append(allowed)
        else:
            windows.append(allowed)
    return conjunction((*required, disjunction(origins), disjunction(windows)))


def _assignable(options: list[list[Decision]], *, include_unknown: bool) -> bool:
    """Find one proof per required permission. A later use can displace an earlier alternative."""
    assigned: dict[int, list[int]] = {}

    def assign(index: int, visited: set[int]) -> bool:
        for d in options[index]:
            edge = id(d.regulation.edge)
            if edge in visited:
                continue
            match = d.applicable
            if match is False or (match is None and not include_unknown):
                continue
            limit = d.limit
            if limit is None or (isinstance(limit, terms.Allowance) and limit.scope == 'player'):
                return True
            visited.add(edge)
            uses = assigned.setdefault(edge, [])
            if terms.under_limit(len(uses), limit.maximum):
                uses.append(index)
                return True
            for slot, other in enumerate(uses):
                if assign(other, visited):
                    uses[slot] = index
                    return True
        return False

    return all(assign(index, set()) for index in range(len(options)))


def compatible_uses(
    graph: CompiledGraph, decisions: Sequence[Decision], *, bans: Sequence[BanEvidence] = ()
) -> bool | None:
    """Check proposed routes in one turn, without assuming any earlier plays.

    Reuse the action object for alternative proofs of one operation. Supply the
    source for each proposal where its facts differ within the window.
    Each ban needs its own (action, admitted edge, PermissionFacts) evidence.
    """
    actions: dict[int, Action] = {}
    sources: dict[int, dict[int, Source]] = {}
    choices: dict[tuple[int, str], list[Decision]] = {}
    checks: list[bool | None] = []
    for proposed in decisions:
        d = proposed.regulation.bind(graph, proposed.action, proposed.source)
        action, edge = id(d.action), id(d.regulation.edge)
        actions[action] = d.action
        if sources.setdefault(edge, {}).setdefault(action, d.source) != d.source:
            raise ValueError('Conflicting evidence for the same proposal and regulation')
        rule = d.regulation.rule
        if isinstance(rule, terms.ActivationLimit):
            checks.append(d.applicable)
        elif not isinstance(rule.consequence, terms.Prohibit):
            choices.setdefault((action, rule.consequence.kind), []).append(d)

    checks.append(_requirements(graph, tuple(actions.values()), decisions, bans))
    # Validate global restrictions even if only a different grant was proposed.
    # A unique source snapshot covers the window. If it changes, an unbound
    # proposal cannot borrow whichever snapshot happened to come last.
    for regulation in graph.regulations:
        rule = regulation.rule
        if isinstance(rule, terms.ActivationLimit):
            # The ability keeps its cap across controllers, even when another
            # rule supplies the only evidence of a proposed activation.
            uses: list[bool | None] = [
                None if proposal.ability is None else proposal.ability == regulation.edge.source_id
                for proposal in actions.values()
                if isinstance(proposal, Activate) and proposal.subject == regulation.edge.object_id
            ]
            checks.append(terms.within_limit(uses, rule.maximum))
            continue
        if not (rule.limit and rule.limit.scope == 'player') and not isinstance(rule.consequence, terms.Prohibit):
            continue
        evidence = sources.get(id(regulation.edge), {})
        snapshots = set(evidence.values())
        fallback = (
            next(iter(snapshots))
            if len(snapshots) == 1
            else Source(holder=regulation.edge.object_id, controller=None, active=None)
        )
        matches: dict[str, list[bool | None]] = {}
        for key, other in actions.items():
            if other.kind != rule.operation:
                continue
            candidate = regulation.bind(graph, other, evidence.get(key, fallback))
            if rule.limit is None:
                checks.append(candidate.permits())
            else:
                matches.setdefault(other.actor, []).append(candidate.applicable)
        if rule.limit:
            checks.extend(terms.within_limit(group, rule.limit.maximum) for group in matches.values())
    options = list(choices.values())
    if not _assignable(options, include_unknown=False):
        checks.append(None if _assignable(options, include_unknown=True) else False)
    return conjunction(checks)
