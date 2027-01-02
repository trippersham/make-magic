"""Qualify proposals through one bound regulation. Looking up a rule never exercises it."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from pydantic import Field

from pipeline.transforms.strategy import provision_permissions as permissions
from pipeline.transforms.strategy import provision_regulation as terms
from pipeline.transforms.strategy.ability_participants import Closed, Text, Zone
from pipeline.transforms.strategy.cel_predicates import adjust, compare_values, conjunction, covers, disjunction, scale
from pipeline.transforms.strategy.cel_program import evaluate_scoped
from pipeline.transforms.strategy.event_evidence import Ability, ActionId, SourceAbilityId

if TYPE_CHECKING:
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.immediate_cast import Result
    from pipeline.transforms.strategy.participant_assignments import CandidatePool


class Proposal(Closed):
    """Proposed occurrence and actor. The subject identifies the selected object, never its card name."""

    actor: Text
    subject: Text


def announced_face(face: dict, chosen_x: int | None) -> dict:
    """Count each printed X at announcement, before adjustments to the price (CR 202.3, 601.2b)."""
    from pipeline.transforms.strategy.casting_costs import mana_symbols
    from pipeline.transforms.strategy.typed_guards import _characteristic

    mana = face.get('mana_cost') or ''
    if '{X}' not in mana:
        return face
    base = _characteristic('mana_value', face.get('cmc'))
    if chosen_x is not None and (type(chosen_x) is not int or chosen_x < 0):
        raise ValueError('Expected a nonnegative announced X')
    if chosen_x is None or type(base) is not int or base < 0:
        return dict(face, cmc=None)
    symbols = mana_symbols(mana)
    if 'Y' in symbols or 'Z' in symbols:
        return dict(face, cmc=None)
    return dict(face, cmc=adjust(base, scale(chosen_x, symbols.count('X'))))


class Cast(Proposal):
    """Supply characteristics of the proposed spell face. A zone label alone cannot establish ownership."""

    kind: Literal['cast']
    origin: terms.Origin | None
    origin_player: Text | None
    mana_value: int | None = Field(ge=0)
    permanent_spell: bool | None
    priority: bool | None = Field(
        default=True, description='A priority window is assumed for normal timing comparisons. Pass null if unknown.'
    )

    def matches_face(self, face: dict) -> bool | None:
        """Check supplied CEL operands against the proposed spell, before changing its price.

        An unspecified operand remains absent from CEL. An alternative price or a
        reduction never changes the chosen face's mana value (CR 202.3).
        """
        from pipeline.transforms.strategy.fragments import PERMANENT, compile_fragment
        from pipeline.transforms.strategy.typed_guards import _characteristic

        if face.get('card_faces') or '//' in (face.get('type_line') or ''):
            return None
        checks = [compile_fragment('-t:land')(face)]
        if self.permanent_spell is not None:
            checks.append(compare_values('eq', compile_fragment(PERMANENT)(face), self.permanent_spell))
        if self.mana_value is not None:
            checks.append(compare_values('eq', _characteristic('mana_value', face.get('cmc')), self.mana_value))
        if face.get('aftermath'):
            checks.append(compare_values('eq', self.origin, 'graveyard'))
        if len(face.get('split_costs', ())) > 1:
            # Both the ordinary and alternative routes require Fuse from hand.
            from pipeline.transforms.strategy.fuse_rules import _hand

            checks.append(_hand(self))
        return conjunction(checks)


class Activate(Proposal):
    """Mana status belongs to the selected ability, not its source permanent."""

    kind: Literal['activate']
    mana_ability: bool | None
    ability: SourceAbilityId | None = None
    source_zone: Zone | Literal['command'] | None = None
    source_types: tuple[permissions.PermanentType, ...] | None = None


type Action = Cast | Activate
type BanEvidence = tuple[Action, Ability, permissions.PermissionFacts]


@dataclass(frozen=True, slots=True)
class _Announcement:
    """Runtime evidence about one proposed cast, separate from the caller's action identity."""

    action: Cast
    chosen_x: int
    mana_value: int | None
    valid: bool | None


def _face(graph: CompiledGraph, action: Cast, position: int | None = None) -> dict | None:
    if position is None and action.subject.isdecimal() and len(action.subject) <= len(str(len(graph._cards))):
        position = int(action.subject)
    return graph._cards[position] if position is not None and position < len(graph._cards) else None


def _announcement(
    graph: CompiledGraph, action: Action, chosen_x: int | None, position: int | None = None
) -> _Announcement | None:
    if chosen_x is None or not isinstance(action, Cast):
        return None
    face = _face(graph, action, position)
    if face is None:
        return _Announcement(action, chosen_x, None, None)
    if '{X}' not in (face.get('mana_cost') or ''):
        return None
    proposed = announced_face(face, chosen_x)
    return _Announcement(action, chosen_x, proposed.get('cmc'), action.matches_face(proposed))


class Source(Closed):
    """Supplied source and lifetime evidence. A missing window leaves the use conditional."""

    holder: Text
    controller: Text | None
    active: bool | None
    turn_player: Text | None = None
    current_turn: Text | None = Field(default=None, description='Turn of the proposed action, when known.')
    effect_turn: Text | None = Field(default=None, description='Turn in which this lasting effect resolved.')
    charge_counters: int | None = Field(
        default=None, ge=0, description='Optional evidence for a Station band on this holder.'
    )
    resolution: Text | None = Field(
        default=None, description='One resolving offer. Reuse its identity across alternative choices.'
    )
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

    @property
    def operation(self) -> Literal['cast', 'activate']:
        return 'activate' if isinstance(self.rule, terms.ActivationLimit) else self.rule.operation

    @property
    def role(self) -> str:
        """An intrinsic activation cap is its own restriction on the owning ability."""
        return self.rule.kind if isinstance(self.rule, terms.ActivationLimit) else self.rule.disposition.kind

    @property
    def origin_price(self) -> ActionId | None:
        """Only a static offer adds its own linked price to the proposed cast.

        An activated or triggered grant may itself have cost something to create.
        That payment does not belong to a later cast.
        """
        if (
            isinstance(self.rule, terms.CastRule)
            and isinstance(self.rule.disposition, terms.AllowOrigin)
            and self.edge.declaration
            and self.edge.declaration.kind == 'static'
            and self.edge.printed_result
            and self.edge.printed_result.payment
        ):
            return self.edge.payment_id
        return None

    @property
    def printed_flash(self) -> bool:
        """Only the intrinsic keyword can supply its own source evidence."""
        return (
            self.edge.keyword_rule == 'flash'
            and not (self.edge.holder or self.edge.granted_by or self.edge.conditions or self.edge.requires)
            and isinstance(self.rule, terms.CastRule)
            and isinstance(self.rule.disposition, terms.AllowTiming)
        )

    def bind(self, graph: CompiledGraph, action: Action, source: Source, *, chosen_x: int | None = None) -> Decision:
        return self._bind(graph, action, source, _announcement(graph, action, chosen_x))

    def _bind(
        self, graph: CompiledGraph, action: Action, source: Source, announcement: _Announcement | None
    ) -> Decision:
        if isinstance(self.rule, terms.ActivationLimit) and action.subject != self.edge.object_id:
            raise ValueError('An activation limit applies only to its actual holder')
        if source.holder != self.edge.object_id or not any(
            r.edge is self.edge and r.rule is self.rule for r in graph.regulations_for(action)
        ):
            raise ValueError('The proposal needs an admitted regulation on this exact holder')
        evidence: list[bool | None] = []
        if self.edge.after and isinstance(self.rule, terms.CastRule):
            # Active describes this grant's lifetime. A projected graph still
            # needs the original producer of its named prerequisite.
            for supplier in graph.dependency_roles(self.edge)['after']:
                if (
                    supplier is None
                    or supplier.action_id != self.edge.action_id
                    or supplier.declaration is not self.edge.declaration
                    or supplier.route_index != self.edge.route_index
                    or not graph._available(supplier)
                    or not any(edge is supplier for edge, _ in graph.supplies)
                ):
                    evidence.append(None)
        if (
            isinstance(action, Cast)
            and isinstance(self.rule, terms.CastRule)
            and isinstance(self.rule.disposition, terms.AllowTiming)
            and action.subject == self.edge.object_id
            and announcement is None
        ):
            evidence.append(action.matches_face(graph._cards[self.edge.position]))
        if any(rule.kind == 'charge-counters' for rule in self.edge.restrictions):
            from pipeline.transforms.strategy.ability_restrictions import RestrictionFacts

            facts = RestrictionFacts(self.edge.source_id, source.holder, charge_counters=source.charge_counters)
            evidence.append(graph.check_restrictions(self.edge, facts).possible)
        return Decision(self, action, source, conjunction(evidence), _announcement=announcement)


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
    qualified: bool | None = True
    subject_position: int | None = None
    _announcement: _Announcement | None = None

    def __post_init__(self) -> None:
        if self._announcement and self._announcement.action is not self.action:
            raise ValueError('Announcement belongs to a different proposed action')

    @property
    def applicable(self) -> bool | None:
        rule = self.regulation.rule
        if isinstance(rule, terms.ActivationLimit):
            if isinstance(self.action, Activate) and self.action.ability is None:
                return None
            return self.source.active
        facts = self.action.model_dump() | self.source.model_dump()
        if self._announcement and facts.get('mana_value') is None:
            facts['mana_value'] = self._announcement.mana_value
        # A linked card may have a fresh occurrence identity in exile. Its
        # own rules must still see that occurrence as their holder.
        if self.subject_position is not None and self.source.holder == str(self.subject_position):
            facts['holder'] = self.action.subject
        facts['opponent'] = self.source.opponent(self.action.actor)
        scope = terms.Casting if isinstance(rule, terms.CastRule) else terms.Activating
        if isinstance(self.action, Activate) and self.action.source_types is not None:
            facts['source_types'] = list(self.action.source_types)
        match = _test(rule.eligibility, scope, facts)
        timing = _test(rule.timing, terms.Timing, facts)
        origin = True
        if isinstance(rule.disposition, (terms.AllowOrigin, terms.AllowImmediate)):
            origin = compare_values('eq', facts.get('origin'), rule.disposition.origin)
        lifetime = None
        if rule.duration == 'end-of-turn':
            lifetime = compare_values('eq', self.source.effect_turn, self.source.current_turn)
        else:
            lifetime = True
        priority = (
            self.action.priority
            if isinstance(self.action, Cast) and isinstance(rule.disposition, terms.AllowTiming)
            else True
        )
        valid = self._announcement.valid if self._announcement else True
        return conjunction((valid, self.source.active, self.qualified, lifetime, match, timing, priority, origin))

    @property
    def limit(self) -> terms.Allowance | terms.ActivationLimit | None:
        rule = self.regulation.rule
        return rule if isinstance(rule, terms.ActivationLimit) else rule.limit

    def permits(self, *, prior: int | None = None, mana_spent: int | None = None) -> bool | None:
        """A limited prohibition forbids only excess uses. It cannot authorize an action."""
        # A contradictory face invalidates the proposal even when a prohibition would otherwise be inapplicable.
        allowed = self._permits(prior, mana_spent)
        return conjunction((self._announcement.valid, allowed)) if self._announcement else allowed

    def _permits(self, prior: int | None, mana_spent: int | None) -> bool | None:
        rule = self.regulation.rule
        check = self.applicable
        if isinstance(rule, terms.CastRule) and isinstance(rule.disposition, terms.AllowImmediate):
            # A duration and origin cannot establish which card this resolution offered.
            return conjunction((check, None))
        if isinstance(rule, terms.CastRule) and isinstance(rule.disposition, terms.ProhibitMana):
            if mana_spent is not None and (type(mana_spent) is not int or mana_spent < 0):
                raise ValueError('Expected a nonnegative total mana expenditure on this cast')
            return _unless_matched(check, compare_values('eq', mana_spent, 0, strict=True))
        limit = self.limit
        room = True if limit is None else terms.under_limit(prior, limit.maximum)
        if isinstance(rule, terms.ActivationLimit):
            return self._activation_allowed(room)
        if isinstance(rule.disposition, terms.Prohibit):
            return _unless_matched(check, False if limit is None else room)
        return conjunction((check, room))

    def _activation_allowed(self, room: bool | None) -> bool | None:
        # An unidentified sibling might not use this allowance at all.
        allowed = conjunction((self.source.active, room))
        if isinstance(self.action, Activate) and self.action.ability is None:
            return _unless_matched(None, allowed)
        return allowed


def _unless_matched(match: bool | None, room: bool | None) -> bool | None:
    """A restriction is satisfied if it does not apply or there is room for the use."""
    return disjunction((None if match is None else not match, room))


def _choices(decisions: Sequence[Decision]) -> dict[int, int] | None:
    """Alternative proofs for the same action must agree. Equal proposals may be separate casts."""
    choices: dict[int, int] = {}
    for d in decisions:
        if d._announcement:
            x = d._announcement.chosen_x
            if choices.setdefault(id(d.action), x) != x:
                return None
    return choices


def _requirements(
    graph: CompiledGraph,
    actions: Sequence[Action],
    decisions: Sequence[Decision],
    bans: Sequence[BanEvidence],
    announcements: dict[int, _Announcement],
) -> bool | None:
    """Every route must fit the same turn and clear every existing prohibition."""
    from pipeline.transforms.strategy.regulation_discovery import check_prohibitions

    players = {d.source.turn_player for d in decisions}
    players.update(facts.turn_player for _, _, facts in bans)
    turns = {facts.current_turn for _, _, facts in bans if facts.current_turn is not None}
    consistent = len(players - {None, 'either'}) <= 1 and len(turns) <= 1
    # Only the legacy permission evaluator needs a projected action. Remap its bans by identity too.
    projected = {
        id(a): a.model_copy(update={'mana_value': choice.mana_value})
        for a in actions
        if isinstance(a, Cast)
        and a.mana_value is None
        and (choice := announcements.get(id(a)))
        and choice.mana_value is not None
    }
    if projected:
        actions = [projected.get(id(a), a) for a in actions]
        bans = [(projected.get(id(a), a), edge, facts) for a, edge, facts in bans]
    return conjunction(
        (consistent, check_prohibitions(graph, actions, bans), *(x.valid for x in announcements.values()))
    )


def _legendary_cast(action: Cast, battlefield: CandidatePool | None) -> bool | None:
    """CR 205.4. A single permanent controlled by the caster must qualify as the spell is proposed."""
    from pipeline.transforms.strategy.ability_restrictions import _same_seat
    from pipeline.transforms.strategy.combat_events import _identity
    from pipeline.transforms.strategy.fragments import compile_fragment

    if battlefield is None:
        return None
    qualifies = compile_fragment('t:legendary (t:creature or t:planeswalker)')
    matches: list[bool | None] = []
    seen = {}
    for member in battlefield.members:
        identity = _identity(member.identity)
        if identity and seen.setdefault(identity, member) != member:
            return False
        matches.append(
            conjunction(
                (
                    member.kind == 'object',
                    compare_values('ne', identity, action.subject),
                    compare_values('eq', member.zone, 'battlefield'),
                    _same_seat(member.controller, action.actor),
                    qualifies(member.resolution or {}),
                )
            )
        )
    if not battlefield.complete:
        matches.append(None)
    return disjunction(matches)


def resolve(
    graph: CompiledGraph,
    action: Action,
    decisions: Sequence[Decision],
    *,
    ordinary: bool | None,
    timing: bool | None = True,
    mana_spent: int | None = None,
    subject_position: int | None = None,
    prior: Sequence[tuple[Decision, int | None]] = (),
    bans: Sequence[BanEvidence] = (),
    origin_prices: frozenset[ActionId] | None = None,
    chosen_x: int | None = None,
    battlefield: CandidatePool | None = None,
) -> bool | None:
    """Combine all routes. Pair prior counts with the exact decisions for this proposal.

    For legendary instants and sorceries, supply the battlefield at casting.
    Each member's resolution field holds its effective characteristics at that window.
    Supply chosen_x only for the printed cost of this exact proposed spell.
    An eligibility query can use its bound choice. An allocation requires the spell's own announcement.
    Omit origin_prices for an eligibility query. For an allocation, an empty
    set selects only ordinary and unpriced routes. A paid grant must authorize
    its own proposal, even when an unrelated grant would also permit the cast.

    Omit a count to leave it unknown. A grant changes only origin or timing, but
    a player limit applies to matching actions through every route. Supply
    existing bans as (action, admitted edge, PermissionFacts) triples.
    For timing permissions, timing=False tests an instant window outside normal
    timing. Pass timing=None for an unknown window. The proposed caster
    still needs priority. An explicit source can suppress the printed ability.
    """
    if subject_position is not None:
        if (
            not isinstance(action, Cast)
            or type(subject_position) is not int
            or not 0 <= subject_position < len(graph._cards)
        ):
            raise ValueError('Expected the card position of this spell')
        if action.subject.isdecimal() and str(subject_position) != action.subject:
            return False
    expected = graph.regulations_for(action)
    # A printed timing permission is intrinsic to the proposed spell. Retain
    # explicit source evidence, including an inactive or unknown ability.
    supplied = {id(d.regulation.edge) for d in decisions}
    decisions = list(decisions)
    for route in expected:
        if id(route.edge) in supplied:
            continue
        if route.printed_flash:
            source = Source(holder=route.edge.object_id, controller=None, active=True)
        elif isinstance(action, Activate) and action.ability is None and isinstance(route.rule, terms.ActivationLimit):
            # Without the ability ID, a cap on this holder may apply. Its usage is unknown.
            source = Source(holder=route.edge.object_id, controller=None, active=None)
        else:
            continue
        decisions.append(Decision(route, action, source))
    if len(decisions) != len(expected) or {id(r.edge) for r in expected} != {id(d.regulation.edge) for d in decisions}:
        raise ValueError('Supply every relevant rule exactly once, including prohibitions')
    counts = {}
    for decision, count in prior:
        if decision.limit is None or id(decision) in counts or not any(decision is d for d in decisions):
            raise ValueError('Supply at most one prior count per bound limit on this proposal')
        counts[id(decision)] = count
    if origin_prices and len(origin_prices) != 1:
        return False
    # A hand cast in the ordinary window needs priority. A separately
    # authorized cast during resolution supplies its own timing.
    if isinstance(action, Cast) and action.origin == 'hand':
        ordinary = conjunction((ordinary, action.priority))
    origins: list[bool | None] = [ordinary]
    windows = [timing]
    if any(d.action is not action for d in decisions):
        raise ValueError('Regulation addresses a different proposed action')
    choices = _choices(decisions)
    if choices is None or (chosen_x is not None and choices.get(id(action), chosen_x) != chosen_x):
        return False
    # An allocation must authenticate X on the spell itself, independently of any route proof.
    if chosen_x is None and origin_prices is None:
        chosen_x = choices.get(id(action))
    announcement = _announcement(graph, action, chosen_x, subject_position)
    required: list[bool | None] = []
    if isinstance(action, Cast):
        from pipeline.transforms.strategy import aftermath_rules
        from pipeline.transforms.strategy.fragments import compile_fragment
        from pipeline.transforms.strategy.graph_builder import CANONICAL

        face = _face(graph, action, subject_position)
        if face is not None:
            if CANONICAL and compile_fragment('t:legendary (t:instant or t:sorcery)')(face) is True:
                required.append(_legendary_cast(action, battlefield))
            if announcement is None and (subject_position is not None or face.get('aftermath') or chosen_x is not None):
                required.append(action.matches_face(face))
            if face.get('aftermath'):
                required.append(action.priority)
                origins.append(aftermath_rules.permission(action))
    required.append(_requirements(graph, [action], decisions, bans, {id(action): announcement} if announcement else {}))
    if origin_prices:
        origins = [False]  # Only this grant may authorize its paid route.
    for d in decisions:
        result = d.regulation._bind(graph, action, d.source, announcement)
        if subject_position is not None:
            result = replace(result, subject_position=subject_position)
        rule = d.regulation.rule
        count = counts.get(id(d))
        allowed = result.permits(prior=count, mana_spent=mana_spent)
        if isinstance(rule, terms.ActivationLimit) or isinstance(
            rule.disposition, (terms.Prohibit, terms.ProhibitMana)
        ):
            required.append(allowed)
            continue
        if rule.limit and rule.limit.scope == 'player':
            required.append(_unless_matched(result.applicable, terms.under_limit(count, rule.limit.maximum)))
        if isinstance(rule.disposition, terms.AllowOrigin):
            price = d.regulation.origin_price
            if origin_prices is None or (not origin_prices and price is None) or price in origin_prices:
                # A standing zone grant changes only where the spell may
                # be cast. Immediate casts use a separate resolution route.
                origins.append(conjunction((allowed, action.priority)) if isinstance(action, Cast) else allowed)
        elif isinstance(rule.disposition, terms.AllowTiming):
            if timing is not None:
                windows.append(allowed)
    return conjunction((*required, disjunction(origins), disjunction(windows)))


def may_begin_cast(
    graph: CompiledGraph,
    action: Cast,
    decisions: Sequence[Decision],
    *,
    ordinary: bool | None,
    possible_x: Sequence[int] = (),
    unconstrained_x: bool | None = None,
    timing: bool | None = True,
    prior: Sequence[tuple[Decision, int | None]] = (),
    bans: Sequence[BanEvidence] = (),
    battlefield: CandidatePool | None = None,
) -> bool | None:
    """Can this native cast clear the restrictions before X is chosen (CR 601.3a)?

    Supply candidate choices only for a printed X. Confirm separately that the
    spell and its proposed price leave X free (CR 107.3a-c). Neither a waiver
    nor a text-defined X establishes that freedom. This query neither announces
    a choice nor proves payment. A failed sample cannot exhaust the domain.
    """
    from pipeline.transforms.strategy.casting_costs import mana_symbols

    if not isinstance(action, Cast) or any(d._announcement is not None for d in decisions):
        raise ValueError('Expected an unannounced cast')
    if any(type(x) is not int or x < 0 for x in possible_x):
        raise ValueError('Expected nonnegative integer choices for X')
    native = [a for a, port in graph.native if a.object_id == action.subject and port.event == 'spell-cast']
    if len(native) != 1:
        return None
    position = native[0].position
    if any(d.subject_position is not None and d.subject_position != position for d in decisions):
        raise ValueError('Decision belongs to a different face')
    mana = graph._cards[position].get('mana_cost')
    if not mana:
        return None
    symbols = mana_symbols(mana)
    if 'X' in symbols and action.mana_value is not None:
        raise ValueError('Expected an unannounced X without a bound mana value')
    if possible_x and 'X' not in symbols:
        raise ValueError('A possible choice requires a printed X')

    def check(value: int | None) -> bool | None:
        return resolve(
            graph,
            action,
            decisions,
            ordinary=ordinary,
            timing=timing,
            subject_position=position,
            prior=prior,
            bans=bans,
            chosen_x=value,
            battlefield=battlefield,
        )

    initial = check(None)
    if initial is not None or unconstrained_x is not True or 'Y' in symbols or 'Z' in symbols:
        return initial
    return disjunction([initial, *(check(value) for value in possible_x)])


type Grant = tuple[int, str | None]


def _resolution(d: Decision) -> str | None:
    """Only a named immediate resolution can supply independent capacity."""
    name = d.source.resolution
    return name if name and name.strip() else None


def _assignable(options: list[list[Decision]], *, include_unknown: bool) -> bool:
    """Find one proof per required permission. A later use can displace an earlier alternative."""
    assigned: dict[Grant, list[int]] = {}

    def assign(index: int, visited: set[Grant]) -> bool:
        for d in options[index]:
            rule = d.regulation.rule
            immediate = isinstance(rule, terms.CastRule) and isinstance(rule.disposition, terms.AllowImmediate)
            edge = (id(d.regulation.edge), _resolution(d) if immediate else None)
            if edge in visited:
                continue
            match = d.applicable
            if match is False or (match is None and not include_unknown):
                continue
            limit = d.limit
            if immediate:
                maximum = 1
            elif limit is None or (isinstance(limit, terms.Allowance) and limit.scope == 'player'):
                return True
            else:
                maximum = limit.maximum
            visited.add(edge)
            uses = assigned.setdefault(edge, [])
            if terms.under_limit(len(uses), maximum):
                uses.append(index)
                return True
            for slot, other in enumerate(uses):
                if assign(other, visited):
                    uses[slot] = index
                    return True
        return False

    if not all(assign(index, set()) for index in range(len(options))):
        return False
    # An unnamed resolution can stand alone, but it cannot establish a second
    # use alongside any named one. Retry only a conflicting grant, preserving
    # alternatives on other edges and distinct named resolutions on this one.
    for edge, resolution in assigned:
        if resolution is not None and (edge, None) in assigned:
            for named in (True, False):
                remaining = [
                    [d for d in group if id(d.regulation.edge) != edge or (_resolution(d) is not None) == named]
                    for group in options
                ]
                if all(remaining) and _assignable(remaining, include_unknown=include_unknown):
                    return True
            return False
    return True


def compatible_uses(
    graph: CompiledGraph, decisions: Sequence[Decision | Result], *, bans: Sequence[BanEvidence] = ()
) -> bool | None:
    """Check proposed routes in one turn, without assuming any earlier plays.

    Reuse the action object for alternative proofs of one operation. Its proofs
    share one announced X. Equal but distinct actions choose independently. Supply the
    source for each proposal where its facts differ within the window.
    Immediate offers share a single resolution unless distinct identities
    are supplied. Bare decisions test capacity only. Pass the evaluated
    immediate cast results together to check their actual payments as well.
    Each ban needs its own (action, admitted edge, PermissionFacts) evidence.
    """
    from pipeline.transforms.strategy import immediate_cast

    proposals = [item for item in decisions if isinstance(item, Decision)]
    if len(proposals) == len(decisions):
        return _compatible_decisions(graph, proposals, bans)
    results = [item for item in decisions if isinstance(item, immediate_cast.Result)]
    if len(results) != len(decisions):
        raise ValueError('Supply either proposals or evaluated casts for the entire joint check')
    # Project the checked windows for capacity only. Consumers of the waiver
    # still need the original decision and receipt identities.
    for result in results:
        offer = result.opportunity
        d = offer.decision
        if d.source.resolution not in (None, offer.window):
            return False
        proposals.append(replace(d, source=d.source.model_copy(update={'resolution': offer.window})))
    return conjunction((immediate_cast.compatible_payments(results), _compatible_decisions(graph, proposals, bans)))


def _compatible_decisions(
    graph: CompiledGraph, decisions: Sequence[Decision], bans: Sequence[BanEvidence]
) -> bool | None:
    announced = _choices(decisions)
    if announced is None:
        return False
    actions = {id(d.action): d.action for d in decisions}
    announcements = {
        key: evidence for key, x in announced.items() if (evidence := _announcement(graph, actions[key], x))
    }
    sources: dict[int, dict[int, Source]] = {}
    choices: dict[tuple[int, str], list[Decision]] = {}
    checks: list[bool | None] = []
    for proposed in decisions:
        action, edge = id(proposed.action), id(proposed.regulation.edge)
        d = proposed.regulation._bind(graph, proposed.action, proposed.source, announcements.get(action))
        if sources.setdefault(edge, {}).setdefault(action, d.source) != d.source:
            raise ValueError('Conflicting evidence for the same proposal and regulation')
        rule = d.regulation.rule
        if isinstance(rule, terms.ActivationLimit):
            checks.append(d._activation_allowed(True))
        elif isinstance(rule.disposition, (terms.AllowTiming, terms.AllowOrigin, terms.AllowImmediate)):
            choices.setdefault((action, rule.disposition.kind), []).append(d)

    checks.append(_requirements(graph, tuple(actions.values()), decisions, bans, announcements))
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
        if not (rule.limit and rule.limit.scope == 'player') and not isinstance(
            rule.disposition, (terms.Prohibit, terms.ProhibitMana)
        ):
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
            candidate = regulation._bind(graph, other, evidence.get(key, fallback), announcements.get(key))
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
