"""Bind a choice to one admitted action. A price, a payment and an effect have separate evidence."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy.casting_costs import SelectedCost, mana_symbols
from pipeline.transforms.strategy.event_evidence import Ability, CastPaymentTotal, Observation, SourceAbilityId
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.typed_guards import AnnouncedValue, PredicateContext

if TYPE_CHECKING:
    from pipeline.transforms.strategy.ability_provisions import BoundProvision
    from pipeline.transforms.strategy.card_rules import Endpoint
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.participant_assignments import CandidatePool
    from pipeline.transforms.strategy.provision_x import Resolution


def migrate_condition(source: str, *, property: Literal['chosen_x', 'effective_x']) -> str:
    """Rebind checked archive references only. The reviewed use determines which X it needs."""
    from pipeline.transforms.strategy.cel_program import compile_condition

    if property not in ('chosen_x', 'effective_x'):
        raise ValueError('Select the original choice or the effective value')
    program = compile_condition(source, replay=True)
    if 'announcement.X' not in program.names:
        return source
    return program.rebind(source, {'announcement.X': f'action.{property}'})


def _cast(graph: CompiledGraph, edge: Ability) -> Ability:
    """Match a spell result to the native cast on its selected face, excluding granted and token actions."""
    casts = [
        candidate
        for candidate, port in graph.supplies
        if candidate.position == edge.position and port.event == 'spell-cast' and candidate.line == 0
    ]
    if len(casts) != 1:
        raise ValueError('Expected one native cast on the selected face')
    cast = casts[0]
    if edge is not cast and not (
        isinstance(edge.declaration, ac.SpellAbility)
        and edge.object_id == cast.object_id
        and edge.oracle_id == cast.oracle_id
        and edge.granted_by is None
        and any(edge is admitted for admitted in graph.abilities)
    ):
        raise ValueError('Expected an admitted spell action on this graph')
    return cast


def controls_commander(
    graph: CompiledGraph, actor: str | None, subject: str, battlefield: CandidatePool | None
) -> bool | None:
    """One known commander suffices. Absence needs complete evidence at announcement."""
    from pipeline.transforms.strategy.ability_restrictions import _same_seat
    from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction, disjunction
    from pipeline.transforms.strategy.combat_events import _identity

    if battlefield is None:
        return None
    matches: list[bool | None] = []
    seen = {}
    for member in battlefield.members:
        identity = _identity(member.identity)
        if identity and seen.setdefault(identity, member) != member:
            raise ValueError('Conflicting battlefield evidence for one occurrence')
        position = member.position
        role = None
        if position is not None:
            if type(position) is not int or not 0 <= position < len(graph._cards):
                raise ValueError('Commander position outside this graph')
            role = graph._cards[position].get('role')
        matches.append(
            conjunction(
                (
                    member.kind == 'object',
                    compare_values('eq', member.token, False, strict=True),
                    compare_values('eq', role, 'commander'),
                    position is None or str(position) != subject,
                    compare_values('ne', identity, subject),
                    compare_values('eq', member.zone, 'battlefield'),
                    _same_seat(member.controller, actor),
                    member.facts.get('commander', True) is True,
                )
            )
        )
    if battlefield.complete is not True:
        matches.append(None)
    return disjunction(matches)


def has_spell_declaration(graph: CompiledGraph, holder: str) -> bool:
    """A permanent can have a keyword price but no resolving spell instruction."""
    return any(
        edge.object_id == holder and not edge.granted_by and isinstance(edge.declaration, ac.SpellAbility)
        for edge in graph.abilities
    )


def kicker_prices(graph: CompiledGraph, holder: str) -> tuple[Ability, ...]:
    """Only the selected spell's own admitted keyword can supply the additional price."""
    return tuple(
        edge
        for edge in graph.abilities
        if edge.object_id == holder
        and not edge.granted_by
        and edge.keyword_rule in ('kicker', 'multikicker')
        and edge.output
        and edge.output.event == 'spell-cast'
    )


def _identity_field(edge: Ability) -> str:
    """A fixed-price search and one with X use the same action identity."""
    return 'activation_id' if isinstance(edge.declaration, ac.ActivatedAbility) else 'cast_id'


@dataclass(frozen=True, slots=True, eq=False)
class ActionValues:
    """One occurrence and its chosen price. Only a variable component supplies X."""

    graph: CompiledGraph = field(repr=False)
    edge: Ability
    identity: str
    actor: str
    chosen_x: int | None
    payment: CastPaymentTotal | None = None
    resolved: tuple[Resolution, ...] | None = ()
    additional_index: int | None = None
    modes: tuple[str, ...] = ()
    pay_optional: bool | None = None
    choice: str | None = None
    kicker_count: int | None = None
    battlefield: CandidatePool | None = field(default=None, repr=False)
    controls_commander: bool | None = field(init=False, default=None)
    modes_allowed: bool | None = field(init=False, default=True)
    price: SelectedCost = field(init=False)
    effective_x: int | None = field(init=False)
    modifiers: tuple[BoundProvision, ...] = field(init=False)

    def __post_init__(self) -> None:
        from pipeline.transforms.strategy.provision_values import SacrificeValue, signed_amount

        if not all(isinstance(s, str) and s.strip() for s in (self.actor, self.identity)) or self.actor == 'either':
            raise ValueError('X needs an exact actor and occurrence')
        if self.resolved is not None and not isinstance(self.resolved, tuple):
            raise ValueError('Expected an ordered sequence of resolutions')
        value = signed_amount(self.chosen_x, 1)
        modifiers = ()
        edge, graph = self.edge, self.graph
        index = self.additional_index
        if self.kicker_count is not None or self.battlefield is not None:
            # _cast authenticates the native edge. Never bypass a spell's declared choices.
            native_kicker = (
                self.kicker_count is not None
                and edge.declaration is None
                and not has_spell_declaration(graph, edge.object_id)
            )
            if not CANONICAL or not (native_kicker or isinstance(edge.declaration, ac.SpellAbility)):
                raise ValueError('Cast choices need an admitted spell declaration')
            object.__setattr__(
                self, 'controls_commander', controls_commander(graph, self.actor, edge.object_id, self.battlefield)
            )
        if isinstance(edge.declaration, ac.ActivatedAbility):
            if (
                not any(edge is other for other in graph.abilities)
                or self.payment
                or index is not None
                or self.resolved
            ):
                raise ValueError('An activation needs its own graph action and cost')
            cost = edge.declaration.cost
            price = SelectedCost(base_mana=cost.mana, modes=(), additional=())
            sacrifice = any(
                isinstance(bound.rule, SacrificeValue) and self.owns(graph, bound.edge) for bound in graph.provisions
            )
            if not sacrifice and not _has_x(cost.mana):
                raise ValueError('No variable component on this activation')
        else:
            cast = _cast(graph, edge)
            if self.payment is not None:
                paid = self.payment
                if not isinstance(paid, CastPaymentTotal) or not paid.matches(
                    cast_id=self.identity, spell=cast.object_id, caster=self.actor
                ):
                    raise ValueError('Payment must belong to this cast, spell and actor')
                signed_amount(paid.mana_spent, 1)
            mana = graph._cards[edge.position].get('mana_cost')
            # Select the price on the admitted spell, before any listener joins.
            # A card may offer other casts, so a position alone is insufficient.
            terms = edge.casting
            if terms is None:
                for port in graph.abilities:
                    if (
                        port.casting is None
                        or port.holder
                        or (port.position, port.oracle_id, port.object_id)
                        != (cast.position, cast.oracle_id, cast.object_id)
                    ):
                        continue
                    if terms is not None and terms != port.casting:
                        raise ValueError('Select the spell route before binding its price')
                    terms = port.casting
            if CANONICAL and self.pay_optional is not None and type(self.pay_optional) is not bool:
                raise ValueError('Expected a Boolean election for an optional payment')
            options = edge.declaration.choices if CANONICAL and isinstance(edge.declaration, ac.SpellAbility) else None
            intrinsic = (
                options
                and (self.modes or isinstance(options, ac.ConditionalChoices))
                and not any(m.cost for m in options.options)
            )
            if intrinsic and options:
                self._select_modes(options)
            if terms is not None:
                price = terms.select(
                    mana, () if intrinsic else self.modes, pay_optional=self.pay_optional, choice=self.choice
                )
            else:
                if (self.modes and not intrinsic) or self.pay_optional is not None or self.choice is not None:
                    raise ValueError('No matching additional price on this cast')
                price = SelectedCost(base_mana=mana, modes=(), additional=())
            if intrinsic:
                price = price.model_copy(update={'modes': self.modes})
            if self.kicker_count is not None:
                price = self._with_kicker(price)
            if index is not None:
                if (
                    type(index) is not int
                    or not 0 <= index < len(price.additional)
                    or not _has_x(price.additional[index].mana)
                    or self.resolved
                ):
                    raise ValueError('Expected an exact additional cost with X')
            elif not _has_x(mana) or price.base_mana != mana:
                # Selection above authenticates the alternative or optional
                # payment. A fixed price has no X to choose or later modify.
                fixed = CANONICAL and (
                    self.choice is not None
                    or self.pay_optional is not None
                    or intrinsic
                    or self.kicker_count is not None
                    or self.battlefield is not None
                )
                if not fixed or self.chosen_x is not None or self.resolved:
                    raise ValueError('No printed X on this selected price')
            elif self.resolved:
                from pipeline.transforms.strategy.provision_x import apply

                value, modifiers = apply(
                    graph, cast, identity=self.identity, actor=self.actor, chosen_x=value, resolved=self.resolved
                )
        object.__setattr__(self, 'price', price)
        object.__setattr__(self, 'effective_x', None if self.resolved is None else value)
        object.__setattr__(self, 'modifiers', modifiers)

    def _with_kicker(self, price: SelectedCost) -> SelectedCost:
        """Lock the elected mana component. Never expand a large generic count into a list."""
        from pipeline.transforms.strategy.cel_predicates import scale
        from pipeline.transforms.strategy.token_rules import Cost

        count = self.kicker_count
        prices = kicker_prices(self.graph, self.edge.object_id)
        if len(prices) != 1 or type(count) is not int or count < 0:
            raise ValueError('Expected a nonnegative election for a unique kicker price')
        (issuer,) = prices
        if issuer.keyword_rule == 'kicker' and count > 1:
            raise ValueError('Only multikicker permits repeated elections')
        if not count:
            return price
        cost = issuer.cost
        if not cost or not cost.mana or cost.model_dump(exclude_defaults=True, exclude={'mana'}):
            raise ValueError('Expected a mana-only kicker cost')
        symbols = mana_symbols(cost.mana)
        if count > 1:
            if not all(symbol.isdecimal() for symbol in symbols):
                raise ValueError('Repeated payment requires a generic mana price')
            cost = Cost(mana='{' + str(scale(count, sum(map(int, symbols)))) + '}')
        return price.model_copy(update={'additional': (*price.additional, cost)})

    def _select_modes(self, choices: ac.Choices) -> None:
        """Check the announced set once. A missing predicate matters only when the bounds disagree."""
        if not isinstance(self.modes, tuple) or len(set(self.modes)) != len(self.modes):
            raise ValueError('Select distinct modes')
        available = {
            e.mode
            for e in self.graph.abilities
            if e.mode is not None
            and e.declaration is self.edge.declaration
            and e.action_id == self.edge.action_id
            and e.route_index == self.edge.route_index
        }
        if not set(self.modes) <= available or (self.edge.mode and self.edge.mode not in self.modes):
            raise ValueError('Select admitted modes including the chosen edge')
        size = len(self.modes)
        allowed: bool | None = choices.minimum <= size <= choices.maximum
        if isinstance(choices, ac.ConditionalChoices):
            bounds = choices.change.count
            changed = bounds.minimum <= size <= bounds.maximum
            if changed != allowed:
                applies = choices.change.applies(self.kicker_count, self.controls_commander)
                allowed = None if applies is None else changed if applies else allowed
        object.__setattr__(self, 'modes_allowed', allowed)

    @property
    def intrinsic_choices(self) -> bool:
        """Only intrinsic spell elections can combine the target scopes of unpriced modes."""
        action = self.edge.declaration
        return (
            CANONICAL
            and isinstance(action, ac.SpellAbility)
            and (
                self.kicker_count is not None
                or self.battlefield is not None
                or bool(self.modes and action.choices and not any(m.cost for m in action.choices.options))
            )
        )

    @property
    def source(self) -> SourceAbilityId:
        return self.edge.source_id

    @property
    def identity_field(self) -> str:
        return _identity_field(self.edge)

    def matches_actor(self, context: PredicateContext) -> bool:
        """A result can name a different player from the acting spell or ability."""
        actor = context.facts.get('actor')
        if self.identity_field == 'cast_id' and context.event == 'search-library':
            return self.search_actor(actor, context.facts.get('caster'))
        if CANONICAL and context.event == 'damage-dealt':
            return self.damage_actor(context) is True
        return actor == self.actor

    def damage_actor(self, context: PredicateContext) -> bool | None:
        """Damage names the recipient as actor. Use the dealer only when the source deals the hit."""
        facts = context.facts
        caster = facts.get('caster') if self.identity_field == 'cast_id' else None
        controller = None
        if facts.get('dealer') == self.edge.object_id:
            field = 'dealer_controller' if self.actor in ('you', 'opponent') else 'dealer_controller_id'
            controller = facts.get(field)
        if self.actor == 'player' or (caster is None and controller in (None, 'either')):
            return None
        return caster in (None, self.actor) and controller in (None, 'either', self.actor)

    def search_actor(self, actor: object, caster: object) -> bool:
        """Check the same evidence at selection and when consuming the found role."""
        if self.actor in ('you', 'opponent'):
            return actor == self.actor and caster in (None, self.actor)
        return self.actor != 'player' and caster == self.actor and actor in ('you', self.actor)

    def owns(self, graph: CompiledGraph, edge: Ability) -> bool:
        """Only sibling results on the same admitted route can share this occurrence."""
        owner = self.edge
        return graph is self.graph and (
            edge is owner
            or (
                owner.action_id is not None
                and edge.action_id == owner.action_id
                and edge.declaration is owner.declaration
                and edge.source_id == self.source
                and edge.route_index == owner.route_index
                and (edge.mode in (None, owner.mode) or (self.intrinsic_choices and edge.mode in self.modes))
                and any(edge is candidate for candidate in graph.abilities)
            )
        )

    def context(self, *, object_id: str | None = None, resolution: dict[str, dict] | None = None) -> PredicateContext:
        facts = {self.identity_field: self.identity, 'actor': self.actor}
        if object_id is not None:
            facts['object'] = object_id
        return PredicateContext(facts, {}, resolution, action=self.source, announcement=self)


def _has_x(mana: str | None) -> bool:
    return bool(mana and 'X' in mana_symbols(mana))


def action_values(
    graph: CompiledGraph,
    edge: Ability,
    *,
    identity: str,
    actor: str,
    chosen_x: int | None,
    payment: CastPaymentTotal | None = None,
    resolved: tuple[Resolution, ...] | None = (),
    additional_index: int | None = None,
    modes: tuple[str, ...] = (),
    pay_optional: bool | None = None,
    choice: str | None = None,
    kicker_count: int | None = None,
    battlefield: CandidatePool | None = None,
) -> ActionValues:
    """Bind a graph use without inferring affordability or a successful resolution."""
    return ActionValues(
        graph,
        edge,
        identity,
        actor,
        chosen_x,
        payment,
        resolved,
        additional_index,
        modes,
        pay_optional,
        choice,
        kicker_count,
        battlefield,
    )


def cast_entry(trigger: Endpoint | None, card: dict) -> bool:
    """Only a permanent's own entry can read X from its printed spell price."""
    from pipeline.transforms.strategy.card_rules import BATTLEFIELD_ENTRY_EVENTS
    from pipeline.transforms.strategy.conditional_edges import event_accepts

    return bool(
        trigger
        and trigger.event in BATTLEFIELD_ENTRY_EVENTS
        and trigger.subject == 'self'
        and trigger.origin in (None, 'stack')
        and trigger.token is not True
        and _has_x(card.get('mana_cost'))
        and event_accepts('spell-cast', card, trigger.event)
    )


def entry_values(
    graph: CompiledGraph, edge: Ability, context: PredicateContext | None, actor: str | None
) -> tuple[bool | None, ActionValues | None]:
    """Match the entering permanent to the cast before reading the spell's final X."""
    from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction
    from pipeline.transforms.strategy.conditional_edges import event_accepts
    from pipeline.transforms.strategy.player_bindings import trigger_witness

    if not context or not context.trigger or not edge.trigger or not context.trigger.event:
        return None, None
    use = context.trigger.announcement
    if (
        not isinstance(use, ActionValues)
        or use.graph is not graph
        or use.edge.line != 0
        or use.edge.object_id != edge.object_id
        or use.additional_index is not None
        or edge.granted_by
        or edge.created_by
        or edge.copy_origin
        or not cast_entry(edge.trigger, graph._cards[edge.position])
    ):
        return None, None
    entry = trigger_witness(edge, context)
    if not entry:
        return False, None
    facts = entry.facts
    face = entry.objects.get(edge.object_id, {})
    valid = conjunction(
        (
            entry.check(edge.trigger, holder=edge.object_id),
            event_accepts(entry.event, face),
            entry.cause in (None, use.source),
            compare_values('eq', facts.get('cast'), True, strict=True),
            compare_values('eq', facts.get('origin'), 'stack'),
            compare_values('eq', facts.get('cast_id'), use.identity),
            compare_values('eq', face.get('oracle_id'), edge.oracle_id),
            facts.get('caster') in (None, use.actor),
            facts.get('token') is not True,
            facts.get('source') in (None, edge.object_id),
            facts.get('object_controller') in (None, actor),
            actor not in ('player', 'opponent'),
            compare_values('eq', actor, use.actor),
            context.facts.get('cast_id') in (None, use.identity),
            context.facts.get('caster') in (None, use.actor),
            True if use.effective_x is not None else None,
        )
    )
    return valid, use if valid is True else None


def _entry_selection(
    graph: CompiledGraph, edge: Ability, occurrence: Observation
) -> tuple[bool | None, ActionValues | None]:
    """Recheck the exact cast on the selection before using X for a limit or a hit."""
    from pipeline.transforms.strategy.bargain_rules import same_cast

    group = occurrence.participants
    if not group or not group._action or not occurrence.trigger:
        return None, None
    valid, source = entry_values(graph, edge, occurrence.context(), group.actor)
    if not source:
        return valid, None
    if group.edge is not edge or group._action is not source:
        return False, None
    if not same_cast(edge.object_id, occurrence, (occurrence.trigger,), (source,)):
        return False, None
    return True, source


def result_x(graph: CompiledGraph, edge: Ability, occurrence: Observation) -> tuple[bool | None, int | None]:
    """Read the resolving action's X before comparing any offered amount."""
    from pipeline.transforms.strategy.typed_guards import supply

    if CANONICAL and isinstance(edge.declaration, ac.TriggeredAbility):
        valid, source = _entry_selection(graph, edge, occurrence)
        if not source:
            return valid, None
        dealer = source.damage_actor(occurrence.context())
        return dealer, source.effective_x if dealer is True else None
    use = occurrence.announcement
    if not isinstance(use, ActionValues):
        return None, None
    context = occurrence.context()
    facts = context.facts
    bound = occurrence.participants
    # A selection identifies an action independently of the offered amount.
    if bound and (bound.actor != use.actor or bound._action not in (None, use)):
        return False, None
    selected = bound is not None and bound._action is use
    if not use.owns(graph, edge):
        return (False if selected and use.graph is graph else None), None
    damage = occurrence.event == 'damage-dealt'
    if (selected or damage) and facts.get(use.identity_field) not in (None, use.identity):
        return False, None
    if damage:
        if use.damage_actor(context) is False:
            return False, None
    elif selected and facts.get('actor') is not None and not use.matches_actor(context):
        return False, None
    key = 'action.effective_x'
    count = supply(frozenset({key}), context).get(key)
    return (True, count) if type(count) is int else (None, None)


def _same_snapshot(left: object, right: object) -> bool:
    """Compare nested facts without accepting a Boolean as a mana value."""
    if type(left) is not type(right):
        return False
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_same_snapshot(value, right[key]) for key, value in left.items())
    if isinstance(left, (tuple, list)) and isinstance(right, (tuple, list)):
        return len(left) == len(right) and all(_same_snapshot(a, b) for a, b in zip(left, right, strict=True))
    return left == right


@dataclass(frozen=True, slots=True)
class SearchWitness:
    """Retain the member checked at selection, before the pending entry can rebind its facts."""

    search: Ability
    member: str
    actor: str
    identity: str | None
    evidence: AnnouncedValue | ActionValues | None
    snapshot: dict | None
    # The public fields describe a selection. Construction and dataclasses.replace
    # cannot supply the original proposal needed to verify it.
    _proposal: Observation | None = field(init=False, default=None, repr=False, compare=False)

    def _verified(self, graph: CompiledGraph) -> bool:
        """Replay the search on its own facts. A supplied verdict alone cannot authorize a dependent result."""
        if self._proposal is None or not any(self.search is a for a in graph.abilities):
            return False
        valid, found = graph.bind_pending(self.search, self._proposal)
        return (
            valid is True
            and found.selection is not None
            and found.selection.evidence is self.evidence
            and found.selection == self
            and _same_snapshot(found.selection.snapshot, self.snapshot)
        )


def _reads_x(edge: Ability) -> bool:
    return bool(
        edge.output
        and edge.output.event == 'search-library'
        and any(
            g.names.intersection(('action.effective_x', 'action.chosen_x', 'announcement.X'))
            for g in edge.output.guards
        )
    )


def _named_find(edge: Ability, *, consumer: Ability | None = None) -> bool:
    """Bind one verified card per proposal, independently of the search's upper bound."""
    from pipeline.transforms.strategy.ability_events import SearchResult
    from pipeline.transforms.strategy.participant_assignments import found_reference

    if _reads_x(edge):
        return True
    result = edge.printed_result
    if not (
        CANONICAL
        and isinstance(result, SearchResult)
        and result.result_id
        and result.maximum is not None
        and result.found
        and result.found.destination in (None, 'battlefield', 'hand')
        and edge.output
        and edge.output.event == 'search-library'
    ):
        return False
    if consumer is None:
        return True
    ref = found_reference(consumer.printed_result)
    return ref is not None and ref.origin == result.result_id


_OWNER_FIELDS = frozenset({'object_owner', 'owner', 'origin_player'})


def _found_card(edge: Ability, occurrence: Observation) -> bool | None:
    """A search for one card cannot bind a group or a card in another player's library."""
    from pipeline.transforms.strategy.ability_events import SearchResult
    from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction

    result = edge.printed_result
    if not isinstance(result, SearchResult) or not result.found or occurrence.event != 'search-library':
        return True
    facts = occurrence.facts
    checks: list[bool | None] = []
    # Pending events normalize both count spellings to amount. A named
    # member cannot belong to an empty or oversized selection.
    if result.maximum is not None and ('amount' in facts or 'quantity' in facts):
        count = facts.get('amount', facts.get('quantity'))
        checks.append(compare_values('lte', count, result.maximum, strict=True))
        checks.append(compare_values('gt', count, 0, strict=True))
    checks.append(_search_owner(edge, occurrence, facts))
    return conjunction(checks)


def _search_owner(edge: Ability, search: Observation, facts: dict) -> bool | None:
    """Check ownership against the original searcher, even when the proposal describes a later result."""
    from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction

    evidence = search.participants
    seat = evidence.actor if evidence and evidence.edge is edge else search.facts.get('source_controller')
    checks = []
    for name in _OWNER_FIELDS:
        if name not in facts:
            continue
        owner = facts[name]
        expected = search.facts.get('actor') if owner in ('you', 'opponent') else seat
        checks.append(compare_values('eq', owner, expected if expected != 'either' else None))
    return conjunction(checks)


def _needs_target_x(graph: CompiledGraph, edge: Ability, action: ac.TriggeredAbility) -> bool:
    """Follow the selected roles of this result, without blocking independent siblings."""
    from pipeline.transforms.strategy import ability_participants as p
    from pipeline.transforms.strategy.ability_selection import target_needs_resolved_x

    groups = {
        s.id for s in action.targets if s.mode in (None, edge.mode) and target_needs_resolved_x(s, triggered=True)
    }
    if not groups:
        return False
    pending = [edge]
    seen = set()
    while pending:
        current = pending.pop()
        if current.key in seen:
            continue
        seen.add(current.key)
        if current.selection_id in groups:
            return True
        # A player or stack reference need not have a separate targeting port.
        result = current.printed_result
        if result and any(
            isinstance(ref, p.Ref) and isinstance(ref.origin, str) and ref.origin in groups for _, ref in result
        ):
            return True
        pending.extend(s for s in graph.dependencies(current) if s and s.action_id == edge.action_id)
    return False


def bind_selection(
    graph: CompiledGraph, edge: Ability, occurrence: Observation, valid: bool | None
) -> tuple[bool | None, Observation]:
    """Keep one named find attached to its entry. A shuffle does not depend on finding a card."""
    evidence = occurrence.announcement
    identity = occurrence.facts.get(_identity_field(edge))
    # A stack move can describe the payment of the affected spell, not the acting spell.
    if (
        CANONICAL
        and edge.kind == 'spell'
        and occurrence.cast_payment
        and not evidence
        and edge.output
        and edge.output.origin != 'stack'
    ):
        from pipeline.transforms.strategy.bargain_rules import same_cast

        if not same_cast(edge.object_id, occurrence, (), ()):
            return False, replace(occurrence, selection=None)
        # The verified total can identify this cast on both the find and its later use.
        identity = occurrence.cast_payment.cast_id
    if isinstance(evidence, ActionValues):
        if not evidence.owns(graph, edge):
            return (False if valid is False else None), replace(occurrence, selection=None)
        if evidence.intrinsic_choices and evidence.modes_allowed is not True:
            return (False if valid is False else evidence.modes_allowed), replace(occurrence, selection=None)
        if CANONICAL and evidence.identity_field == 'cast_id':
            from pipeline.transforms.strategy.bargain_rules import same_cast

            # A missing spend on one receipt cannot cancel a known total
            # from the same cast. Different casts never complete together.
            if not same_cast(edge.object_id, occurrence, (), (evidence,)):
                return False, replace(occurrence, selection=None)
        elif occurrence.cast_payment not in (None, evidence.payment):
            return (False if valid is False else None), replace(occurrence, selection=None)
    if CANONICAL and valid is True and occurrence.event == 'search-library':
        valid = _found_card(edge, occurrence)
    if valid is not True:
        return valid, replace(occurrence, selection=None)
    if (
        CANONICAL
        and isinstance(edge.declaration, ac.TriggeredAbility)
        and _needs_target_x(graph, edge, edge.declaration)
    ):
        from pipeline.transforms.strategy.ability_events import DamageResult

        result = edge.printed_result
        if isinstance(result, DamageResult) and result.amount is None:
            # The target limit alone cannot supply a damage amount.
            return None, occurrence
        # Explicit X damage checks the receipt in result_x before computing the amount.
        if not isinstance(result, DamageResult) or result.x_factor is None:
            valid, _ = _entry_selection(graph, edge, occurrence)
            if valid is not True:
                return valid, replace(occurrence, selection=None)
        if edge.selection_id:
            group = occurrence.participants
            assert group
            members = group.assignments.get(edge.selection_id, ())
            if occurrence.facts.get('object') not in (m.identity for m in members):
                return False, occurrence
            valid = graph.participants(
                edge, group.assignments, pools=group.pools, actor=group.actor, context=occurrence.context()
            ).possible
            if valid is not True:
                return valid, occurrence
    facts = occurrence.facts
    member, actor = facts.get('object'), facts.get('actor')
    snapshot = (occurrence.resolution or {}).get(member) if isinstance(member, str) else None
    if _named_find(edge):
        if not actor or not member or (_reads_x(edge) and (not evidence or not identity)):
            return True, replace(occurrence, selection=None)
        # Permission to search (even unsuccessfully) is distinct from
        # evidence that this member came from the declared library.
        from pipeline.transforms.strategy.ability_events import SearchResult

        result = edge.printed_result
        if CANONICAL and isinstance(result, SearchResult) and result.library_owner and _OWNER_FIELDS.isdisjoint(facts):
            return True, replace(occurrence, selection=None)
        witness = SearchWitness(edge, member, actor, identity, evidence, deepcopy(snapshot))
        # Keep the action and graph edges by identity. Isolate caller-editable
        # search facts from both the entry and the receipt's public snapshot.
        proposal = replace(
            occurrence,
            facts=deepcopy(facts),
            objects=deepcopy(occurrence.objects),
            resolution=deepcopy(occurrence.resolution),
            selection=None,
        )
        object.__setattr__(witness, '_proposal', proposal)
        return True, replace(occurrence, selection=witness)
    if edge.from_results:
        sources = graph.dependency_roles(edge).get('subject', ())
        searches = [source for source in sources if source and _named_find(source, consumer=edge)]
        if searches:
            receipt = occurrence.selection
            if (
                not isinstance(receipt, SearchWitness)
                or not any(source is receipt.search for source in searches)
                or receipt.search.action_id != edge.action_id
                or receipt.search.source_id != edge.source_id
                or not receipt._verified(graph)
            ):
                return None, occurrence
            # A verified search excludes a different card or a different
            # use. Missing or unverifiable evidence still proves neither.
            if (member and member != receipt.member) or (
                identity and receipt.identity and identity != receipt.identity
            ):
                return False, occurrence
            if edge.output and edge.output.is_battlefield_entry:
                if facts.get('cast') is True or facts.get('played') is True:
                    return False, occurrence
                if (
                    edge.output.actor in ('you', 'opponent')
                    and facts.get('object_controller') in ('you', 'opponent')
                    and facts['object_controller'] != edge.output.actor
                ):
                    return False, occurrence
            if CANONICAL and receipt._proposal is not None:
                owner = _search_owner(receipt.search, receipt._proposal, facts)
                if owner is not True:
                    return owner, occurrence
            if (
                receipt.evidence is not evidence
                or (
                    isinstance(evidence, ActionValues)
                    and evidence.identity_field == 'cast_id'
                    and not evidence.search_actor(actor, facts.get('caster'))
                )
                or (identity, actor, member) != (receipt.identity, receipt.actor, receipt.member)
                or not _same_snapshot(snapshot, receipt.snapshot)
                # With no resolution snapshot the search checked the supplied
                # object. Reusing its identifier cannot substitute a new card.
                or (
                    snapshot is None
                    and receipt._proposal is not None
                    and not _same_snapshot(
                        occurrence.objects.get(receipt.member), receipt._proposal.objects.get(receipt.member)
                    )
                )
            ):
                return None, occurrence
    return True, occurrence
