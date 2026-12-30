"""Pregame permissions, entry qualifications and activator-bound turn windows.

These rules qualify existing Event results. Their queries establish conditional
static eligibility, never payment, an occurrence or a simulated turn queue.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from pydantic import Field

from pipeline.transforms.strategy import ability_participants as p
from pipeline.transforms.strategy.bindings import Guard
from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction, covers, disjoint
from pipeline.transforms.strategy.compiler_diagnostics import RuleViolation
from pipeline.transforms.strategy.graph_builder import CANONICAL

if TYPE_CHECKING:
    from pipeline.transforms.strategy.ability_contract import Ability
    from pipeline.transforms.strategy.ability_events import Effect
    from pipeline.transforms.strategy.ability_provisions import BoundProvision
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.event_evidence import Ability as Edge


class PregameOption(p.Closed):
    """An opening-hand holder may enter under a nonstarting player's setup option.

    The mandatory consequence is an ordinary Event effect, not an activation
    price. It stays linked to the entry even when the option is declined.
    """

    kind: Literal['pregame-option']
    clause: p.Text
    player: p.DirectRef
    card: p.ObjectRef
    starting: Literal['nonstarting']
    window: Literal['after-mulligans-before-first-turn']
    entry: p.Operation[Literal['action']]
    if TYPE_CHECKING or CANONICAL:
        required_result: p.Operation[Literal['action']] = Field(
            description='Name the mandatory result of choosing this entry, such as the exile. It is not a cost.'
        )
    else:
        consequence: p.Operation[Literal['action']]

        @property
        def required_result(self) -> p.Operation[Literal['action']]:
            return self.consequence


class EntryWithCounters(p.Closed):
    """Counter placement qualifies the same entry rather than following success."""

    kind: Literal['entry-with-counters']
    clause: p.Text
    entry: p.Operation[Literal['action']]
    placement: p.Operation[Literal['action']]


class NextTurnSkip(p.Closed):
    """Skip the activator's next beginning, including an extra turn.

    A current turn is outside this window. Several independent applicable skips
    each affect a successive beginning; this record does not create a queue.
    """

    kind: Literal['next-turn-skip']
    clause: p.Text
    player: p.DirectRef
    window: Literal['next-turn-to-begin']


type Rule = PregameOption | EntryWithCounters | NextTurnSkip


def _intrinsic(ref: p.Ref, origin: str) -> bool:
    return ref.origin == origin and ref.role in (None, 'subject') and ref.via is None


def _result(ability: Ability, ref: p.Operation, index: int):
    """References identify one earlier result on this actual declaration."""
    matches = [(i, effect) for i, effect in enumerate(ability.effects) if effect.result_id == ref.origin]
    if len(matches) != 1 or matches[0][0] >= index:
        raise ValueError('Window needs a unique earlier result on its owning ability')
    return matches[0][1]


def _same_scope(owner, other) -> None:
    if owner.mode != other.mode or owner.payment != other.payment:
        raise ValueError('Window references a different mode or payment')


def _hand_selector(card: p.EligibleObject, exclusions: list[str]) -> bool:
    """The remaining hand already excludes the holder. No other restriction can narrow the choice."""
    if card.controller == 'you':
        return not card.guards and not exclusions
    ownership = Guard(snapshot='resolution', condition='event.object_owner == event.actor')
    return (
        card.controller == 'either'
        and card.snapshot == 'resolution'
        and exclusions in ([], ['self'])
        and len(card.guards) == 1
        and card.guards[0].as_guard().same_constraints(ownership)
    )


def validate(rule: Rule, ability: Ability, index: int, lines: tuple[str, ...]) -> None:
    """Check semantic relationships without interpreting the source citation."""
    from pipeline.transforms.strategy import ability_contract as ac
    from pipeline.transforms.strategy import ability_events as ev

    if not 0 <= index < len(ability.effects):
        raise ValueError('Window result is outside its owning ability')
    owner = ability.effects[index]
    if isinstance(rule, NextTurnSkip):
        if ability.kind != 'activated':
            raise ValueError('Turn skip requires an activated ability')
        if not _intrinsic(rule.player, 'you'):
            raise ValueError('Turn skip must select the activator')
        if owner.after or owner.payment or owner.conditions or owner.requires or owner.guards or owner.check:
            raise ValueError('Mandatory skip cannot depend on a sibling result or optional payment')
        return
    if ability.kind != 'static' or ability.modifies is not None:
        raise RuleViolation(
            'Pregame window requires an ordinary static declaration',
            code='pregame-owner',
            expected='A pregame provision belongs to a static ability with no modification trigger.',
            observed=f'kind={ability.kind!r}, modifies={getattr(ability, "modifies", None)!r}',
        )
    entry = _result(ability, rule.entry, index)
    if not isinstance(entry, ev.EntryResult) or not isinstance(entry.subject, p.Ref):
        raise ValueError('Pregame entry must name the holder entering')
    if not _intrinsic(entry.subject, 'self'):
        raise ValueError('Pregame entry must select this holder')
    _same_scope(owner, entry)
    if isinstance(rule, PregameOption):
        if not _intrinsic(rule.player, 'you') or not _intrinsic(rule.card, 'self'):
            raise RuleViolation(
                'Opening hand must belong to the option player and contain this holder',
                code='opening-hand-owner',
                expected='player.from must be you and card.from self. Each needs role subject or null, and via null.',
                observed=f'player={rule.player.model_dump(by_alias=True)}, card={rule.card.model_dump(by_alias=True)}',
            )
        consequence = _result(ability, rule.required_result, index)
        if not isinstance(consequence, ev.ObjectResult) or consequence.event != 'card-exiled':
            raise ValueError('Pregame consequence must be the declared exile Event')
        subject = consequence.subject
        if isinstance(subject, p.Ref):
            if not isinstance(ability, ac.StaticSelection) or not isinstance(subject.origin, str):
                raise ValueError('Pregame consequence needs a single named selection')
            slots = [s for s in ability.targets if s.id == subject.origin]
            if (
                len(slots) != 1
                or not isinstance(slot := slots[0], p.NamedParticipant)
                or not _intrinsic(subject, slot.id)
                or slot.mode != consequence.mode
                or slot.targeting
                or slot.group_by
                or not isinstance(slot.count, p.PossibleCount)
                or not isinstance(slot.eligible, p.Object)
                or slot.eligible.fragment
                or not _hand_selector(slot.eligible, slot.distinct_from)
                or entry.optional is not True
                or consequence.optional is not False
            ):
                raise ValueError('An optional entry requires a mandatory choice from the remaining hand')
            subject = slot.eligible
        elif not isinstance(subject, p.Object) or subject.controller != 'you':
            raise ValueError('Pregame consequence must select a card from that same player hand')
        if subject.zone != 'hand' or subject.destination != 'exile' or subject.token is not False:
            raise ValueError('Pregame consequence must exile a card')
        if len(consequence.after) != 1 or consequence.after[0].origin != rule.entry.origin:
            raise ValueError('Mandatory consequence must depend on the exact entry')
        if consequence.after[0].role not in (None, 'action') or consequence.after[0].via is not None:
            raise ValueError('Pregame consequence requires the entry operation itself')
        _same_scope(owner, consequence)
        if consequence.requires or consequence.guards or consequence.check:
            raise ValueError('Mandatory exile cannot have an independent restriction')
    else:
        placement = _result(ability, rule.placement, index)
        if not isinstance(placement, ev.PlacementResult) or placement.event != 'counter-placed':
            raise ValueError('Entry qualification needs an ordinary counter placement')
        if placement.subject != entry.subject:
            raise ValueError('Entry counters must belong to the entering holder')
        _same_scope(owner, placement)
        if placement.after:
            raise ValueError('Entry counter is part of entry, not an after-success operation')
        if not placement.counter_kind or not isinstance(placement.quantity, int) or placement.quantity <= 0:
            raise ValueError('Entry counter kind and positive amount must be known')


def pregame_consequence(ability: Ability, effect: Effect, source: str) -> bool:
    """Only a cited, verified entry rule can exempt an offer from payment linkage."""
    from pipeline.transforms.strategy.ability_events import RuleResult

    for index, result in enumerate(ability.effects):
        if not isinstance(result, RuleResult) or not isinstance(rule := result.rule, PregameOption):
            continue
        if rule.required_result.origin == effect.result_id and rule.clause.strip() and rule.clause in source:
            validate(rule, ability, index, (source,))
            return True
    return False


@dataclass(frozen=True)
class PregameFacts:
    """Known setup facts for one occurrence; a printed position is not identity."""

    source_position: int
    source_identity: str | None
    player: str | None
    opening_hand: tuple[str, ...] | None
    starting_player: str | None
    mulligans_complete: bool | None
    first_turn_started: bool | None
    # A partial hand can establish membership, but cannot establish absence.
    hand_complete: bool = True
    entered: Edge | None = None
    selected: tuple[str, ...] | None = None


@dataclass(frozen=True)
class TurnWindow:
    """A proposed beginning with its supplied rank among this player's pending turns.

    The rank is evidence supplied by the caller, never a generated turn queue.
    """

    player: str | None
    beginning: bool | None
    next_for_player: bool | None
    extra: bool | None = None
    ordinal: int | None = 1


@dataclass(frozen=True)
class EntryFacts:
    """The proposed same-occurrence assignment for two named entry results."""

    source_position: int
    entrant_identity: str | None
    counter_identity: str | None
    entry_result: str | None
    placement_result: str | None


@dataclass(frozen=True)
class WindowActivation:
    """One cited activation keeps its original actor after control or zone changes."""

    source_position: int
    declaration: Ability
    identity: str | None
    activator: str | None


@dataclass(frozen=True)
class WindowResult:
    """Eligibility and provenance remain conditional on the cited action."""

    possible: bool | None
    provision: BoundProvision
    dependencies: tuple[str, ...]
    conditional_on: str
    earlier_skips: tuple[WindowActivation, ...] = ()
    selection_possible: bool | None = None


def _pregame_eligibility(rule: PregameOption, facts: PregameFacts) -> bool | None:
    """Check this player's opening hand and setup window, without taking an option."""
    present = None
    if facts.source_identity and facts.source_identity.strip() and facts.opening_hand is not None:
        present = covers(facts.opening_hand, (facts.source_identity,))
        if present is False and not facts.hand_complete:
            present = None
    return conjunction(
        (
            present,
            compare_values('ne', facts.player, facts.starting_player),
            compare_values('eq', facts.mulligans_complete, True),
            compare_values('eq', facts.first_turn_started, False),
        )
    )


def _turn_eligibility(rule: NextTurnSkip, window: TurnWindow, *, activator: str | None) -> bool | None:
    """Extra and ordinary beginnings share eligibility; an ongoing turn cannot."""
    return conjunction(
        (
            compare_values('eq', activator, window.player),
            compare_values('eq', window.beginning, True),
            compare_values('eq', window.next_for_player, True),
        )
    )


def _pregame_selection(graph: CompiledGraph, facts: PregameFacts, arrival: Edge, exile: Edge) -> bool | None:
    """Check the proposed hand assignment only after the cited holder entered."""
    from pipeline.transforms.strategy.participant_assignments import CandidatePool, Member

    subject = getattr(exile.printed_result, 'subject', None)
    if not isinstance(subject, p.Ref) or not isinstance(subject.origin, str) or facts.selected is None:
        return None
    name = subject.origin
    hand = facts.opening_hand or ()
    remaining = tuple(i for i in hand if i != facts.source_identity and i.strip())
    known = set(remaining)
    complete = facts.opening_hand is not None and facts.hand_complete and all(i.strip() for i in hand)

    def member(identity: str) -> Member:
        if exile.output and exile.output.actor == 'you':
            return Member(identity, 'object', controller=facts.player, zone='hand', token=False)
        # The graph compares self to the holder key. Hand occurrence IDs can
        # coincide with a printed position, so keep the other IDs separate.
        key = exile.object_id if identity == facts.source_identity else f'hand:{identity}'
        owner = facts.player if identity in known else None
        return Member(key, 'object', owner=owner, zone='hand', token=False)

    pool = CandidatePool(tuple(member(i) for i in remaining), complete=complete)
    proposal = tuple(member(i) for i in facts.selected)
    assignment = graph.participants(exile, {name: proposal}, pools={name: pool}, actor=facts.player)
    membership = covers(remaining, facts.selected)
    return conjunction(
        (
            None if facts.entered is None else facts.entered is arrival,
            disjoint(facts.selected, (facts.source_identity,)),
            membership if complete or membership is True else None,
            assignment.participants[name],
        )
    )


def _admitted_result(graph: CompiledGraph, bound: BoundProvision, name: str) -> Edge | None:
    """A declaration alone cannot rescue an earlier result rejected on this route."""
    matches = [
        edge
        for edge in graph.abilities
        if edge.position == bound.position
        and edge.declaration is bound.declaration
        and edge.action_id == bound.edge.action_id
        and edge.route_index == bound.edge.route_index
        and edge.holder == bound.edge.holder
        and edge.output
        and edge.printed_result
        and edge.printed_result.result_id == name
    ]
    return matches[0] if len(matches) == 1 else None


def _successive_skips(
    graph: CompiledGraph,
    activation: WindowActivation,
    window: TurnWindow,
    earlier: tuple[WindowActivation, ...],
) -> bool | None:
    """Check a supplied prefix of distinct applicable skips without constructing turns."""
    tests = [compare_values('eq', window.ordinal, len(earlier) + 1, strict=True)]
    identities = (activation.identity, *(receipt.identity for receipt in earlier))
    for i, identity in enumerate(identities):
        tests.append(compare_values('eq', identity, identity))
        tests.append(disjoint((identity,), identities[i + 1 :]))
    for receipt in earlier:
        if not any(
            isinstance(item.rule, NextTurnSkip)
            and item.declaration is receipt.declaration
            and item.position == receipt.source_position
            for item in graph.provisions
        ):
            raise ValueError('Earlier skip activation belongs to another source or ability')
        tests.append(compare_values('eq', receipt.activator, activation.activator))
    return conjunction(tests)


def query(
    graph: CompiledGraph,
    bound: BoundProvision,
    *,
    pregame: PregameFacts | None = None,
    entry: EntryFacts | None = None,
    turn: TurnWindow | None = None,
    activation: WindowActivation | None = None,
    earlier_skips: tuple[WindowActivation, ...] = (),
) -> WindowResult:
    """Use only a provision admitted by this graph, retaining its owning ability.

    No failed sibling operation can suppress a mandatory turn skip. A pregame
    selection requires successful entry. It cannot veto the option itself.
    """
    if not bound.belongs_to(graph):
        raise ValueError('Window provision does not belong to this graph')
    rule = bound.rule
    if isinstance(rule, PregameOption):
        dependencies = (rule.entry.origin, rule.required_result.origin)
        if pregame is None:
            return WindowResult(None, bound, dependencies, 'pregame option chosen')
        if pregame.source_position != bound.position:
            raise ValueError('Setup facts refer to another holder')
        arrival = _admitted_result(graph, bound, rule.entry.origin)
        exile = _admitted_result(graph, bound, rule.required_result.origin)
        selection = None
        admitted = None
        if arrival and exile:
            dependencies_after = graph.dependency_roles(exile).get('after', ())
            if len(dependencies_after) == 1 and dependencies_after[0] is arrival:
                admitted = True
                selection = _pregame_selection(graph, pregame, arrival, exile)
        possible = conjunction((_pregame_eligibility(rule, pregame), admitted))
        return WindowResult(
            possible,
            bound,
            dependencies,
            'pregame option chosen',
            selection_possible=conjunction((possible, selection)),
        )
    if isinstance(rule, NextTurnSkip):
        if activation is not None and (
            activation.source_position != bound.position or activation.declaration is not bound.declaration
        ):
            raise ValueError('Window activation belongs to another source or ability')
        result = None
        if activation is not None and activation.identity and activation.identity.strip() and turn is not None:
            result = conjunction(
                (
                    _turn_eligibility(rule, turn, activator=activation.activator),
                    _successive_skips(graph, activation, turn, earlier_skips),
                )
            )
        return WindowResult(result, bound, (), 'cited ability activated and resolved', earlier_skips)
    if isinstance(rule, EntryWithCounters):
        dependencies = (rule.entry.origin, rule.placement.origin)
        possible = None
        if entry is not None:
            if entry.source_position != bound.position:
                raise ValueError('Entry facts refer to another holder')
            possible = conjunction(
                (
                    compare_values('eq', entry.entrant_identity, entry.counter_identity),
                    compare_values('eq', entry.entry_result, rule.entry.origin),
                    compare_values('eq', entry.placement_result, rule.placement.origin),
                    True if all(_admitted_result(graph, bound, name) for name in dependencies) else None,
                )
            )
        return WindowResult(possible, bound, dependencies, 'same admitted entry occurrence')
    raise ValueError('Provision is not a supported window rule')
