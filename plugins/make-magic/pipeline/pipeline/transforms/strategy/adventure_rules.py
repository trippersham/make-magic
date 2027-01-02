"""CR 716. Bind the Adventure replacement and the resulting ordinary play permission."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal

from pipeline.transforms.strategy.ability_contract import SpellAbility
from pipeline.transforms.strategy.card_rules import Endpoint
from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction
from pipeline.transforms.strategy.combat_events import _identity
from pipeline.transforms.strategy.event_evidence import Ability
from pipeline.transforms.strategy.fragments import compile_fragment
from pipeline.transforms.strategy.replacement_rules import ReplacementOutcome, apply_pending

if TYPE_CHECKING:
    from pipeline.transforms.strategy.casting_payments import Assessment
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.participant_assignments import Member
    from pipeline.transforms.strategy.provision_copies import SelectedCopy
    from pipeline.transforms.strategy.provision_foundry import ResolutionMove
    from pipeline.transforms.strategy.regulations import Cast


class AdventureExit(Ability):
    """An intrinsic resolution replacement. The price of a printed instruction never governs it."""


def departure_edge(face: dict, normal: dict, lines: set[int], edges: Sequence[Ability]) -> AdventureExit | None:
    """Use an admitted spell on the selected inset. Its effects need not succeed."""
    if not normal.get('adventure') or normal['adventure'].get('name') != face['name']:
        return None
    for edge in edges:
        action = edge.declaration
        if isinstance(action, SpellAbility) and action.line in lines and edge.line in lines and not edge.holder:
            return AdventureExit(
                face['name'],
                edge.position,
                action.line,
                'adventure',
                face['type_line'],
                edge.oracle_id,
                output=Endpoint(event='card-exiled', subject='self', actor='you', fragment='', origin='stack'),
                kind='spell',
                conditions=('As the Adventure resolves.',),
            )
    return None


@dataclass(frozen=True)
class Departure:
    """A proposed replacement can succeed on a spell copy without leaving a playable card."""

    applies: bool | None
    outcome: ReplacementOutcome | None = None
    _grant: tuple[Adventure, str | None, str, str, str] | None = field(init=False, default=None, repr=False)

    def permission(self, current: Member) -> Permission:
        """Supply the exiled incarnation, including its occurrence identity (CR 400.7)."""
        return Permission(self, current)


@dataclass(frozen=True)
class Permission:
    """Bind this origin grant to the same position and verified record in its normal casting view."""

    departure: Departure
    current: Member

    def allows(
        self, graph: CompiledGraph, action: Cast, identity: str | None, facts: Mapping[str, object]
    ) -> bool | None:
        """The new proposal must agree with the card that still occupies this exile."""
        proof = self.departure._grant
        if not proof:
            return False if self.departure.applies is not None else None
        route, occurrence, actor, owner, stack = proof
        pos = route.edge.position
        card = self.current
        identity = _identity(identity)
        if (
            pos >= len(graph.sources)
            or action.subject != route.edge.object_id
            or not graph._outside_stack.get(pos, {}).get('adventure')
        ):
            return False
        source = graph.sources[pos]
        normal = route.graph.card_at_rest(pos)
        return conjunction(
            (
                source.fingerprint == route.graph.sources[pos].fingerprint,
                source.oracle_id == route.edge.oracle_id,
                matches(normal, graph._cards[pos]),
                source.face == normal['name'] and graph.card_at_rest(pos) == normal,
                compare_values('eq', action.origin, 'exile'),
                compare_values('eq', _identity(action.actor), actor),
                action.priority,
                # CR 400.7. Both zone changes create a new object.
                compare_values('ne', occurrence, stack),
                compare_values('ne', identity, occurrence),
                compare_values('ne', identity, stack),
                card.kind == 'object' and card.token is not True,
                *(
                    compare_values('eq', evidence[key], value)
                    for evidence in (facts, card.facts)
                    for key, value in (
                        ('is_card', True),
                        ('copy', False),
                        ('exile_occurrence', occurrence),
                        ('object_owner', owner),
                    )
                    if key in evidence
                ),
                matches(normal, card.resolution),
                compare_values('eq', card.position, pos, strict=True),
                compare_values('eq', _identity(card.identity), occurrence),
                compare_values('eq', card.zone, 'exile'),
                compare_values('eq', card.owner, owner) if card.owner is not None else True,
            )
        )


@dataclass(frozen=True)
class Adventure:
    """Discovery exposes the issuer. Departure needs an independently supplied stack occurrence."""

    graph: CompiledGraph = field(repr=False)
    edge: AdventureExit
    operation: Literal['cast'] = 'cast'
    verb: Literal['regulate'] = 'regulate'

    def depart(
        self, spell: Member, move: ResolutionMove, *, cast: Assessment | None = None, copy: SelectedCopy | None = None
    ) -> Departure:
        """Apply CR 716.3c-d to one resolving spell or qualified copy, even without a resolution payment."""
        from pipeline.transforms.strategy.casting_payments import stack_exit

        graph, edge = self.graph, self.edge
        if not isinstance(edge, AdventureExit):
            return Departure(False)
        if not any(a is edge for a in graph.abilities) or not graph._available(edge):
            return Departure(None)
        pos = edge.position
        controller, owner, identity = _identity(spell.controller), _identity(spell.owner), _identity(spell.identity)
        if copy is not None:
            qualified = conjunction(
                (
                    cast is None,
                    copy.possible,
                    copy.targets_valid,
                    copy.copy is spell,
                    copy.spell.position == pos,
                    copy._adventure is graph,
                )
            )
        elif cast is not None:
            payment = cast.spell.cast_payment
            qualified, other = stack_exit(
                graph, cast, identity=identity, spell=edge.object_id, caster=payment.caster if payment else None
            )
            if other is not None:
                return Departure(None)
            if 'object_owner' in cast.spell.facts:
                qualified = conjunction((qualified, compare_values('eq', owner, cast.spell.facts['object_owner'])))
        else:
            return Departure(None)
        applies = conjunction(
            (
                qualified,
                move._default(spell, copy=copy is not None),
                spell.kind == 'spell' and spell.token is not True,
                compare_values('eq', spell.position, pos, strict=True),
                compare_values('eq', spell.zone, 'stack'),
                compare_values('eq', spell.facts.get('copy'), copy is not None),
                compare_values('eq', spell.facts.get('is_card'), copy is None),
                matches(graph._cards[pos], spell.resolution),
                True if controller and owner and identity else None,
            )
        )
        if applies is not True or not controller or not owner or not identity:
            return Departure(applies)
        pending = move.pending(graph, spell, copy=copy is not None)
        if pending is None:
            return Departure(None)
        pending = replace(
            pending,
            facts=dict(pending.facts, actor=controller, exile_occurrence=move.exile_occurrence),
            action=edge.source_id,
            cause=edge.source_id,
            producer_key=edge.key,
            cast_payment=cast.spell.cast_payment if cast else None,
        )
        facts = dict(pending.facts, destination='exile')
        del facts['destination_owner']
        moved = replace(pending, event='card-exiled', facts=facts)
        if copy is None:
            # A card in exile again has only the normal characteristics (CR 716.4).
            from copy import deepcopy

            moved = replace(moved, objects={identity: deepcopy(graph.card_at_rest(pos))})
        outcome = replace(apply_pending(edge, moved, ()), proposed=pending, applied=(edge.key,), status='substituted')
        result = Departure(True, outcome)
        if copy is None and outcome.observed:
            object.__setattr__(result, '_grant', (self, _identity(move.exile_occurrence), controller, owner, identity))
        return result


def matches(face: dict, supplied: dict | None) -> bool | None:
    """A supplied spell snapshot must agree with the selected characteristics."""
    if supplied is None:
        return True
    if supplied.get('card_faces') or supplied.get('selected_face', face['name']) != face['name']:
        return False
    if supplied.get('oracle_text') is not None and supplied['oracle_text'] != face.get('oracle_text'):
        return False
    return conjunction(
        compare_values('eq', supplied[k], face.get(k))
        for k in ('oracle_id', 'name', 'type_line', 'mana_cost', 'cmc')
        if k in supplied
    )


def bound(graph: CompiledGraph, subject: str | None) -> Iterator[Adventure]:
    """Discover casting access only for adventurers with a castable normal face."""
    for edge in graph.abilities:
        if (
            isinstance(edge, AdventureExit)
            and subject in (None, edge.object_id)
            and graph._available(edge)
            and compile_fragment('-t:land')(graph.card_at_rest(edge.position))
        ):
            yield Adventure(graph, edge)
