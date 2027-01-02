"""CR 702.139. A printed Companion grants a choice and a separate special action."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, ClassVar, Literal

from pydantic import Field

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy.ability_participants import Closed
from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction, disjunction, sorcery_timing
from pipeline.transforms.strategy.cel_program import compile_scoped, evaluate_scoped
from pipeline.transforms.strategy.combat_events import _identity
from pipeline.transforms.strategy.corpus_rules import _printed
from pipeline.transforms.strategy.fragments import compile_fragment, object_fragment
from pipeline.transforms.strategy.provision_regulation import under_limit
from pipeline.transforms.strategy.regulations import Proposal
from pipeline.transforms.strategy.token_rules import Cost
from pipeline.transforms.strategy.typed_guards import _characteristic

if TYPE_CHECKING:
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.event_evidence import Ability
    from pipeline.transforms.strategy.participant_assignments import CandidatePool, Member


class DeckCard(Closed):
    """Only the selected starting card supplies this value."""

    mana_value: int = Field(ge=0)


def property_edge(citation: ac.Keyword, lines: list[str], card: dict, position: int, number: int) -> Ability:
    """Verify the whole standalone citation. The authored condition supplies the comparison."""
    from pipeline.transforms.strategy.direct_graph import rule_edges

    use = citation.declaration()
    clause = use.clause
    if (
        use.name != 'companion'
        or not clause
        or not clause.startswith('Companion — ')
        or clause != _printed(lines[citation.line - 1])
        or citation.occurrence != 1
    ):
        raise ValueError('Cite the full standalone Companion clause')
    check = citation.keyword.starting_deck if isinstance(citation.keyword, ac.CompanionKeyword) else None
    if check:
        compile_fragment(object_fragment(check.fragment))
        compile_scoped(check.condition, DeckCard)
    row = {'line': citation.line, 'source_clause': clause, 'effects': [{'property': use.name, 'output': None}]}
    (edge,) = rule_edges(row, lines, card, position, number, keyword=use.name)
    return replace(edge, starting_deck=check)


def _member(graph: CompiledGraph, member: Member, actor: str, check: ac.StartingDeckCondition) -> bool | None:
    """Use the pregame partition, never a later hand, battlefield or resolution snapshot."""
    if member.zone == 'sideboard':
        return True
    if member.zone is None:
        return None
    if member.kind != 'object' or member.token or member.zone not in ('command', 'library'):
        return False
    pos = member.position
    if pos is None:
        return None
    if not 0 <= pos < len(graph._cards):
        raise ValueError('Starting card position outside this graph')
    card = graph.card_at_rest(pos)
    selected = compile_fragment(object_fragment(check.fragment))(card)
    value = _characteristic('mana_value', card.get('cmc'))
    facts = {'mana_value': value} if type(value) is int and value >= 0 else {}
    satisfies = evaluate_scoped(check.condition, DeckCard, facts)
    return conjunction(
        (
            compare_values('eq', _identity(member.owner), _identity(actor)),
            compare_values('eq', member.identity, str(pos)),
            disjunction((None if selected is None else not selected, satisfies)),
        )
    )


class SpecialAction(Proposal):
    """The proposed holder and window, independent of any available mana or prior use."""

    kind: Literal['companion']
    origin: str | None
    priority_player: str | None
    turn_player: str | None
    main_phase: bool | None
    empty_stack: bool | None


@dataclass(frozen=True, slots=True)
class Transfer:
    """Keep each verdict and its exact proposal, even when the move is unproven."""

    regulation: Companion
    action: SpecialAction
    permitted: bool | None
    paid: bool | None
    moved: bool | None
    hand: Member | None


@dataclass(frozen=True, slots=True)
class Companion:
    """One printed source governs both the optional reveal and the in-game action."""

    edge: Ability
    verb: Literal['regulate'] = 'regulate'

    cost: ClassVar[Cost] = Cost(mana='{3}')
    uses_stack: ClassVar[bool] = False

    def bind(
        self,
        graph: CompiledGraph,
        action: SpecialAction,
        *,
        chosen: Member | None,
        prior: int | None = None,
        payment: tuple[SpecialAction, Cost] | None = None,
    ) -> Transfer:
        """CR 116.2g. Supply this player's chosen card and uses this game.

        Deck eligibility alone never supplies the choice. A payment witnesses
        the quoted cost only for the exact proposal that consumed it.
        """
        if not isinstance(action, SpecialAction):
            raise ValueError('Only a Companion special action can use this permission')
        self._check(graph, action)
        actor = _identity(action.actor)
        own_main = conjunction((action.main_phase, compare_values('eq', _identity(action.turn_player), actor)))
        priority = compare_values('eq', _identity(action.priority_player), actor)
        permitted = conjunction(
            (
                self._owned(action.actor, chosen),
                compare_values('eq', action.origin, 'outside'),
                sorcery_timing(priority, own_main, action.empty_stack),
                under_limit(prior, 1),
            )
        )
        paid = None if payment is None else payment[0] is action and payment[1] == self.cost
        moved = conjunction((permitted, paid))
        hand = replace(chosen, zone='hand') if chosen and moved else None
        return Transfer(self, action, permitted, paid, moved, hand)

    def _check(self, graph: CompiledGraph, action: SpecialAction | None = None) -> None:
        if not any(route.edge is self.edge for route in bound(graph, action)):
            raise ValueError('Companion needs this graph and the exact outside holder')

    def _owned(self, actor: str, card: Member | None) -> bool | None:
        if card is None:
            return None
        return conjunction(
            (
                card.kind == 'object' and not card.token,
                compare_values('eq', _identity(card.owner), _identity(actor)),
                compare_values('eq', card.identity, self.edge.object_id),
                compare_values('eq', card.position, self.edge.position),
                compare_values('eq', card.zone, 'outside'),
            )
        )

    def reveal(
        self, graph: CompiledGraph, actor: str, outside: Member, deck: CandidatePool | None, *, prior: int | None = None
    ) -> bool | None:
        """CR 103.2b. Count this player's pregame reveals, independently of in-game uses.

        Supply the complete starting roster as graph positions in library and command.
        Sideboard members are optional. A known violation can settle an incomplete pool.
        """
        self._check(graph)
        check = self.edge.starting_deck
        assert check is not None
        checks = [self._owned(actor, outside), under_limit(prior, 1)]
        if deck is None or deck.complete is not True:
            checks.append(None)
        if deck:
            for member in deck.members:
                if member.zone in ('library', 'command') and member.position == self.edge.position:
                    return False
                checks.append(_member(graph, member, actor, check))
        return conjunction(checks)


def bound(graph: CompiledGraph, action: SpecialAction | None = None) -> Iterator[Companion]:
    """Look up the same cited rule from the source or its proposed outside card."""
    for edge in graph.abilities:
        if (
            edge.keyword_rule == edge.property_name == 'companion'
            and edge.starting_deck is not None
            and not (edge.holder or edge.command_source or edge.granted_by)
            and (action is None or action.subject == edge.object_id)
        ):
            yield Companion(edge)
