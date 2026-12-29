"""CR 702.148. A single alternative price changes all cited brackets on one spell."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from pipeline.transforms.strategy import regulations
    from pipeline.transforms.strategy.casting_costs import SelectedCost
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.event_evidence import Ability, AbilityKey, CastPaymentTotal, Observation
    from pipeline.transforms.strategy.participant_assignments import CandidatePool, Member

EVENTS: dict[str, str] = {}
TERMS = {'Cleave': ('property:cleave',)}
KEYWORDS = {
    'Cleave': (
        'Cite the full price, e.g. Cleave {2}{U}. Declare the ordinary spell once. For a search, quote '
        'each bracket including delimiters in conditions on its result. Put the removable filter on '
        'found.fragment. Reuse the named found role for a bracketed reveal and a separate hand move.'
    )
}


def resolve(term: str, clause: str, line: int) -> dict:
    """The printed price is an alternative base, never a second cast or an additional payment."""
    from pipeline.transforms.strategy.corpus_properties import _property
    from pipeline.transforms.strategy.corpus_spells import _price

    label, _, price = clause.partition(' ')
    if term != 'Cleave' or label.casefold() != 'cleave':
        raise ValueError('Cite Cleave and its complete mana price')
    return dict(_property(line, term), cost=_price(term, ' ' + price))


def _linked(edge: Ability, abilities: Sequence[Ability]) -> tuple[Ability, Ability, Ability] | None:
    """Bind one quality and a whole reveal to the same named search. Leave independent effects alone."""
    from pipeline.transforms.strategy import ability_contract as ac
    from pipeline.transforms.strategy import ability_events as ev
    from pipeline.transforms.strategy.ability_participants import Ref, is_unguarded_you

    spells = [
        e
        for e in abilities
        if isinstance(e.declaration, ac.SpellAbility)
        and e.object_id == edge.object_id
        and e.oracle_id == edge.oracle_id
        and not e.granted_by
    ]
    searches = [e for e in spells if isinstance(e.printed_result, ev.SearchResult)]
    if len(searches) != 1:
        return None
    search = searches[0]
    result = search.printed_result
    if not isinstance(result, ev.SearchResult) or not (
        result.result_id
        and result.found
        and result.found.fragment.strip()
        and result.maximum == 1
        and result.found.snapshot == 'resolution'
        and result.found.zone == 'library'
        and result.found.token is False
        and result.found.destination in (None, 'hand')
        and is_unguarded_you(result.subject)
        and is_unguarded_you(result.library_owner)
    ):
        return None
    uses = [e for e in spells if e.declaration is search.declaration and e.from_results == (search.branch,)]
    if len(uses) != 2:
        return None
    reveal, move = uses
    shown = reveal.printed_result
    if not (
        isinstance(shown, ev.RevealResult)
        and not shown.from_top
        and isinstance(shown.subject, Ref)
        and shown.subject.role == 'found'
        and shown.subject.origin == result.result_id
        and isinstance(move.printed_result, ev.ObjectResult)
        and move.printed_result.event == 'card-put-into-hand'
        and move.printed_result.subject == shown.subject
    ):
        return None
    for e in (search, reveal, move):
        if e.optional is not False or e.mode or e.after or e.requires or e.targets or e.action_id != search.action_id:
            return None
    return search, reveal, move


def qualify(edge: Ability, abilities: Sequence[Ability], lines: list[str]) -> tuple[AbilityKey, ...]:
    """Bind each printed bracket once. Its prose cannot change later eligibility (CR 702.148b)."""
    import re

    linked = _linked(edge, abilities)
    if not linked or edge.occurrence != 1:
        return ()
    search, reveal, move = linked
    if move.conditions or len(search.conditions) > 1 or len(reveal.conditions) > 1:
        return ()
    face = lines[edge.line - 1].rpartition(' | ')[0]
    spans = []
    for n, text in enumerate(lines, 1):
        label, _, body = text.rpartition(' | ')
        if label != face or '//' in lines[min(n, edge.line) - 1 : max(n, edge.line)]:
            continue
        brackets = re.findall(r'\[[^\[\]]+\]', body)
        if body.count('[') != len(brackets) or body.count(']') != len(brackets):
            return ()
        spans.extend((n, bracket) for bracket in brackets)
    if spans != [(e.line, citation) for e in (search, reveal) for citation in e.conditions]:
        return ()
    return tuple(e.key for e in (search, reveal) if e.conditions)


@dataclass(frozen=True, slots=True)
class Cleave:
    """One cited regulation. Lookup keeps both readings available without choosing either."""

    edge: Ability
    search: Ability
    reveal: Ability
    move: Ability
    mana: str | None
    verb: Literal['regulate'] = 'regulate'
    operation: Literal['cast'] = 'cast'

    def price(self, *, elected: bool, increase: int = 0, reduction: int = 0, waived: bool = False) -> SelectedCost:
        """Apply generic adjustments to the selected base. Preserve any further mandatory costs."""
        from pipeline.transforms.strategy.ability_costs import Cost
        from pipeline.transforms.strategy.casting_costs import SelectedCost
        from pipeline.transforms.strategy.provision_prices import reduce_price

        if type(elected) is not bool or type(waived) is not bool or (elected and waived):
            raise ValueError('Choose a single alternative cost')
        if type(increase) is not int or increase < 0:
            raise ValueError('Expected a nonnegative generic increase')
        mana = self.edge.cost.mana if elected and self.edge.cost else self.mana
        if waived:
            mana = '{0}'
        if mana and (increase or reduction):
            cost = Cost(mana=f'{{{increase}}}' + mana, events=(), loyalty=None, crew_power=None, additional=None)
            adjusted = reduce_price(cost, reduction)
            mana = adjusted.mana if adjusted else None
        if self.search.casting:
            return self.search.casting.select(mana)
        return SelectedCost(base_mana=mana, modes=(), additional=())

    def check(
        self,
        graph: CompiledGraph,
        action: regulations.Cast,
        *,
        identity: str,
        elected: bool | None,
        payment: tuple[SelectedCost, CastPaymentTotal] | None,
        ordinary: bool | None,
        controller: str | None,
        selected: tuple[Member, ...],
        revealed: tuple[str, ...],
        moved: tuple[str, ...],
        pool: CandidatePool | None = None,
        extras: Sequence[Observation] = (),
        waived: bool = False,
        increase: int = 0,
        reduction: int = 0,
        timing: bool | None = True,
        decisions: Sequence[regulations.Decision] = (),
        bans: Sequence[regulations.BanEvidence] = (),
    ) -> bool | None:
        """Check supplied appearances on resolution, including an explicit empty find.

        The resolving controller supplies the library. The caster supplies the
        payment. Exact payment terms and identity are separate from the amount.
        """
        from pipeline.transforms.strategy import regulations
        from pipeline.transforms.strategy.ability_events import SearchResult
        from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction, covers, if_possible
        from pipeline.transforms.strategy.combat_events import _identity
        from pipeline.transforms.strategy.event_evidence import Observation
        from pipeline.transforms.strategy.library_selection import _consistent, _identities
        from pipeline.transforms.strategy.participant_assignments import _eligible
        from pipeline.transforms.strategy.replacement_rules import payment_permission

        if action.subject != self.edge.object_id or (elected and waived):
            return False
        if (
            elected is None
            or not _identity(identity)
            or any(not _identity(player) or player == 'you' for player in (action.actor, controller))
        ):
            return None
        if not any(
            r.edge is self.edge
            and r.search is self.search
            and r.reveal is self.reveal
            and r.move is self.move
            and r.mana == self.mana
            for r in bound(graph, action)
        ):
            return None
        result = self.search.printed_result
        if not isinstance(result, SearchResult) or not result.found:
            return None
        price = self.price(elected=elected, increase=increase, reduction=reduction, waived=waived)
        tests = [
            True if action.origin else None,
            compare_values('eq', action.mana_value, graph._cards[self.edge.position].get('cmc')),
            compare_values('eq', action.permanent_spell, False),
            len(selected) <= 1,
        ]
        if action.origin == 'hand':
            tests.append(compare_values('eq', _identity(action.origin_player), action.actor))
        spent = None
        if payment is None:
            tests.append(None)
        else:
            paid, total = payment
            matches = total.matches(spell=self.edge.object_id, cast_id=identity, caster=action.actor)
            if matches:
                spent = total.mana_spent
            tests.extend((paid == price, matches, compare_values('eq', spent, price.total_mana)))
        tests.append(
            regulations.resolve(graph, action, decisions, ordinary=ordinary, timing=timing, bans=bans, mana_spent=spent)
        )
        # A mana receipt cannot establish that a separate cost was paid.
        if price.additional or extras:
            components = {e.key for e in graph.payment_components if e.payment_id == self.search.payment_id}
            if components - {p.producer_key for p in extras}:
                tests.append(None)
            for p in extras:
                tests.append(compare_values('eq', p.facts.get('cast_id'), identity))
                tests.append(compare_values('eq', p.facts.get('caster'), action.actor))
            pending = Observation(
                'spell-cast', {'object': action.subject, 'cast_id': identity, 'caster': action.actor}, {}
            )
            tests.append(payment_permission(graph, self.search, pending, graph.modifiers, extras)[0])

        # CR 701.23b,d,e. Remove only what the same election covers.
        unrestricted = elected and self.search.key in self.edge.bracketed
        omit_reveal = elected and self.reveal.key in self.edge.bracketed
        found = result.found.model_copy(
            update={'controller': None, 'fragment': '' if unrestricted else result.found.fragment}
        )
        ids = tuple(m.identity for m in selected)
        for member in selected:
            # The printed selector sees a relative side. Establish actual ownership first.
            owned = compare_values('eq', member.owner, controller)
            tests.append(owned)
            candidate = replace(member, owner='you') if owned else member
            tests.append(_eligible(graph, self.search, found, candidate, {}, 'you', None))
        if pool:
            tests.extend((_identities(pool.members), _consistent(selected, pool.members)))
            for candidate in pool.members:
                if candidate.identity in ids and candidate.resolution and selected[0].resolution:
                    snapshot = selected[0].resolution
                    tests.append(
                        all(
                            snapshot[k] == candidate.resolution[k]
                            for k in snapshot.keys() & candidate.resolution.keys()
                        )
                    )
            if pool.complete:
                tests.append(covers((m.identity for m in pool.members), ids))
        if unrestricted and not selected:
            tests.append(if_possible(0, 1, len(pool.members) if pool else 0, complete=bool(pool and pool.complete)))
        if None not in ids:
            tests.extend((moved == ids, revealed == (() if omit_reveal else ids)))
        return conjunction(tests)


def bound(graph: CompiledGraph, action: regulations.Cast | None = None) -> Iterator[Cleave]:
    """Discover the same source by holder or proposal, with one native spell."""
    for edge in graph.abilities:
        if edge.property_name != 'cleave' or edge.keyword_rule != 'cleave' or not edge.payment_id:
            continue
        if edge.holder or edge.granted_by or edge.command_source or (action and action.subject != edge.object_id):
            continue
        if not any(e.object_id == edge.object_id and p.event == 'spell-cast' for e, p in graph.native):
            continue
        links = _linked(edge, graph.abilities)
        if not links or not edge.bracketed:
            continue
        search, reveal, _ = links
        if edge.bracketed != tuple(e.key for e in (search, reveal) if e.key in edge.bracketed):
            continue
        yield Cleave(edge, *links, graph._cards[edge.position].get('mana_cost'))
