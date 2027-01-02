"""Qualify a declared library selection and carry it to its later uses.

A card in a library belongs to that library's owner. Its controller after
the move need not be that player. Use the graph's object-owner predicate
for the selection and keep the acting player separate.
"""

from dataclasses import replace

from pipeline.transforms.strategy.ability_contract import Selecting
from pipeline.transforms.strategy.ability_events import ObjectResult, RevealResult
from pipeline.transforms.strategy.ability_participants import (
    LibraryCount,
    LibraryOwner,
    LibraryParticipant,
    NamedParticipant,
    Object,
    Ref,
)
from pipeline.transforms.strategy.ability_permissions import cites_look
from pipeline.transforms.strategy.ability_resolution import PlayerLink
from pipeline.transforms.strategy.ability_selection import is_targeting, slot_bounds
from pipeline.transforms.strategy.attachment_rules import unshrouded
from pipeline.transforms.strategy.bindings import Guard
from pipeline.transforms.strategy.card_rules import Endpoint
from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction
from pipeline.transforms.strategy.corpus_rules import _printed
from pipeline.transforms.strategy.event_evidence import Ability, Observation
from pipeline.transforms.strategy.fragments import compile_fragment, object_fragment
from pipeline.transforms.strategy.library_selection import evaluate_library
from pipeline.transforms.strategy.participant_assignments import Member


class LibraryEndpoint(Endpoint):
    """A projected move retains its declaration even outside the group evaluator."""

    selection: LibraryCount

    def position_matches(self, rank: object) -> bool | None:
        """One occurrence cannot establish a prior controller or an earlier stopping card."""
        if rank is None:
            return None
        if type(rank) is not int or rank < 1:
            return False
        if isinstance(self.selection.top, int):
            if rank > self.selection.top:
                return False
        elif rank > 1:
            return None
        return None if isinstance(self.selection.owner, LibraryOwner) else True

    def move_matches(self, move: Observation) -> bool | None:
        """Only a bound selection can identify the controller of a single top card."""
        rank = move.facts.get('library_rank')
        position = self.position_matches(rank)
        owner = self.selection.owner
        if position is not None or rank is None or not isinstance(owner, LibraryOwner) or self.selection.top != 1:
            return position

        proof = move.participants
        if not proof:
            return None
        edge = proof.edge
        if (
            edge.output is not self
            or move.producer_key not in (None, edge.key)
            or move.action not in (None, edge.source_id)
        ):
            return False
        name = edge.selection_id
        action = edge.declaration
        if not name or not isinstance(action, Selecting) or not edge.player_link or move.action is None:
            return None
        slots = {s.id: s for s in action.targets if s.mode in (None, edge.mode)}
        if proof.pools.keys() - {name} or proof.assignments.keys() - slots.keys():
            return None
        target = slots.get(owner.origin)
        # Other joint constraints require a full action replay, unavailable on a single port.
        if (
            len(slots) != 2
            or not isinstance(target, NamedParticipant)
            or not target.targeting
            or slot_bounds(target) != (1, 1)
            or target.distinct_from
            or target.group_by
            or not isinstance(target.eligible, Object)
            or target.eligible.guards
            or target.eligible.snapshot != 'objects'
            or target.eligible.controller not in (None, 'either')
            or target.eligible.token is not None
        ):
            return None
        selected = proof.assignments.get(name)
        sources = proof.assignments.get(owner.origin)
        if selected is None or sources is None:
            return None
        if len(selected) != 1 or len(sources) != 1:
            return False
        row, source = selected[0], sources[0]
        if not source.identity or not isinstance(source.identity, str):
            return None

        # Recheck the targeted object before the attempted move, regardless of exile success.
        current = (move.resolution or {}).get(source.identity, {})
        local = source.resolution or {}
        if any(current[k] != local[k] for k in current.keys() & local.keys()):
            return False
        current = current | local
        controller = current.get('controller', source.controller)
        qualifies = compile_fragment(object_fragment(target.eligible.fragment))
        legal = conjunction(
            (
                qualifies(move.objects.get(source.identity, {})),
                qualifies(current) if current else None,
                unshrouded(current),
                compare_values('eq', current.get('zone', source.zone), 'battlefield'),
                compare_values('ne', source.identity, row.identity),
            )
        )
        assignments = dict(proof.assignments)
        assignments[owner.origin] = (replace(source, controller=controller),)
        valid, _ = evaluate_library(
            self.selection,
            selected,
            proof.pools.get(name),
            actor=proof.actor,
            assignments=assignments,
            slots={target.id: target},
            results={owner.origin: legal},
            eligible=_library_card,
            card=lambda m: move.objects.get(m.identity or '', {}),
        )
        actor = move.facts.get('actor')
        return conjunction(
            (
                valid,
                compare_values('eq', row.identity, move.facts.get('object')),
                compare_values('eq', row.owner, actor),
                compare_values('eq', move.facts.get('object_controller', actor), actor)
                if self.is_battlefield_entry
                else True,
            )
        )


def _library_card(member: Member) -> bool | None:
    """LibraryParticipant only admits nontoken objects in the library."""
    return conjunction(
        (
            member.kind == 'object',
            compare_values('eq', member.zone, 'library'),
            compare_values('eq', member.token, False, strict=True),
        )
    )


def qualify_ordered(edge: Ability, earlier: list[Ability]) -> Ability:
    """Bind the declared library, using only selectors admitted on this action's route."""
    out = edge.output
    if not out or out.origin != 'library' or not isinstance(edge.declaration, Selecting):
        return edge
    subject = getattr(edge.printed_result, 'subject', None)
    if not isinstance(subject, Ref):
        return edge
    for slot in edge.declaration.targets:
        if slot.id == subject.origin and isinstance(slot, LibraryParticipant):
            count = slot.count
            break
    else:
        return edge
    if subject.via or subject.role not in (None, 'subject') or slot.mode not in (None, edge.mode):
        raise ValueError('Library move requires a direct selection in scope')
    actor = 'you' if count.owner == 'you' else 'either'
    if out.actor not in ('either', actor):
        raise ValueError('Conflicting actor for the library operation')
    if isinstance(count.owner, LibraryOwner):
        supplier = next((s for s in edge.declaration.targets if s.id == count.owner.origin), None)
        if not supplier:
            raise ValueError('Missing library owner selection')
        # A non-targeting choice has an assignment, but no became-target receipt.
        # Never supply one on the strength of a later move.
        selectors = tuple(
            prior.branch
            for prior in earlier
            if prior.selection_id == count.owner.origin
            and prior.action_id == edge.action_id
            and prior.route_index == edge.route_index
            and prior.mode in (None, edge.mode)
            and prior.output
            and prior.output.event == 'became-target'
            and prior.output.origin == 'battlefield'
        )
        if len(selectors) != int(is_targeting(supplier)) or edge.from_results or edge.player_link:
            raise ValueError('Missing or ambiguous prior controller for the library selection')
        if selectors:
            link = PlayerLink(role=count.owner.via, selectors=selectors, moved=True)
            edge = replace(edge, player_link=link, from_results=selectors)
    guards = [*out.guards, Guard(condition='event.object_owner == event.actor')]
    port = LibraryEndpoint.model_validate({**out.model_dump(), 'actor': actor, 'guards': guards, 'selection': count})
    return replace(edge, output=port, selection_id=slot.id)


def _own_exile(edge: Ability) -> bool:
    """Corroborate a declared operation on one's own top cards, never add a new operation."""
    if not edge.output or edge.output.event != 'card-exiled':
        return False
    body = _printed(edge.source_clause or edge.evidence).casefold()
    if '"' in body or body.count('exile ') != 1:
        return False
    # Require the imperative itself. An opponent instructed to exile
    # something from your library is a different actor.
    sentences = body.removesuffix('.').split('. ')
    for i, sentence in enumerate(sentences):
        command = sentence.rpartition(': ')[2]
        if command.startswith(('at ', 'when ', 'whenever ')):
            command = command.partition(', ')[2]
        command = command.removeprefix('you may ')
        if command.startswith('exile the top '):
            return command.endswith((' card of your library', ' cards of your library'))
        if i and command.startswith('exile ') and command.endswith(' of those cards'):
            previous = sentences[i - 1].partition(', ')[0]
            return previous.startswith(('look at the top ', 'reveal the top ')) and previous.endswith(
                ' cards of your library'
            )
    return False


def _library_actor(edge: Ability, earlier: list[Ability]) -> str | None:
    """Keep the declared side only for the selection and its verified same-player move."""
    result = edge.printed_result
    out = edge.output
    if not out:
        return None
    if out.subject == 'deck' and out.origin == 'library':
        # printed_permission checked this selection. A search or an earlier
        # move has its own receipt, never an independent top position.
        if (
            isinstance(result, RevealResult)
            and isinstance(result.subject, Object)
            and (result.from_top or cites_look(result))
        ):
            return result.subject.controller or 'you'
        if _own_exile(edge):
            return 'you'
    if not isinstance(result, ObjectResult) or result.event != 'card-enters-graveyard':
        return None

    move = 'then puts those cards into their graveyard'
    citations = [c.casefold().removesuffix('.') for c in result.conditions]
    if not edge.from_results and move not in citations:
        return None
    body = _printed(edge.source_clause or edge.evidence).casefold().removesuffix('.') + '.'

    def continues(selection: RevealResult) -> bool:
        """Check only the join to this move. A separate look can also say "those cards"."""
        if len(selection.conditions) != 2:
            return False
        stop = selection.conditions[1].casefold().removesuffix('.')
        return f'{stop}, {move}.' in body

    # Only inspect receipts this move actually names. Independent moves can
    # share the action without using any of the revealed cards.
    for prior in earlier:
        if prior.branch not in edge.from_results:
            continue
        reveal = prior.printed_result
        if (
            not isinstance(reveal, RevealResult)
            or not reveal.from_top
            or not prior.output
            or prior.output.actor != 'opponent'
        ):
            continue
        if (
            prior.action_id != edge.action_id
            or prior.output.event != 'card-revealed'
            or prior.output.origin != 'library'
            or out.origin != 'library'
            or edge.from_results != (prior.branch,)
            or not isinstance(result.subject, Ref)
            or result.subject.via
            or result.subject.origin != reveal.result_id
            or not continues(reveal)
        ):
            raise ValueError('A move of the revealed cards needs the same selection')
        if citations != [reveal.conditions[0].casefold().removesuffix('.'), move]:
            raise ValueError('The move must cite the same player and revealed cards')
        return prior.output.actor
    if (
        move in citations
        and edge.declaration
        and any(isinstance(e, RevealResult) and e.from_top and continues(e) for e in edge.declaration.effects)
    ):
        raise ValueError('Missing selection for the revealed cards')
    return None


def qualify_library(edge: Ability, earlier: list[Ability]) -> Ability:
    """Check only typed selections. Resolve a source-bound play against admitted receipts."""
    out = edge.output
    if not out or not edge.printed_result:
        return edge
    ordered = qualify_ordered(edge, earlier)
    if ordered is not edge:
        return ordered
    if actor := _library_actor(edge, earlier):
        if out.actor not in ('either', actor):
            raise ValueError('Conflicting actor for the library operation')
        owner = Guard.equals('object_owner', actor)
        for guard in out.guards:
            # The operation fixes the actor. Keep the original condition for all other tests.
            required = guard.requirements
            for key in ('object_owner', 'owner'):
                if key in required and required[key] != actor:
                    raise ValueError('Conflicting owner for the library selection')
        guards = out.guards if owner in out.guards else [*out.guards, owner]
        return replace(edge, output=type(out).model_validate({**out.model_dump(), 'actor': actor, 'guards': guards}))
    if out.subject != 'deck' or out.origin != 'exile' or out.event not in ('card-played', 'spell-cast'):
        return edge
    if 'cards exiled with this ' not in _printed(edge.evidence).casefold():
        return edge
    # A source-restricted permission cannot use a generic exile pool.
    # Multiple independent exile processes need an explicit reference.
    sources = tuple(b.branch for b in earlier if b.output and b.output.event == 'card-exiled')
    if edge.from_results:
        if not set(edge.from_results).issubset(sources):
            raise ValueError('Permission refers to a different exile')
        return edge
    if len(sources) != 1:
        raise ValueError('Missing or ambiguous exile for a source-bound permission')
    return replace(edge, from_results=sources)
