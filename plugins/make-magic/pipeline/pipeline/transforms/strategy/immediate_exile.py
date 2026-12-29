"""A resolving spell offers the card it just found. CR 406.3, 608.2g, 701.23 and 709.3."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy import ability_participants as p
from pipeline.transforms.strategy import provision_regulation as terms
from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction
from pipeline.transforms.strategy.cel_program import compile_scoped
from pipeline.transforms.strategy.compiler_diagnostics import RuleViolation
from pipeline.transforms.strategy.corpus_rules import _printed
from pipeline.transforms.strategy.event_evidence import Ability as Edge
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.source_citations import citation_body

if TYPE_CHECKING:
    from pipeline.transforms.strategy.ability_contract import Ability
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.immediate_cast import Result
    from pipeline.transforms.strategy.regulations import Decision
    from pipeline.transforms.strategy.replacement_rules import ReplacementOutcome


def binding_of(result: object) -> terms.ExiledCard | None:
    """Keep permission on the admitted regulation."""
    if isinstance(result, ev.ProvisionResult) and isinstance(result.provision, terms.CastRule):
        offer = result.provision.consequence
        if isinstance(offer, terms.AllowImmediate) and isinstance(offer.binding, terms.ExiledCard):
            return offer.binding
    return None


def _after(effect: ev.Effect, name: str) -> bool:
    return (
        len(effect.after) == 1
        and effect.after[0].origin == name
        and effect.after[0].role in (None, 'action')
        and not effect.after[0].via
    )


def _you(subject: object) -> bool:
    if isinstance(subject, p.Player):
        return subject.player == 'you' and not subject.guards
    return isinstance(subject, p.Ref) and subject.origin == 'you' and not subject.via and not subject.role


def _single_search(ability: Ability) -> ev.SearchResult | None:
    """Do not infer a link or assign a citation across competing movements or a shared restriction."""
    if ability.conditions or ability.requires:
        return None
    searches = [e for e in ability.effects if isinstance(e, ev.SearchResult)]
    exiles = [e for e in ability.effects if isinstance(e, ev.ObjectResult) and e.event == 'card-exiled']
    return searches[0] if len(searches) == len(exiles) == 1 else None


def require_search(ability: Ability, exile: ev.ObjectResult) -> ev.ObjectResult:
    """A unique card found at resolution exists only if that search succeeded.

    Project the dependency before ordinary scope and receipt checks. Keep
    explicit dependencies and the submitted declaration intact. An earlier
    snapshot alone cannot prove that a selection occurred at resolution.
    """
    ref = exile.subject
    if (
        exile.after
        or not isinstance(ref, p.Ref)
        or ref.role != 'found'
        or ref.via
        or not isinstance(ref.origin, str)
        or not any((b := binding_of(e)) and b.exiled == exile.result_id for e in ability.effects)
    ):
        return exile
    search = _single_search(ability)
    if not search or search.result_id != ref.origin or not search.found or search.found.snapshot != 'resolution':
        return exile
    after = p.Operation[p.Role].model_validate({'from': ref.origin, 'role': 'action', 'via': None})
    return exile.model_copy(update={'after': [after]})


def _offer_citation(rule: terms.CastRule, binding: terms.ExiledCard, quote: str) -> bool:
    """A repeated condition must belong to the grant and have its own executable proof."""
    if quote == 'If this spell was bargained':
        return binding.payment == 'bargain' and rule.clause.startswith(quote + ', ')
    if not rule.eligibility or not quote.startswith('if ') or not rule.clause.removesuffix('.').endswith(' ' + quote):
        return False
    # This receipt can cite the offered spell, never another controller's
    # permanent or an independent conjunct. Confirm the operand is actually
    # required. CEL owns the comparison and the number.
    program = compile_scoped(rule.eligibility, terms.Casting)
    return (
        quote.startswith(('if its mana value ', 'if the spell has mana value ', "if that spell's mana value "))
        and ' and ' not in quote
        and program.requires_same('actor', 'controller')
        and any(field == 'mana_value' for field, _, _ in program.mandatory)
    )


def _cited(effect: ev.Effect, binding: terms.ExiledCard, source: str) -> bool:
    """Require complete, unique spans on this operation. Preserve the submitted citations."""
    seen = set()
    for citation in effect.conditions:
        quote = citation_body(citation, source)
        if citation not in source or not quote or quote in seen or source.count(quote) != 1:
            return False
        seen.add(quote)
        before, _, after = source.partition(quote)
        if (before and not before.endswith(' ')) or (after and after[0] not in ',.'):
            return False
        if isinstance(effect, ev.ProvisionResult) and isinstance(effect.provision, terms.CastRule):
            if not _offer_citation(effect.provision, binding, quote):
                return False
        elif isinstance(effect, ev.ObjectResult) and effect.event == 'card-exiled':
            if not binding.face_down or quote != 'exile it face down':
                return False
        elif isinstance(effect, ev.ObjectResult) and effect.event == 'card-moved-from-exile':
            if not before.endswith('into your hand ') or quote not in (
                "if it wasn't cast this way",
                'if it was not cast this way',
            ):
                return False
        else:
            return False
    return True


def validate(binding: terms.ExiledCard, ability: Ability, index: int, *, source: str = '') -> None:
    """Require a single earlier selection, its own exile and a distinct later fallback."""
    offer = ability.effects[index]
    if any(
        i != index
        and (other := binding_of(e))
        and (other.exiled == binding.exiled or (binding.fallback and other.fallback == binding.fallback))
        for i, e in enumerate(ability.effects)
    ):
        raise ValueError('A fallback cannot account for two independent offers')
    earlier = [(i, e) for i, e in enumerate(ability.effects[:index]) if e.result_id == binding.exiled]
    if (
        binding_of(offer) != binding
        or ability.kind != 'spell'
        or not _after(offer, binding.exiled)
        or len(earlier) != 1
        or not isinstance(exile := earlier[0][1], ev.ObjectResult)
        or exile.event != 'card-exiled'
        or not isinstance(exile.subject, p.Ref)
        or not isinstance(exile.subject.origin, str)
        or exile.subject.role != 'found'
        or exile.subject.via
        or not _after(exile, exile.subject.origin)
    ):
        evidence = [(i, getattr(row, 'subject', None), [ref.origin for ref in row.after]) for i, row in earlier]
        raise RuleViolation(
            'Offer the earlier exile of the found card on this spell',
            code='offer-exile',
            expected=(
                'The exile selects the search result with role found. Require that action in after '
                'unless one unique search supplies the card at resolution. The offer requires the exile in after.'
            ),
            observed=(
                f'exile={binding.exiled!r}, offer after={[ref.origin for ref in offer.after]!r}, '
                f'earlier matching results={evidence!r}'
            ),
        )
    before = earlier[0][0]
    selections = [e for e in ability.effects[:before] if e.result_id == exile.subject.origin]
    if (
        len(selections) != 1
        or not isinstance(search := selections[0], ev.SearchResult)
        or not search.found
        or not _you(search.subject)
        or not _you(search.library_owner)
        or search.found.zone != 'library'
        or search.found.destination != 'exile'
        or search.found.token is True
        or search.maximum != 1
        or search.after
    ):
        raise ValueError('Select one card from your library for this exile')
    moves: list[ev.Effect] = [search, exile]
    if binding.fallback:
        later = [e for e in ability.effects[index + 1 :] if e.result_id == binding.fallback]
        if (
            len(later) != 1
            or not isinstance(hand := later[0], ev.ObjectResult)
            or hand.event != 'card-moved-from-exile'
            or not isinstance(hand.subject, p.Ref)
            or hand.subject.origin != binding.exiled
            or hand.subject.role not in (None, 'subject')
            or hand.subject.via
            or not _after(hand, binding.exiled)
        ):
            raise ValueError('The fallback needs the very same exiled card')
        moves.append(hand)
    route = [*moves, offer]
    if any(m.optional is not False for m in moves) or any(
        m.mode != offer.mode
        or (m.line or ability.line) != (offer.line or ability.line)
        or m.payment
        or m.guards
        or m.check
        or m.requires
        for m in route
    ):
        raise ValueError('Use mandatory movements on the same route as the offer')
    if any(m.conditions for m in route):
        body = _printed(source).partition('"')[0]
        if _single_search(ability) is not search or not all(_cited(m, binding, body) for m in route):
            raise ValueError('Each citation needs an unambiguous executable check on its own result')


def movement(ability: Ability, index: int, *, source: str = '') -> bool:
    """Only a typed offer assigns a destination to the otherwise unspecified fallback."""
    result = ability.effects[index]
    if not result.result_id or not isinstance(result, (ev.ObjectResult, ev.SearchResult)):
        return False
    for i, effect in enumerate(ability.effects):
        binding = binding_of(effect)
        if not binding:
            continue
        if result.result_id in (binding.exiled, binding.fallback) or (
            isinstance(result, ev.SearchResult)
            and any(
                isinstance(e, ev.ObjectResult)
                and e.result_id == binding.exiled
                and isinstance(e.subject, p.Ref)
                and e.subject.origin == result.result_id
                for e in ability.effects
            )
        ):
            validate(binding, ability, i, source=source)
            return True
    return False


def gated(edge: Edge) -> bool:
    """An ordinary selection cannot establish either successful movement."""
    if not edge.declaration or not edge.output or edge.output.event not in ('card-exiled', 'card-moved-from-exile'):
        return False
    result = edge.printed_result
    return bool(
        result
        and result.result_id
        and any((b := binding_of(e)) and result.result_id in (b.exiled, b.fallback) for e in edge.declaration.effects)
    )


def bound_move(graph: CompiledGraph, edge: Edge, pending: Observation) -> bool | None:
    """Bind a movement to the exact cast and exile, including on projected graphs."""
    status, card = graph._movements.get(edge.key, (None, None))
    if status is not True:
        return status
    if not card:
        return None
    return conjunction(
        compare_values('eq', pending.facts.get(key), value, strict=True) for key, value in card.facts.items()
    )


@dataclass(frozen=True, slots=True)
class ExiledProposal:
    """Supply both the selected card and the occurrence it still occupies in exile.

    The window identifies the resolving spell's cast. A later cast of the
    same printed card cannot borrow that spell's additional payment.
    """

    window: str
    found: Member | None
    nonempty: bool | None
    exiled: ReplacementOutcome | None
    card: Member | None
    occurrence: str | None
    viewer: str | None
    spell: Observation | None = None
    bargained: bool | None = None
    payments: tuple[Observation, ...] = ()
    modifiers: tuple[Edge, ...] = ()


def _route(graph: CompiledGraph, decision: Decision) -> tuple[terms.ExiledCard, Edge | None, Edge | None]:
    """Resolve through surviving suppliers, even when the original declaration is intact."""
    from pipeline.transforms.strategy.regulations import Cast

    grant = decision.regulation
    binding = binding_of(grant.edge.printed_result)
    if not binding or not isinstance(decision.action, Cast):
        raise ValueError('Expected the immediate offer of a named card')
    grant.bind(graph, decision.action, decision.source)
    moves = graph.dependency_roles(grant.edge).get('after', ())
    if (
        len(moves) != 1
        or (move := moves[0]) is None
        or move.action_id != grant.edge.action_id
        or move.source_id != grant.edge.source_id
        or move.declaration is not grant.edge.declaration
    ):
        return binding, None, None
    roles = graph.dependency_roles(move)
    subjects = roles.get('subject', ())
    required = roles.get('after', ())
    if (
        len(subjects) != 1
        or len(required) != 1
        or (search := subjects[0]) is None
        or search is not required[0]
        or search.action_id != move.action_id
        or search.source_id != move.source_id
        or search.declaration is not move.declaration
        or not isinstance(search.printed_result, ev.SearchResult)
    ):
        return binding, None, None
    return binding, search, move


def search(graph: CompiledGraph, decision: Decision, found: Member | None, *, nonempty: bool | None) -> bool | None:
    """Test the choice, including an empty search. Searching and shuffling need no find."""
    _, edge, _ = _route(graph, decision)
    if not edge or not edge.output:
        return None
    if found is None:
        # Only searches for an unrestricted card must find one if available.
        return True if edge.output.fragment or edge.output.guards else compare_values('eq', nonempty, False)
    pos = found.position
    if pos is not None and (type(pos) is not int or not 0 <= pos < len(graph._cards)):
        return False
    if found.kind != 'object' or pos == edge.position or found.identity == edge.object_id:
        return False
    identity = found.identity
    if identity is None or pos is None:
        return None
    snapshot = {identity: graph._cards[pos]}
    facts = {'object': identity, 'actor': 'you', 'object_owner': 'you', 'origin': found.zone, 'token': found.token}
    pending = Observation('search-library', facts, snapshot, snapshot)
    valid, _ = graph.bind_pending(edge, pending)
    return conjunction(
        (
            valid,
            decision.source.active,
            compare_values('eq', nonempty, True),
            compare_values('eq', found.owner, decision.source.controller),
            compare_values('eq', found.token, False),
            compare_values('eq', found.zone, 'library'),
        )
    )


def _bind(
    graph: CompiledGraph, edge: Edge, card: Member | None, status: bool | None, private: bool, facts: dict
) -> CompiledGraph:
    """Like meld, scope the selected participant to one immutable query graph."""
    selected = replace(card, resolution={} if private else None, facts=dict(facts)) if card and status is True else None
    return replace(graph, _movements={**graph._movements, edge.key: (status, selected)})


def exile(
    graph: CompiledGraph,
    decision: Decision,
    found: Member | None,
    *,
    nonempty: bool | None,
    window: str,
    occurrence: str | None,
    modifiers: tuple[Edge, ...] = (),
) -> ReplacementOutcome | None:
    """Resolve one proposed move. Only the surviving Event can supply a later use."""
    binding, _, edge = _route(graph, decision)
    if not edge or not found or search(graph, decision, found, nonempty=nonempty) is not True:
        return None
    if not isinstance(window, str) or not window.strip() or not isinstance(occurrence, str) or not occurrence.strip():
        return None
    facts = {
        'object': found.identity,
        'searcher': found.owner,
        'actor': 'you',
        'object_owner': 'you',
        'origin': 'library',
        'destination': 'exile',
        'token': False,
        'cast_id': window,
        'occurrence': occurrence,
        'face_down': binding.face_down,
        'position': found.position,
    }
    pending = Observation('card-exiled', facts, {})
    return _bind(graph, edge, found, True, binding.face_down, facts).replace_pending(edge, pending, modifiers)


def _moved(graph: CompiledGraph, decision: Decision, proposal: ExiledProposal) -> bool | None:
    """Replay the exact move to reject stale, redirected or substituted receipts."""
    seen = proposal.exiled
    found, card = proposal.found, proposal.card
    if not found or not card or not seen:
        return False if proposal.nonempty is False else None
    expected = exile(
        graph,
        decision,
        found,
        nonempty=proposal.nonempty,
        window=proposal.window,
        occurrence=proposal.occurrence,
        modifiers=proposal.modifiers,
    )
    if expected is None:
        return conjunction((search(graph, decision, found, nonempty=proposal.nonempty), None))
    if not seen.observed:
        return None if seen.status == 'unknown' else False
    return conjunction(
        (
            expected.producer is seen.producer,
            expected == seen,
            type(seen.observed.facts.get('face_down')) is bool,
            type(seen.observed.facts.get('position')) is int,
            seen.observed.completed is True,
            seen.observed.event == 'card-exiled',
            seen.observed.facts.get('destination') == 'exile',
            card.kind == 'object',
            compare_values('eq', card.identity, found.identity),
            compare_values('eq', card.position, found.position, strict=True),
            compare_values('eq', card.owner, found.owner),
            compare_values('eq', card.zone, 'exile'),
            compare_values('eq', card.token, False),
        )
    )


def _paid(graph: CompiledGraph, decision: Decision, proposal: ExiledProposal) -> bool | None:
    """The printed keyword is a separate Ability on the same holder and casting face."""
    from pipeline.transforms.strategy import bargain_rules

    grant = decision.regulation.edge
    spell = proposal.spell
    if proposal.bargained is False:
        return False
    candidates = [
        e
        for e in graph.abilities
        if e.position == grant.position
        and e.object_id == grant.object_id
        and e.keyword_rule == 'bargain'
        and e.output
        and e.output.event == 'spell-cast'
    ]
    if len(candidates) != 1 or not spell:
        return None
    # The total can supply omitted identities. Use the graph's checked binding
    # so contradictory facts cannot override a receipt or leak across casts.
    cast = candidates[0]
    valid, bound = graph.bind_pending(cast, spell)
    if valid is not True:
        return valid
    paid = bargain_rules.paid(
        graph,
        cast,
        bound,
        elected=proposal.bargained,
        payments=proposal.payments,
        modifiers=proposal.modifiers,
    )
    return conjunction(
        (
            paid,
            compare_values('eq', bound.facts.get('cast_id'), proposal.window),
            compare_values('eq', bound.facts.get('caster'), decision.source.controller),
        )
    )


def _face(graph: CompiledGraph, decision: Decision, card: Member | None) -> bool | None:
    """The graph already projects the selected face. A combined Fuse spell needs hand."""
    from pipeline.transforms.strategy.regulations import Cast

    action = decision.action
    if not card or card.position is None or not isinstance(action, Cast):
        return None
    pos = card.position
    if type(pos) is not int or not 0 <= pos < len(graph._cards):
        return False
    return action.matches_face(graph._cards[pos])


def _same_offer(decision: Decision, proposal: ExiledProposal) -> bool | None:
    from pipeline.transforms.strategy.regulations import Cast

    action = decision.action
    if not isinstance(action, Cast) or not proposal.card:
        return None
    return conjunction(
        (
            decision.source.active,
            decision.source.resolution in (None, proposal.window),
            compare_values('eq', action.subject, proposal.card.identity),
            compare_values('eq', action.actor, decision.source.controller),
            compare_values('eq', action.origin, 'exile'),
            action.origin_player in (None, decision.source.controller),
        )
    )


def qualifies(graph: CompiledGraph, decision: Decision, proposal: ExiledProposal) -> bool | None:
    """Check the chosen spell under the grant's CEL, plus identity, access and price."""
    binding, _, _ = _route(graph, decision)
    return conjunction(
        (
            decision.applicable,
            _same_offer(decision, proposal),
            _moved(graph, decision, proposal),
            _paid(graph, decision, proposal) if binding.payment else True,
            compare_values('eq', proposal.viewer, decision.action.actor) if binding.face_down else True,
            _face(graph, decision, proposal.card),
        )
    )


def _hand(graph: CompiledGraph, decision: Decision) -> Edge | None:
    binding, _, move = _route(graph, decision)
    if not move or not binding.fallback:
        return None
    return next(
        (
            e
            for e in graph.abilities
            if e.source_id == move.source_id
            and e.action_id == move.action_id
            and e.printed_result
            and e.printed_result.result_id == binding.fallback
            and e.from_results == e.after == (move.branch,)
        ),
        None,
    )


def _resolve(
    graph: CompiledGraph, decision: Decision, proposal: ExiledProposal, cast_result: Result
) -> tuple[CompiledGraph, Observation | None]:
    """Keep the hand listener and receipt on the same surviving movement."""
    binding, _, move = _route(graph, decision)
    if not move:
        return graph, None
    moved = _moved(graph, decision, proposal)
    observed = proposal.exiled.observed if proposal.exiled else None
    facts = observed.facts if observed else {}
    graph = _bind(graph, move, proposal.found, moved, binding.face_down, facts)
    hand = _hand(graph, decision)
    if not hand:
        return graph, None
    offer = cast_result.opportunity
    status = conjunction(
        (
            moved,
            _same_offer(decision, proposal),
            cast_result.member is proposal,
            offer.decision is decision,
            offer.active,
            offer.window == proposal.window,
            offer.trigger is None,
            cast_result.cast is None,
            cast_result.no_cast,
        )
    )
    hand_facts = {
        key: facts[key]
        for key in ('object', 'actor', 'searcher', 'object_owner', 'token', 'cast_id', 'occurrence')
        if key in facts
    }
    hand_facts.update(origin='exile', destination='hand')
    # The pending resolver needs the selected card, but traversal may only
    # see the selection if the return survives the supplied modifiers.
    scoped = _bind(graph, hand, proposal.card, status, binding.face_down, hand_facts)
    if status is not True:
        return scoped, None
    pending = Observation('card-moved-from-exile', hand_facts, {})
    outcome = scoped.replace_pending(hand, pending, proposal.modifiers)
    seen = outcome.observed
    if seen and seen.completed and seen.event == pending.event and bound_move(scoped, hand, seen) is True:
        return scoped, seen
    status = None if outcome.status == 'unknown' else False
    return _bind(graph, hand, None, status, binding.face_down, {}), None


def project(graph: CompiledGraph, decision: Decision, proposal: ExiledProposal, cast_result: Result) -> CompiledGraph:
    """Expose the earlier exile even if the decision to cast is unknown or negative."""
    return _resolve(graph, decision, proposal, cast_result)[0]


def fallback(
    graph: CompiledGraph, decision: Decision, proposal: ExiledProposal, cast_result: Result
) -> Observation | None:
    """Do not turn an unknown choice, a foreign decline or a completed cast into a hand move."""
    return _resolve(graph, decision, proposal, cast_result)[1]
