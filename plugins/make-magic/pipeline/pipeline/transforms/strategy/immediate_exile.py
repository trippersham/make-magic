"""A resolving spell offers the card it just found. CR 406.3, 608.2g, 701.23 and 709.3."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy import ability_participants as p
from pipeline.transforms.strategy import provision_regulation as terms
from pipeline.transforms.strategy.bindings import Guard
from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction
from pipeline.transforms.strategy.cel_program import compile_scoped
from pipeline.transforms.strategy.compiler_diagnostics import RuleViolation
from pipeline.transforms.strategy.corpus_rules import _printed
from pipeline.transforms.strategy.event_evidence import Ability as Edge
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.provision_regulation import BINDING_POINTER
from pipeline.transforms.strategy.source_citations import citation_body

if TYPE_CHECKING:
    from pipeline.transforms.strategy.ability_contract import Ability
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.immediate_cast import Result
    from pipeline.transforms.strategy.regulations import Decision
    from pipeline.transforms.strategy.replacement_rules import ReplacementOutcome


def binding_of(result: object) -> terms.ExiledCard | None:
    """Keep permission on the admitted regulation."""
    if isinstance(result, ev.RuleResult) and isinstance(result.rule, terms.CastRule):
        offer = result.rule.disposition
        if isinstance(offer, terms.AllowImmediate) and isinstance(offer.binding, terms.ExiledCard):
            return offer.binding
    return None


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
    return exile.with_success(ref.origin)


def _offer_citation(rule: terms.CastRule, binding: terms.ExiledCard, quote: str) -> bool:
    """A repeated condition must belong to the grant and have its own executable proof."""
    payment = 'If this spell was bargained'
    bargained = binding.payment == 'bargain' and rule.clause.startswith(payment + ', ')
    if quote == payment:
        return bargained
    # A citation can include the command of the already bound grant. Apply
    # exactly the same operand checks as for its trailing condition alone.
    clause = rule.clause.removesuffix('.')
    if CANONICAL and bargained and quote == clause.removeprefix(payment + ', '):
        _, boundary, restriction = quote.partition(' if ')
        if not boundary:
            return False
        quote = 'if ' + restriction
    if not rule.eligibility or not quote.startswith('if ') or not clause.endswith(' ' + quote):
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


def _hand_condition(quote: str) -> str:
    """A validated return instruction and its trailing condition cite one dependency."""
    command, boundary, condition = quote.removesuffix('.').rpartition(' if ')
    return 'if ' + condition if boundary and '.' not in command else quote.removesuffix('.')


def _cited(effect: ev.Effect, binding: terms.ExiledCard, source: str, citation: str, seen: set[str]) -> bool:
    """Require complete, unique spans on this operation. Preserve the submitted citations."""
    quote = citation_body(citation, source)
    if citation not in source or not quote or source.count(quote) != 1:
        return False
    before, _, after = source.partition(quote)
    if (before and not before.endswith(' ')) or (after and after[0] not in ',.'):
        return False
    if CANONICAL and isinstance(effect, ev.ObjectResult) and effect.event == 'card-moved-from-exile':
        condition = _hand_condition(quote)
        if condition != quote:
            if (before and not before.endswith('. ')) or source.count(condition) != 1:
                return False
            before += quote.removesuffix(condition)
            quote = condition
    if quote in seen:
        return False
    seen.add(quote)
    if isinstance(effect, ev.RuleResult) and isinstance(effect.rule, terms.CastRule):
        return _offer_citation(effect.rule, binding, quote)
    if isinstance(effect, ev.ObjectResult) and effect.event == 'card-exiled':
        return binding.face_down and quote == 'exile it face down'
    if isinstance(effect, ev.ObjectResult) and effect.event == 'card-moved-from-exile':
        return before.endswith('into your hand ') and quote in (
            "if it wasn't cast this way",
            'if it was not cast this way',
        )
    return False


def _hand_guard(guard: p.Guard) -> Guard:
    """The destination comes from the movement. No fragment reads a card snapshot."""
    return Guard.equals('destination', 'hand', snapshot=guard.snapshot if CANONICAL else 'objects')


def project_movement(result: ev.Effect, evidence: dict) -> tuple[ev.Effect, dict]:
    """Project only a bound fallback's exact destination onto its hand endpoint.

    The declaration retains every guard. The scoped movement receipt also
    requires destination, so a missing fact stays unknown in bound_move.
    """
    if isinstance(result, ev.ObjectResult) and result.event == 'card-moved-from-exile':
        # Only this verified movement contributes the normalized condition.
        # Preserve the full submitted span on the original declaration.
        if CANONICAL and result.conditions:
            evidence = dict(evidence, conditions=[_hand_condition(c) for c in result.conditions])
        if result.guards and all(g.as_guard().same_constraints(_hand_guard(g)) for g in result.guards):
            result = result.model_copy(update={'guards': []})
    return result, evidence


_OFFER = 'Offer the earlier exile of the found card on this spell'
_SEARCH = 'Select one card from your library for this exile'
_HAND = 'The fallback needs the very same exiled card'
_ROUTE = 'Use mandatory movements on the same route as the offer'
_CITATION = 'Each citation needs an unambiguous executable check on its own result'


class MovementViolations(ValueError):
    """One rejected route can have several independently repairable operands."""

    def __init__(self, failures: list[tuple[int, RuleViolation]]) -> None:
        # Keep the first failed rule as the supplier's legacy gap reason.
        first = failures[0][1]
        super().__init__(_ROUTE if first.code == 'movement-guard' else str(first))
        self.failures = sorted(failures, key=lambda item: item[0])


def _issue(reason: str, suffix: str, expected: str, observed: object) -> RuleViolation:
    return RuleViolation(
        reason,
        code='offer-exile' if reason == _OFFER else 'invalid-effect',
        suffix=suffix,
        expected=expected,
        observed=f'{suffix}={observed!r}',
    )


def _after(effect: ev.Effect, name: str, reason: str) -> Iterator[RuleViolation]:
    """Each movement depends on exactly one earlier operation, never a selected participant."""
    if CANONICAL:
        if not effect.after or effect.after[0].origin != name:
            yield _issue(
                reason,
                effect.requirement_path('after'),
                f'Require successful result {name!r} on this action.',
                effect.after[0].origin if effect.after else None,
            )
        return
    if not effect.after:
        if isinstance(effect, ev.ObjectResult) and effect.event == 'card-exiled':
            # With no authored dependency the existing offer diagnostic names
            # the exile itself and explains when a found card can imply success.
            yield RuleViolation(
                reason,
                code='offer-exile',
                expected=f'Require {name!r} in after unless one search supplies the found card at resolution.',
                observed=f'exile={effect.result_id!r}, found={name!r}, after=[]',
            )
        else:
            yield _issue(reason, '/after', f'Require the action {name!r} in after.', effect.after)
        return
    if len(effect.after) != 1:
        yield _issue(reason, '/after', f'Require only the action {name!r}.', effect.after)
        return
    ref = effect.after[0]
    if ref.via:
        yield _issue(reason, '/after/0/via', 'Use the action directly.', ref.via)
    if ref.origin != name:
        yield _issue(reason, '/after/0/from', f'Require the action {name!r} in after.', ref.origin)
    if ref.role not in (None, 'action'):
        yield _issue(reason, '/after/0/role', 'Select the action or leave the role null.', ref.role)


def _search_failures(search: ev.SearchResult) -> Iterator[RuleViolation]:
    """The searching player and the library owner are independent claims."""
    for key, player in (('/subject', search.subject), ('/library_owner', search.library_owner)):
        if isinstance(player, p.Player):
            if player.player != 'you':
                yield _issue(_SEARCH, key + '/player', 'Select you.', player.player)
            for i, guard in enumerate(player.guards):
                yield _issue(_SEARCH, f'{key}/guards/{i}', 'Select you without a guard.', guard)
        elif isinstance(player, p.Ref):
            if player.origin != 'you':
                yield _issue(_SEARCH, key + '/from', 'Refer directly to you.', player.origin)
            if player.role:
                yield _issue(_SEARCH, key + '/role', 'Leave the role null.', player.role)
            if player.via:
                yield _issue(_SEARCH, key + '/via', 'Do not follow a relationship.', player.via)
        else:
            yield _issue(_SEARCH, key, 'Identify you explicitly.', player)
    found = search.found
    if not found:
        yield _issue(_SEARCH, '/found', 'Identify the card found by this search.', found)
    else:
        if found.zone != 'library':
            yield _issue(_SEARCH, '/found/zone', 'Select from the library.', found.zone)
        if found.destination != 'exile':
            yield _issue(_SEARCH, '/found/destination', 'Send the found card to exile.', found.destination)
        if found.token is True:
            yield _issue(_SEARCH, '/found/token', 'The found card cannot be a token.', found.token)
    if search.maximum != 1:
        yield _issue(_SEARCH, '/maximum', 'Select at most 1 card.', search.maximum)
    if search.after:
        yield _issue(
            _SEARCH,
            search.requirement_path('after'),
            'The search must have no prerequisite.',
            search.after[0].origin if CANONICAL else search.after[0],
        )


def _guard_failures(effect: ev.Effect) -> Iterator[RuleViolation]:
    """Compare scope and CEL separately so one mismatch cannot conceal another."""
    fallback = isinstance(effect, ev.ObjectResult) and effect.event == 'card-moved-from-exile'
    for i, guard in enumerate(effect.guards):
        required = _hand_guard(guard) if fallback else Guard()
        fields = [key for key in ('slot', 'snapshot', 'fragment') if getattr(guard, key) != getattr(required, key)]
        if not required.model_copy(update={'condition': guard.condition}).same_constraints(required):
            fields.append('condition')
        if not fields and not fallback:
            # Even an empty guard is an extra declaration on a mandatory operation.
            fields.append('')
        for field in fields:
            expected = (
                f'The fallback must match the hand destination guard at {field}={getattr(required, field)!r}.'
                if fallback
                else 'This operation must share the offer route without a result guard.'
            )
            yield RuleViolation(
                'Guard conflicts with the immediate cast route',
                code='movement-guard',
                suffix=f'/guards/{i}' + (f'/{field}' if field else ''),
                expected=expected,
                observed=f'{field}={getattr(guard, field)!r}' if field else repr(guard),
            )


def validate(binding: terms.ExiledCard, ability: Ability, index: int, *, source: str = '') -> None:
    """Bind each named operation once. Only a unique supplier can own further checks."""
    effects = ability.effects
    offer = effects[index]
    positions = [index]
    failures: list[tuple[int, RuleViolation]] = []

    def fail(position: int, reason: str, suffix: str, expected: str, observed: object) -> None:
        failures.append((position, _issue(reason, suffix, expected, observed)))

    def named(name: str, indices: range) -> int | None:
        matches = [i for i in indices if effects[i].result_id == name]
        return matches[0] if len(matches) == 1 else None

    for field, name in (('exiled', binding.exiled), ('fallback', binding.fallback)):
        if name and any(
            i != index and (other := binding_of(e)) and getattr(other, field) == name for i, e in enumerate(effects)
        ):
            fail(
                index,
                'A fallback cannot account for two independent offers',
                f'{BINDING_POINTER}/{field}',
                'Use a distinct result for each offer.',
                name,
            )
    if binding_of(offer) != binding or ability.kind != 'spell':
        fail(index, _OFFER, BINDING_POINTER, 'Bind the offer on this resolving spell.', ability.kind)
    failures.extend((index, issue) for issue in _after(offer, binding.exiled, _OFFER))
    before = named(binding.exiled, range(index))
    search = None
    if before is None or not isinstance(exile := effects[before], ev.ObjectResult) or exile.event != 'card-exiled':
        fail(index, _OFFER, BINDING_POINTER + '/exiled', 'Name one earlier card-exiled result.', binding.exiled)
    else:
        positions.append(before)
        subject = exile.subject
        if not isinstance(subject, p.Ref):
            fail(before, _OFFER, '/subject', 'Refer to the found card.', subject)
        else:
            if subject.role != 'found':
                fail(before, _OFFER, '/subject/role', 'Select the found card.', subject.role)
            if subject.via:
                fail(before, _OFFER, '/subject/via', 'Use the found card directly.', subject.via)
            if not isinstance(subject.origin, str):
                fail(before, _OFFER, '/subject/from', 'Name one earlier search.', subject.origin)
            else:
                failures.extend((before, issue) for issue in _after(exile, subject.origin, _OFFER))
                selected = named(subject.origin, range(before))
                if selected is None or not isinstance(result := effects[selected], ev.SearchResult):
                    fail(before, _SEARCH, '/subject/from', 'Name one earlier search.', subject.origin)
                else:
                    search = result
                    positions.append(selected)
                    failures.extend((selected, issue) for issue in _search_failures(search))

    if binding.fallback:
        pos = named(binding.fallback, range(index + 1, len(effects)))
        if (
            pos is None
            or not isinstance(hand := effects[pos], ev.ObjectResult)
            or hand.event != 'card-moved-from-exile'
        ):
            fail(
                index,
                _HAND,
                BINDING_POINTER + '/fallback',
                'Name one later card-moved-from-exile result.',
                binding.fallback,
            )
        else:
            positions.append(pos)
            ref = hand.subject
            if not isinstance(ref, p.Ref):
                fail(pos, _HAND, '/subject', 'Refer to the exiled card.', ref)
            else:
                if ref.origin != binding.exiled:
                    fail(pos, _HAND, '/subject/from', f'Refer to {binding.exiled!r}.', ref.origin)
                if ref.role not in (None, 'subject'):
                    fail(pos, _HAND, '/subject/role', 'Select the subject or leave the role null.', ref.role)
                if ref.via:
                    fail(pos, _HAND, '/subject/via', 'Use the exiled card directly.', ref.via)
            failures.extend((pos, issue) for issue in _after(hand, binding.exiled, _HAND))

    for pos in positions:
        effect = effects[pos]
        if pos != index and effect.optional is not False:
            fail(pos, _ROUTE, '/optional', 'Set optional to False for a mandatory movement.', effect.optional)
        if effect.mode != offer.mode:
            fail(pos, _ROUTE, '/mode', f'Match the offer mode {offer.mode!r}.', effect.mode)
        if (effect.line or ability.line) != (offer.line or ability.line):
            fail(pos, _ROUTE, '/line', f'Match the offer line {offer.line or ability.line}.', effect.line)
        if effect.payment:
            fail(pos, _ROUTE, '/payment', 'Do not require a separate payment.', effect.payment)
        failures.extend((pos, issue) for issue in _guard_failures(effect))
        for field in ('check', 'requires'):
            for i, value in enumerate(getattr(effect, field)):
                fail(
                    pos,
                    _ROUTE,
                    effect.requirement_path(field, i),
                    'No separate requirement on this route.' if CANONICAL else f'No separate {field} on this route.',
                    value,
                )

    if search and any(effects[pos].conditions for pos in positions):
        body = _printed(source).partition('"')[0]
        unique = _single_search(ability) is search
        for pos in positions:
            effect = effects[pos]
            seen: set[str] = set()
            for i, citation in enumerate(effect.conditions):
                if not unique or not _cited(effect, binding, body, citation, seen):
                    fail(
                        pos, _CITATION, f'/conditions/{i}', 'Use a unique citation proved on this operation.', citation
                    )
    if failures:
        raise MovementViolations(failures)


def _movements(ability: Ability, binding: terms.ExiledCard) -> Iterator[int]:
    """Only a typed offer assigns a destination to an otherwise unspecified fallback."""
    searches = {
        e.subject.origin
        for e in ability.effects
        if isinstance(e, ev.ObjectResult)
        and e.result_id == binding.exiled
        and isinstance(e.subject, p.Ref)
        and isinstance(e.subject.origin, str)
    }
    for i, effect in enumerate(ability.effects):
        if not effect.result_id or not isinstance(effect, (ev.ObjectResult, ev.SearchResult)):
            continue
        if effect.result_id in (binding.exiled, binding.fallback) or (
            isinstance(effect, ev.SearchResult) and effect.result_id in searches
        ):
            yield i


def inspect_movements(ability: Ability, lines: list[str]) -> Iterator[tuple[tuple[int, ...], ValueError | None]]:
    """Check each offer once, before any individual operation can block its siblings.

    The result identifies which movement ports depend on this check. A
    missing or ambiguous supplier can still leave an error on the offer.
    """
    for i, effect in enumerate(ability.effects):
        binding = binding_of(effect)
        if binding is None:
            continue
        positions = tuple(_movements(ability, binding))
        line = effect.line or ability.line
        source = ability.source_clause or (lines[line - 1] if line <= len(lines) else '')
        try:
            validate(binding, ability, i, source=source)
        except ValueError as error:
            yield positions, error
        else:
            yield positions, None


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


def _same_route(edge: Edge, owner: Edge) -> bool:
    """A branch or payment ID alone cannot distinguish alternatives of one action."""
    return (
        edge.declaration is owner.declaration
        and edge.source_id == owner.source_id
        and edge.object_id == owner.object_id
        and edge.line == owner.line
        and edge.action_id is not None
        and edge.action_id == owner.action_id
        and edge.route_index == owner.route_index
        and edge.mode == owner.mode
        and edge.payment_id == owner.payment_id
    )


def _supplier(graph: CompiledGraph, offer: Edge, name: str, event: str) -> Edge | None:
    """An authored result needs one surviving port on the offer's compiled route."""
    matches = [
        edge
        for edge in graph.abilities
        if edge.route_index is not None
        and _same_route(edge, offer)
        and edge.output
        and edge.output.event == event
        and edge.printed_result
        and edge.printed_result.result_id == name
    ]
    return matches[0] if len(matches) == 1 else None


def _route(graph: CompiledGraph, decision: Decision) -> tuple[terms.ExiledCard, Edge | None, Edge | None]:
    """Resolve through surviving suppliers, even when the original declaration is intact."""
    from pipeline.transforms.strategy.regulations import Cast

    grant = decision.regulation
    binding = binding_of(grant.edge.printed_result)
    if not binding or not isinstance(decision.action, Cast):
        raise ValueError('Expected the immediate offer of a named card')
    grant.bind(graph, decision.action, decision.source)
    return binding, *_suppliers(graph, grant.edge, binding)


def _suppliers(graph: CompiledGraph, grant: Edge, binding: terms.ExiledCard) -> tuple[Edge | None, Edge | None]:
    """Find the surviving search and exile on the same route as the offer."""
    move = _supplier(graph, grant, binding.exiled, 'card-exiled')
    moves = graph.dependency_roles(grant).get('after', ())
    if not move or move.key not in graph._movements or len(moves) != 1 or moves[0] is not move:
        return None, None
    result = move.printed_result
    if not isinstance(result, ev.ObjectResult) or not isinstance(result.subject, p.Ref):
        return None, None
    name = result.subject.origin
    if not isinstance(name, str):
        return None, None
    search = _supplier(graph, grant, name, 'search-library')
    roles = graph.dependency_roles(move)
    subjects = roles.get('subject', ())
    required = roles.get('after', ())
    if (
        not search
        or not isinstance(search.printed_result, ev.SearchResult)
        or len(subjects) != 1
        or subjects[0] is not search
        or len(required) != 1
        or required[0] is not search
    ):
        return None, None
    return search, move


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
    snapshot = {identity: graph.card_at_rest(pos)}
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
    cast = candidates[0]
    # The keyword has its own action, separate from the resolving offer.
    # A retained payment index cannot stand in for a removed sacrifice.
    prices = [e for e in graph.payment_components if e.payment_id == cast.payment_id]
    if (
        len(prices) != 1
        or not _same_route(prices[0], cast)
        or prices[0].cost != cast.cost
        or prices[0].casting != cast.casting
        or not any(e is prices[0] for e in graph.abilities)
    ):
        return None
    # The total can supply omitted identities. Use the graph's checked binding
    # so contradictory facts cannot override a receipt or leak across casts.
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


def _hand(graph: CompiledGraph, grant: Edge, binding: terms.ExiledCard, move: Edge | None) -> Edge | None:
    if not move or not binding.fallback:
        return None
    hand = _supplier(graph, grant, binding.fallback, 'card-moved-from-exile')
    if hand and hand.key in graph._movements and hand.from_results == hand.after == (move.branch,):
        return hand
    return None


def _resolve(
    graph: CompiledGraph, decision: Decision, proposal: ExiledProposal, cast_result: Result
) -> tuple[CompiledGraph, Observation | None]:
    """Keep the hand listener and receipt on the same surviving movement."""
    binding, _, move = _route(graph, decision)
    grant = decision.regulation.edge
    hand = _hand(graph, grant, binding, move)
    # Projection order cannot make a stale receipt from a different offer
    # eligible. Use the same supplier checks as a fresh evaluation.
    owners = dict(graph._movement_offers)
    movements = dict(graph._movements)
    if owners:
        retained = {}
        others = set(owners.values()) - {grant.key}
        for edge in graph.abilities:
            if edge.key not in others or not (prior := binding_of(edge.printed_result)):
                continue
            _, exile = _suppliers(graph, edge, prior)
            for supplier in (exile, _hand(graph, edge, prior, exile)):
                if supplier and owners.get(supplier.key) == edge.key:
                    retained[supplier.key] = edge.key
        for key in owners.keys() - retained.keys():
            movements[key] = (None, None)
        owners = retained
    owners.update((edge.key, grant.key) for edge in (move, hand) if edge)
    graph = replace(graph, _movements=movements, _movement_offers=owners)
    if not move:
        return graph, None
    moved = _moved(graph, decision, proposal)
    observed = proposal.exiled.observed if proposal.exiled else None
    facts = observed.facts if observed else {}
    graph = _bind(graph, move, proposal.found, moved, binding.face_down, facts)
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
