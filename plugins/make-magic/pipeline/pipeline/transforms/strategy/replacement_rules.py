"""Qualify replace edges and apply them to a demonstrated pending occurrence.

Application preserves the original producer and its cause. No helper schedules
an Event, selects a board, or turns a static modifier into an independent output.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy import ability_participants as participants
from pipeline.transforms.strategy import cel_predicates as cel
from pipeline.transforms.strategy import corpus_actions
from pipeline.transforms.strategy.ability_events import (
    EntryCopy,
    LocalReplacement,
    ManaRetention,
    ReplacementResult,
    TokenMultiplier,
)
from pipeline.transforms.strategy.bindings import conjunction
from pipeline.transforms.strategy.card_rules import BATTLEFIELD_ENTRY_EVENTS, FACE_DOWN_ENTRIES, RESULT_ZONE, Endpoint
from pipeline.transforms.strategy.cel_predicates import compare_values
from pipeline.transforms.strategy.compiler_diagnostics import RuleViolation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.source_citations import citation_body, cites_only

if TYPE_CHECKING:
    from pipeline.transforms.strategy import ability_contract as ac
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.event_evidence import Ability, AbilityKey, Observation
    from pipeline.transforms.strategy.payment_selection import PaymentRoles


@dataclass(frozen=True)
class ReplacementEvidence:
    """An exclusive group belongs to one action, holder and checked declaration."""

    declaration: ReplacementResult
    pending: Endpoint | None
    source: AbilityKey | None
    group: tuple[AbilityKey, int]
    role: Literal['cause', 'original', 'replacement', 'modifier']
    duration: Literal['this-turn'] | None = None


def _scale(command: str, factor: int) -> bool:
    from pipeline.transforms.strategy.corpus_spells import _COUNTS

    return (factor == 2 and 'twice' in command) or any(
        re.search(r'\b' + word + r' times\b', command)
        for word, n in {**_COUNTS, str(factor): factor}.items()
        if n == factor
    )


def _token_scale(command: str, factor: int) -> None:
    if (
        not re.search(r'\btokens?\b', command)
        or not re.search(r'\bwould\b[^.]*\bcreat(?:e|ed)\b', command)
        or not _scale(command, factor)
    ):
        raise ValueError('Token multiplier requires printed pending creation and scale')


def _counter_recipient(port: Endpoint, command: str) -> None:
    """Corroborate simple printed recipients without creating a missing selector."""
    from pipeline.transforms.strategy.branch_coverage import counter_kind
    from pipeline.transforms.strategy.corpus_properties import CONTROLLED_OBJECTS
    from pipeline.transforms.strategy.fragments import _CARD_TYPES, _tokens, matches_type_union

    if not re.search(r'\bcounters?\b', command):
        raise ValueError('Placement needs a printed counter instruction')
    kind = counter_kind(command)
    if kind and not any(g.slot == 'object' and g.requirements.get('counter_kind') == kind for g in port.guards):
        raise ValueError('The counter kind must qualify the pending placement')
    if 'players' in command and (port.subject != 'player' or port.actor != 'either'):
        raise ValueError('Preserve the printed player domain')
    descriptor = command.partition(',')[0].partition(' would be put on a ')[2]
    if required := CONTROLLED_OBJECTS.get(descriptor):
        terms = {t.replace('type:', 't:') for t in _tokens(port.fragment) if t not in ('(', ')')}
        # Both wire forms test the same controller on this placement.
        sides = [
            g.requirements['controller'] for g in port.guards if g.slot == 'object' and 'controller' in g.requirements
        ]
        if port.actor != 'either':
            sides.append(port.actor)
        if (
            not sides
            or any(side != required.requirements['actor'] for side in sides)
            or terms != set(required.fragment.split())
        ):
            raise ValueError('Preserve the printed counter recipient and controller')
    # An unqualified list of permanent types applies on entry too.
    tail = command.partition(' be put on ')[2].rstrip('.')
    nouns = {w.removesuffix('s') for w in tail.replace(',', '').split() if w != 'or'}
    if (
        nouns
        and nouns <= _CARD_TYPES
        and (
            port.actor != 'either'
            or port.subject not in ('any', 'deck')
            or port.origin
            or port.token is not None
            or not matches_type_union(port.fragment, {'t:' + t for t in nouns})
        )
    ):
        raise ValueError('Preserve all and only the specified types on the pending placement')


def _damage_scope(port: Endpoint, value: ReplacementResult, text: str) -> None:
    """Veto a widened damage selector. Never supply a guard from the citation.

    The dealer can differ from the producing ability. A restriction on its
    controller cannot be discharged by the side of the damage recipient.
    """
    from pipeline.transforms.strategy.ability_resolution import _damage_guard
    from pipeline.transforms.strategy.corpus_rules import _printed
    from pipeline.transforms.strategy.fragments import matches_type_union

    # A mid-sentence citation cannot shed its printed source restriction.
    prefix, clause, _ = _printed(text).partition(value.replace.clause)
    header = (prefix.rpartition('. ')[2] + clause).casefold().partition(',')[0].partition('. ')[0]
    dealer, _, recipient = header.partition('damage')
    guards = [*port.guards, *(_damage_guard(g.as_guard()) for g in value.guards)]
    if 'noncombat damage' in header and (
        port.event == 'combat-damage-dealt' or not any(g.requirements.get('combat') is False for g in guards)
    ):
        raise ValueError('A noncombat restriction needs the combat=false guard')
    if 'to another ' in recipient and port.subject != 'other':
        raise ValueError('Another recipient must exclude the holder')
    for wording, side in (('you control', 'you'), ('an opponent controls', 'opponent')):
        if f'source {wording}' in dealer and not any(
            g.slot == 'dealer'
            and (g.requirements.get('controller') == side or g.requirements.get('dealer_controller') == side)
            for g in guards
        ):
            raise ValueError('Preserve the damage source controller on the dealer')
        if f'creature {wording}' in recipient and (
            port.actor != side or not matches_type_union(port.fragment, {'t:creature'})
        ):
            raise ValueError('Preserve the damage recipient type and controller')


def _pending_citation(claim: ev.PendingReplacement, command: str) -> None:
    """Veto unsupported claims. Only the typed declaration can supply a rule."""
    from pipeline.transforms.strategy.corpus_spells import _COUNTS

    change, port = claim.disposition, claim.match.as_endpoint()
    event = port.event
    command = command.replace('\u2019', "'")
    if isinstance(change, ev.Prohibit):
        if not re.search(r"\b(?:can't|cannot)\b", command):
            raise ValueError('A prohibition needs its printed restriction')
        if '. ' in command:
            raise ValueError('A prohibition cannot cover a separate printed instruction')
        if re.search(r"\b(?:get counters|counters? (?:can't|cannot) be put)\b", command) and event != 'counter-placed':
            raise ValueError('A placement prohibition needs the counter placement Event')
        if ('prevented' in command) != (event == 'damage-prevented'):
            raise ValueError('Forbidding prevention cannot prohibit the underlying damage')
        if ('gain life' in command) != (event == 'lifegain'):
            raise ValueError('Preserve the prohibited life gain')
    elif isinstance(change, ev.AsWither):
        if not re.search(r'\bas though\b[^.]*\bwither\b', command):
            raise ValueError('As-wither requires the printed damage rule')
    elif isinstance(change, ev.PreventNext):
        # Source identity and temporal scope are typed and checked on the resolving action.
        return
    elif isinstance(change, ev.Prevent):
        if not re.search(r'\bprevent\b[^.]*\bdamage\b', command):
            raise ValueError('Prevention needs its printed damage instruction')
        limit = re.search(r'\bprevent (?:the next )?(\d+) damage\b', command)
        if (int(limit[1]) if limit else None) != change.amount:
            raise ValueError('Preserve the printed prevention amount')
    elif 'would' not in command or 'instead' not in command:
        raise ValueError('A pending change needs a printed displacement clause')
    if event == 'counter-placed':
        _counter_recipient(port, command)
    if event == 'token-created' and (
        'token' not in command or ('under your control' in command and port.actor != 'you')
    ):
        raise ValueError('Preserve the printed creation and controller')
    if isinstance(change, ev.AdjustQuantity):
        sign = 'plus' if change.delta > 0 else 'minus'
        if not any(
            re.search(r'\b' + sign + ' ' + word + r'\b', command)
            for word, n in {**_COUNTS, str(abs(change.delta)): abs(change.delta)}.items()
            if n == abs(change.delta)
        ):
            raise ValueError('Preserve the printed quantity adjustment')
    if isinstance(change, ev.MultiplyQuantity):
        if CANONICAL and event == 'token-created':
            _token_scale(command, change.factor)
        elif CANONICAL and event in ('damage-dealt', 'combat-damage-dealt'):
            from pipeline.transforms.strategy.corpus_rules import replacement

            # Reuse the historical damage citation check. Only the typed match can supply the participants.
            alias = {2: 'double-damage', 3: 'triple-damage'}.get(change.factor)
            if 'damage' not in command or not (
                _scale(command, change.factor) or (alias and replacement(command, alias))
            ):
                raise ValueError('Preserve the printed damage multiplier')
        elif not _scale(command, change.factor):
            raise ValueError('Preserve the printed multiplier')
    if isinstance(change, (ev.Prevent, ev.Substitute)) and (result := change.result):
        if isinstance(result, ev.ReplacementPlacement):
            if (
                not result.counter_kind
                or result.counter_kind.casefold() + ' counter' not in command
                or 'damage' not in command
            ):
                raise ValueError('Preserve the printed damage and counter kind')
        elif 'exile' not in command or (not port.is_battlefield_entry and 'graveyard' not in command):
            raise ValueError('A substituted move needs its printed destination')


def _citation(value: ReplacementResult, text: str) -> None:
    from pipeline.transforms.strategy.corpus_rules import _printed

    clause = value.replace.clause
    source = _printed(text)
    if clause not in source:
        raise ValueError('Replacement clause must appear on its own source line')
    # Quoted text belongs to its recipient. Citation alone cannot make a
    # grant's replacement apply as an intrinsic modifier on the grantor.
    if source[: source.index(clause)].count('"') % 2:
        raise ValueError('Quoted replacement requires its own admitted holder')
    command = re.sub(r'"[^"]*"', '', clause).casefold()
    claim = value.replace
    if isinstance(claim, ev.PendingReplacement):
        _pending_citation(claim, command)
    elif isinstance(claim, EntryCopy):
        if not re.search(r'\benters?(?: the battlefield)? as (?:a )?copy\b', command):
            raise ValueError('Entry copy requires a printed entry-copy replacement')
        if claim.added_ability and claim.added_ability not in clause:
            raise RuleViolation(
                'An additional copied ability needs its own printed text',
                code='copy-citation',
                expected=(
                    'Use the exact printed text in replace.added_ability, not a reference ID. '
                    'Keep the grant identity on its own link.'
                ),
                observed=f'added_ability={claim.added_ability!r}, clause={clause!r}',
            )
    elif not re.search(r'\binstead\b', command):
        raise ValueError('Replacement requires a printed displacement clause')
    if isinstance(claim, TokenMultiplier):
        if 'under your control' in command and claim.match.actor != 'you':
            raise ValueError('Token creation must preserve the printed controller')
        _token_scale(command, claim.factor)
    if isinstance(claim, ManaRetention) and not re.search(r'\bwould lose unspent mana\b', command):
        raise ValueError('Mana retention requires printed loss of unspent mana')
    if value.result_id or value.mode or value.payment or value.check or value.after or value.requires:
        raise RuleViolation(
            'Unsupported replacement dependency or scope',
            code='replacement-scope',
            expected='A replacement cannot declare result_id, mode, payment, check, after or requires.',
            observed='Populated fields: '
            + ', '.join(
                field
                for field in ('result_id', 'mode', 'payment', 'check', 'after', 'requires')
                if getattr(value, field)
            ),
        )
    for guard in value.guards:
        guard.as_guard()


def displaces_result(claim: LocalReplacement) -> bool:
    """The original action can succeed even when its following move is displaced."""
    return (claim.displaced if CANONICAL else claim.consequence) == 'result'


def _local_pair(
    edges: list[Ability], value: ReplacementResult, index: int
) -> tuple[Ability, Ability, ReplacementEvidence]:
    """Resolve a local replacement from its suppliers, independently of existing proofs."""
    claim = value.replace
    if not isinstance(claim, LocalReplacement):
        raise ValueError('An external replacement needs its own modifier')
    named: dict[str, list[Ability]] = {}
    for edge in edges:
        result = edge.printed_result
        if result and result.result_id and edge.output:
            named.setdefault(result.result_id, []).append(edge)
    before = named.get(claim.pending.origin, [])
    after = named.get(claim.outcome, [])
    if len(before) != 1 or len(after) != 1 or before[0] is after[0]:
        raise ValueError('Replacement needs one admitted pending result and one distinct outcome')
    source, outcome = before[0], after[0]
    assert source.output and outcome.output
    if value.line is not None and value.line != source.line:
        # Continuations may replace a result from the spell's preceding
        # paragraph. Require the same explicitly identified participant.
        before_subject = getattr(source.printed_result, 'subject', None)
        after_subject = getattr(outcome.printed_result, 'subject', None)
        if (
            value.line != outcome.line
            or outcome.line <= source.line
            or not isinstance(before_subject, participants.Ref)
            or before_subject != after_subject
            or before_subject.via
            or source.mode != outcome.mode
        ):
            raise ValueError('Continuation replacement must cite the same participant on its outcome line')
    if source.action_id != outcome.action_id or source.route_index != outcome.route_index:
        raise ValueError('Replacement crosses action or route scopes')
    if not displaces_result(claim):
        result = outcome.printed_result
        subject = getattr(result, 'subject', None)
        if (
            source.output.event != 'spell-countered'
            or source.output.origin != 'stack'
            or outcome.output.event != 'card-exiled'
            or outcome.output.origin != 'stack'
            or getattr(subject, 'origin', None) != claim.pending.origin
            or getattr(subject, 'role', None) not in (None, 'subject')
            or getattr(subject, 'via', None)
            or source.branch not in outcome.after
        ):
            raise ValueError('Counter replacement must displace the same successfully countered card')
        pending = source.output.model_copy(update={'event': 'card-enters-graveyard', 'destination': 'graveyard'})
        role = 'cause'
    else:
        if CANONICAL and source.branch in outcome.after:
            raise ValueError('A substitute cannot require the displaced result to succeed')
        pending = source.output
        role = 'original'
    evidence = ReplacementEvidence(value, pending, source.key, (source.key, index), role)
    return source, outcome, evidence


def has_local_pair(edges: list[Ability], value: ReplacementResult, index: int) -> bool:
    """Verify both roles on the exact edges to which the compiler attached them."""
    try:
        source, outcome, expected = _local_pair(edges, value, index)
    except ValueError:
        return False
    return (
        source.replacement is not None
        and outcome.replacement is not None
        and source.replacement == expected
        and outcome.replacement == replace(expected, role='replacement')
        and source.replacement.declaration is value
        and outcome.replacement.declaration is value
    )


def qualify_local(edges: list[Ability], value: ReplacementResult, index: int, text: str) -> list[Ability]:
    """Bind both sides to unique admitted results in this action and route."""
    _citation(value, text)
    source, outcome, evidence = _local_pair(edges, value, index)
    if source.replacement or outcome.replacement:
        raise ValueError('Ambiguous overlapping local replacements')
    alternate = replace(evidence, role='replacement')
    return [
        replace(edge, replacement=evidence if edge is source else alternate) if edge in (source, outcome) else edge
        for edge in edges
    ]


def independent_siblings(edges: list[Ability], declarations: list[ReplacementResult]) -> list[Ability]:
    """Reject a failed replacement's connected results without losing separate commands.

    Follow dependencies in both directions: a malformed pending name can still
    identify its real action through the named outcome. An unknown affected
    component cannot establish independence, so it leaves the route unresolved.
    """
    names = {
        name
        for value in declarations
        if isinstance(value.replace, LocalReplacement)
        for name in (value.replace.pending.origin, value.replace.outcome)
    }
    blocked = {edge.branch for edge in edges if edge.printed_result and edge.printed_result.result_id in names}
    if not blocked:
        return []
    local = {e.branch for e in edges}
    while True:
        before = len(blocked)
        for edge in edges:
            dependencies = {*edge.from_results, *edge.trigger_from, *edge.after, *edge.dealer_from} & local
            if edge.branch in blocked or dependencies & blocked:
                blocked.update((edge.branch, *dependencies))
        if len(blocked) == before:
            return [edge for edge in edges if edge.branch not in blocked]


def _direct_reference(value: object, name: str) -> bool:
    return (
        isinstance(value, participants.Ref)
        and value.origin == name
        and value.role in (None, 'subject')
        and not value.via
    )


def copy_receipts(
    values: list[tuple[int, ev.Effect]], copies: list[tuple[int, ev.TokenResult]], text: str
) -> dict[int, int]:
    """Match one later copy relationship to its exact token in this route.

    A reference to the holder identifies the original. A token descriptor
    alone cannot establish a copy source. Leave unrelated claims to normal
    validation, including unsupported copies of other objects.
    """
    receipts: dict[int, int] = {}
    for i, token in copies:
        if not token.result_id or sum(v.result_id == token.result_id for _, v in values) != 1:
            continue
        links = [
            (j, e)
            for j, e in values
            if isinstance(e, ev.CreatureCopy) and _direct_reference(e.copy_result, token.result_id)
        ]
        if len(links) != 1:
            continue
        ordinal, relation = links[0]
        if (
            ordinal > i
            and _direct_reference(relation.original, 'self')
            and relation.line in (None, token.line)
            and not relation.result_id
            and not relation.mode
            and not relation.check
            and not relation.payment
            and not relation.after
            and not relation.requires
            and not relation.guards
            and {citation_body(q, text) for q in relation.conditions}
            <= {citation_body(q, text) for q in token.conditions}
        ):
            receipts[i] = ordinal
    return receipts


def copied_event(creation: Ability, ordinal: int) -> Ability:
    """The holder was copied only on the same conditional route that created its token."""
    if not creation.replacement or creation.replacement.role != 'replacement' or not creation.output:
        raise ValueError('A copy receipt requires its verified replacement')
    return replace(
        creation,
        branch=f'{creation.branch}-copied',
        result_index=ordinal,
        output=Endpoint(event='creature-copied', subject='self', actor=creation.output.actor, fragment=''),
        quantity=None,
        tapped=None,
        after=(creation.branch,),
    )


def copied_source(edge: Ability) -> int | AbilityKey | None:
    """Resolve the original holder of a shared Myriad rule or a verified self-copy."""
    if edge.keyword_rule == 'myriad' and edge.output and edge.output.event == 'token-created':
        return edge.holder if edge.holder is not None else edge.position
    result = edge.printed_result
    if (
        isinstance(result, ev.TokenResult)
        and result.rule == 'copy'
        and edge.replacement
        and edge.replacement.role == 'replacement'
    ):
        if _direct_reference(result.subject, 'self'):
            return edge.holder if edge.holder is not None else edge.position
        if edge.declaration and edge.result_index is not None:
            linked = copy_receipts(
                list(enumerate(edge.declaration.effects)), [(edge.result_index, result)], edge.evidence
            )
            if edge.result_index in linked:
                return edge.holder if edge.holder is not None else edge.position
    return None


def self_copy(
    template: Ability, value: ev.TokenResult, ordinal: int, card: dict, text: str, *, linked: bool = False
) -> Ability:
    """Resolve copiable characteristics from the identified intrinsic holder."""
    subject = value.subject
    new_token = (
        linked
        and template.output is not None
        and template.output.actor == 'you'
        and isinstance(subject, participants.Object)
        and subject.token is True
        and subject.controller == 'you'
        and not subject.fragment
        and not subject.guards
        and subject.zone is None
        and subject.destination is None
    )
    if (
        value.rule != 'copy'
        or ev.is_population(value.quantity)
        or not (new_token or _direct_reference(subject, 'self'))
        or value.definition
        or value.guards
        or value.after
        or value.check
        or value.payment
        or value.mode
        or value.requires
        or value.line not in (None, template.line)
    ):
        raise ValueError('Unsupported token copy binding or scope')
    names = ('this creature', 'this permanent', card['name'])
    if not any(re.search(r'\bcopy of ' + re.escape(name) + r'(?=[ .,";]|$)', text, re.IGNORECASE) for name in names):
        raise ValueError('The source must be identified by the printed copy instruction')
    if not template.output or template.output.event != 'token-created':
        raise ValueError('Copy alternative must replace a token creation')

    type_line = card.get('type_line')
    if not isinstance(type_line, str) or not type_line.strip():
        raise ValueError('A replacement copy needs the intrinsic type of its source')

    def stat(name):
        raw = card.get(name)
        return int(raw) if isinstance(raw, (str, int)) and re.fullmatch(r'-?[0-9]+', str(raw)) else None

    output = template.output.model_copy(
        update={
            'token_type': type_line,
            'token_colors': card.get('colors'),
            'token_power': stat('power'),
            'token_toughness': stat('toughness'),
        }
    )
    return replace(
        template,
        branch=f'{template.branch}-copy-{ordinal}',
        output=output,
        result_index=ordinal,
        token_card=None,
        rule=None,
        quantity=value.quantity,
        tapped=value.tapped,
        conditions=(*template.conditions, *value.conditions),
        from_results=(),
        after=(),
    )


def _temporary_prevention(
    action: ac.Ability, value: ReplacementResult, card: dict, text: str, trigger: Endpoint | None
) -> None:
    """Corroborate the declared duration, source and recipient without supplying missing facts."""
    from pipeline.transforms.strategy import ability_contract as ac
    from pipeline.transforms.strategy.corpus_rules import _printed
    from pipeline.transforms.strategy.fragments import compile_fragment

    claim = value.replace
    if isinstance(claim, ev.PendingReplacement) and isinstance(claim.disposition, ev.PreventNext):
        from pipeline.transforms.strategy import ability_participants as p

        if (
            not isinstance(action, ac.SpellAbility)
            or action.additional
            or trigger
            or action.moves_library
            or compile_fragment('t:instant or t:sorcery')(card) is not True
            or value.guards
            or value.conditions
            or action.conditions
            or len(action.targets) != 1
            or not isinstance(slot := action.targets[0], p.NamedParticipant)
            or slot.id != claim.disposition.chosen.origin
            or slot.targeting
            or slot.mode
            or slot.distinct_from
            or slot.group_by
            or slot.count != p.BoundedCount(kind='exact', amount=1)
            or not isinstance(obj := slot.eligible, p.Object)
            or obj.zone
            or obj.destination
            or obj.fragment
            or obj.guards
            or obj.controller is not None
            or obj.token is not None
            or obj.snapshot != 'objects'
        ):
            raise ValueError('The next hit needs one unrestricted non-targeted source choice on a resolving spell')
        return
    if (
        not isinstance(action, (ac.SpellAbility, ac.TriggeredAbility))
        or action.targets
        or action.moves_library
        or not isinstance(claim, ev.PendingReplacement)
        or not isinstance(claim.disposition, ev.Prevent)
        or claim.disposition.amount is not None
        or claim.disposition.result
        or value.guards
        or not cites_only([*action.conditions, *value.conditions], text, 'this turn')
    ):
        raise ValueError('Expected an independent prevention instruction for this turn')

    # Compare a complete command against the typed proposal. A substring
    # cannot discard an additional price, a source restriction or a condition.
    from pipeline.transforms.strategy.bindings import Guard

    port = claim.match.as_endpoint()
    # A player recipient is already explicit in the subject. Ignore only
    # that exact redundant constraint when checking the printed command.
    # The compiled selector retains it and checks it against the hit.
    if port.subject == 'player':
        from pipeline.transforms.strategy.ability_resolution import _player_recipient

        port = port.model_copy(update={'guards': [g for g in port.guards if not _player_recipient(g)]})
    # A combat restriction may be the Event itself or a predicate on damage.
    # Normalize only for corroboration. The original selector remains executable.
    if (
        port.event == 'damage-dealt'
        and len(port.guards) == 1
        and port.guards[0].same_constraints(Guard(condition='event.combat'))
    ):
        port = port.model_copy(update={'event': 'combat-damage-dealt', 'guards': []})
    if (port.subject, port.actor) not in (('player', 'you'), ('any', 'either')) or port != Endpoint(
        event=port.event, subject=port.subject, actor=port.actor, fragment=''
    ):
        raise ValueError('Unsupported temporary damage selector')
    combat = 'combat ' if port.event == 'combat-damage-dealt' else ''
    recipient = ' to you' if port.subject == 'player' else ''
    command = f'prevent all {combat}damage that would be dealt{recipient} this turn.'
    source = _printed(text)
    if isinstance(action, ac.SpellAbility):
        if action.additional or trigger or compile_fragment('t:instant or t:sorcery')(card) is not True:
            raise ValueError('Expected an independent resolving spell')
        expected = command
    else:
        if (
            action.created_by
            or action.missing_trigger
            or len(action.triggers) != 1
            or not isinstance(entry := action.triggers[0], ac.Trigger)
            or entry.same_as
            or trigger != Endpoint(event='creature-enters-battlefield', subject='self', actor='you', fragment='')
            or compile_fragment('t:creature')(card) is not True
        ):
            raise ValueError('Expected one verified self entry trigger')
        expected = 'when this creature enters, ' + command
    if source.casefold() != expected or claim.clause.casefold() not in (command, expected):
        raise ValueError('The declared prevention scope must match the complete printed instruction')


def modifier_edge(
    action: ac.Ability,
    value: ReplacementResult,
    index: int,
    card: dict,
    position: int,
    number: int,
    text: str,
    trigger: Endpoint | None,
) -> Ability:
    """Keep the source of an external modifier without issuing a production port."""
    from pipeline.transforms.strategy import ability_contract as ac
    from pipeline.transforms.strategy.event_evidence import Ability

    _citation(value, text)
    if (
        action.payments
        or action.choices
        or action.requires
        or action.source_clause
        or value.line not in (None, action.line)
        or isinstance(value.replace, LocalReplacement)
    ):
        raise ValueError('External replacement needs its own unpriced source')
    claim = value.replace
    if isinstance(action, ac.StaticAbility):
        if action.modifies:
            raise ValueError('A static modifier cannot have a trigger')
        if isinstance(claim, ev.PendingReplacement) and isinstance(claim.disposition, ev.PreventNext):
            raise ValueError('A next-hit shield must resolve before it can apply')
        if isinstance(claim, ev.PendingReplacement) and isinstance(claim.disposition, ev.Prevent):
            from pipeline.transforms.strategy.corpus_rules import _printed
            from pipeline.transforms.strategy.fragments import compile_fragment

            source = _printed(text).casefold()
            if source.startswith(('when ', 'whenever ', 'at ')) or (
                'this turn' in source and compile_fragment('t:instant or t:sorcery')(card) is True
            ):
                raise ValueError('Temporary prevention cannot omit its resolving source')
    else:
        _temporary_prevention(action, value, card, text, trigger)
    pending = (
        claim.match.as_endpoint() if isinstance(claim, (TokenMultiplier, EntryCopy, ev.PendingReplacement)) else None
    )
    if pending and pending.event in ('damage-dealt', 'combat-damage-dealt', 'damage-prevented'):
        from pipeline.transforms.strategy.ability_resolution import _damage_guard

        pending = pending.model_copy(update={'guards': [_damage_guard(g) for g in pending.guards]})
        _damage_scope(pending, value, text)
    if isinstance(claim, TokenMultiplier) and pending and pending.event != 'token-created':
        raise ValueError('Token multiplier must match pending token creation')
    if isinstance(claim, EntryCopy) and (not pending or not pending.is_battlefield_entry):
        raise ValueError('Entry copy must match the pending entry')
    edge = Ability(
        card['name'],
        position,
        action.line,
        f'instruction-{number}-replace-{index}',
        text,
        card.get('oracle_id'),
        declaration=action,
        trigger=trigger,
        kind=None if action.kind == 'static' else action.kind,
        action_id=None if action.kind == 'static' else (position, number),
        route_index=None if action.kind == 'static' else 0,
        result_index=index,
        occurrence=action.occurrence,
        conditions=(*action.conditions, *value.conditions),
    )
    evidence = ReplacementEvidence(value, pending, None, (edge.key, index), 'modifier')
    if (
        not isinstance(action, ac.StaticAbility)
        and isinstance(claim, ev.PendingReplacement)
        and isinstance(claim.disposition, ev.Prevent)
    ):
        evidence = replace(evidence, duration='this-turn')
    return replace(edge, replacement=evidence)


def coverage_lines(edges: list[Ability], lines: list[str]) -> list[str]:
    """A verified modifier accounts for its clause, not unrelated source commands.

    The ordinary omission checker treats unsupported would/instead prose as a
    gap. Exclude only the exact clause already represented by a checked
    replace edge, then let that same checker inspect the remainder.
    """
    reviewed = list(lines)
    for edge in edges:
        evidence = edge.replacement
        if evidence and evidence.role == 'modifier':
            reviewed[edge.line - 1] = reviewed[edge.line - 1].replace(evidence.declaration.replace.clause, '', 1)
    return reviewed


def expand(edge: Ability) -> list[Ability]:
    """Displace only the shared consequence identified by a local replacement.

    The successful counter and its generic counter projection remain true. A
    conditional or optional replacement keeps a qualified ordinary alternative.
    """
    evidence = edge.replacement
    expanded = corpus_actions.expand(edge)
    if not evidence or evidence.role != 'cause':
        return expanded
    claim = evidence.declaration.replace
    if not isinstance(claim, LocalReplacement) or displaces_result(claim):
        return expanded
    results = []
    for result in expanded:
        if result.output and result.output.event == 'card-enters-graveyard':
            if not claim.optional and not evidence.declaration.guards and not evidence.declaration.conditions:
                continue
            result = replace(result, replacement=replace(evidence, role='original'))
        results.append(result)
    return results


def compatible(left: Ability, right: Ability) -> bool:
    """Sibling results in one exclusive group cannot jointly witness a path."""
    a, b = left.replacement, right.replacement
    return not (a and b and a.group == b.group and {a.role, b.role} == {'original', 'replacement'})


def enabled(edge: Ability, observation: Observation) -> bool | None:
    """Evaluate native predicates on the supplied occurrence, never on deck size."""
    evidence = edge.replacement
    if not evidence or evidence.role not in ('original', 'replacement'):
        return True
    pending = evidence.pending
    if pending and pending.subject in ('self', 'other'):
        participant = observation.facts.get('object')
        if participant is None:
            return None
        if (participant == edge.object_id) != (pending.subject == 'self'):
            return False
    result = evidence.declaration
    facts = observation.guard_facts()
    context = replace(
        observation.context(),
        facts={**facts, 'source': edge.object_id, 'listener': edge.object_id},
        action=edge.source_id,
    )
    verdict = conjunction(
        g.as_guard().check(facts, observation.objects, observation.resolution, context=context) for g in result.guards
    )
    if verdict is True and result.conditions and not result.guards:
        verdict = None
    claim = result.replace
    if evidence.role == 'original':
        if isinstance(claim, LocalReplacement) and claim.optional:
            return True
        return None if verdict is None else not verdict
    return verdict


def _counter_zone(port: Endpoint, observation: Observation) -> bool | None:
    """Unqualified types select permanents, including entrants (CR 109.2, 122.6)."""
    from pipeline.transforms.strategy.fragments import _tokens

    if port.origin is not None or not any(t.startswith(('t:', 'type:')) for t in _tokens(port.fragment)):
        return True
    # An entry destination supersedes the card's starting zone (CR 614.17d).
    zone = observation.facts.get('destination')
    obj = observation.facts.get('object')
    if zone is None and isinstance(obj, str):
        snapshot = observation.resolution if port.snapshot == 'resolution' else observation.objects
        zone = (snapshot or {}).get(obj, {}).get('zone')
    if zone is not None:
        return zone == 'battlefield'
    # A prospective permanent can have no recorded move. A different origin
    # alone leaves open whether the card stays there or enters.
    return True if observation.facts.get('origin') in (None, 'battlefield') else None


def _entry_view(observation: Observation, port: Endpoint) -> tuple[Observation, bool | None]:
    """Test the Event and its filters on the same prospective entrant (CR 614.12).

    Keep the producer's selection and every other object in the original
    snapshot. A supplied resolution view must identify this very entrant.
    """
    from pipeline.transforms.strategy.conditional_edges import _face_down_card, event_accepts

    obj = observation.facts.get('object')
    snapshot = observation.resolution
    if snapshot is None and port.snapshot == 'objects':
        snapshot = observation.objects
    entrant = (snapshot or {}).get(obj, {}) if isinstance(obj, str) else {}
    if observation.event in FACE_DOWN_ENTRIES and isinstance(obj, str):
        # Both snapshots must expose the same face-down characteristics to entry filters.
        entrant = _face_down_card(observation.event)
        observation = replace(
            observation,
            resolution={**(observation.resolution or {}), obj: entrant},
            facts={**observation.facts, 'object_name': ''},
        )
    eligible = event_accepts(observation.event, entrant, port.event, token=observation.facts.get('token'))
    objects = {**observation.objects, obj: entrant} if isinstance(obj, str) else observation.objects
    return replace(observation, event=port.event, objects=objects), eligible


def match_modifier(
    modifier: Ability, observation: Observation, *, player: bool | None = None, producer: Endpoint | None = None
) -> bool | None:
    """Require a pending occurrence of the right kind, actor and participant."""
    evidence = modifier.replacement
    if not evidence or evidence.role != 'modifier' or not evidence.pending:
        return False
    if observation.completed:
        return False
    port = evidence.pending
    entry: bool | None = True
    if (
        (
            observation.event in (*BATTLEFIELD_ENTRY_EVENTS, *FACE_DOWN_ENTRIES)
            or (producer and producer.event == observation.event and producer.is_battlefield_entry)
        )
        and port.is_battlefield_entry
        and (port.event in BATTLEFIELD_ENTRY_EVENTS or port.event == observation.event)
        and isinstance(evidence.declaration.replace, ev.PendingReplacement)
    ):
        # CR 614.4. A static rule on another permanent must exist before
        # this move. A simultaneous entrant appears only in the later view.
        holder = modifier.object_id
        if holder == observation.facts.get('object'):
            return False
        prior = observation.objects.get(holder, {}).get('zone')
        observation, eligible = _entry_view(observation, port)
        entry = conjunction((compare_values('eq', prior, 'battlefield'), eligible))
    if observation.event == 'combat-damage-dealt' and port.event in ('damage-dealt', 'combat-damage-dealt'):
        # Keep combat as a bound property even when matching a broader damage rule.
        if observation.facts.get('combat') is False:
            return False
        observation = replace(observation, event=port.event, facts={**observation.facts, 'combat': True})
    if observation.event != port.event:
        return False
    if port.granted_keyword:
        if producer is None:
            return None
        if not port.accepts_grant(producer):
            return False
    if observation.facts.get('amount') == 0 and port.event in (
        'counter-placed',
        'token-created',
        'damage-dealt',
        'combat-damage-dealt',
        'damage-prevented',
    ):
        return False
    if player is None and port.event == 'counter-placed':
        # A shared consequence may have no separate graph producer. Only
        # classify it from a supplied recipient or an explicit participant kind.
        obj = observation.facts.get('object')
        if isinstance(obj, str) and obj in observation.objects:
            player = False
        elif obj in ('you', 'opponent'):
            player = True
        else:
            return None
    damage = port.event in ('damage-dealt', 'combat-damage-dealt', 'damage-prevented')
    if damage and player is None and observation.facts.get('victim_type'):
        player = observation.facts['victim_type'] == 'player'
    if (
        player is not None
        and player != (port.subject == 'player')
        and not (damage and port.subject == 'any' and not port.fragment and port.token is None)
    ):
        return False
    if port.amount is not None:
        amount = compare_values('eq', observation.facts.get('amount'), port.amount, strict=True)
    else:
        amount = True
    extra = [g.as_guard() for g in evidence.declaration.guards]
    if damage and extra:
        from pipeline.transforms.strategy.ability_resolution import _damage_guard

        extra = [_damage_guard(g) for g in extra]
    pending = port.model_copy(update={'guards': [*port.guards, *extra]})
    bound = replace(observation, action=modifier.source_id)
    zone = _counter_zone(port, bound) if port.event == 'counter-placed' else True
    verdict = conjunction((amount, zone, entry, _card_witness(bound), bound.check(pending, holder=modifier.object_id)))
    # Supplying a verified temporary modifier asserts its resolution and
    # current window for this proposal alone. Other conditions stay open.
    if modifier.conditions and not evidence.duration and not evidence.declaration.guards:
        return conjunction((verdict, None))
    return verdict


@dataclass(frozen=True)
class ModifiedOccurrence:
    """The changed result still belongs to the original producer and occurrence."""

    producer: Ability
    result: Ability
    applied: tuple[AbilityKey, ...]
    copied: dict | None = None
    added_ability: str | None = None


def apply_modifier(
    modifier: Ability, producer: Ability, observation: Observation, *, applied: tuple[AbilityKey, ...] = ()
) -> ModifiedOccurrence | None:
    """Multiply a matching creation once; preserve all unaffected instructions."""
    evidence = modifier.replacement
    if (
        not evidence
        or not isinstance(change := _disposition(modifier), ev.MultiplyQuantity)
        or observation.event != 'token-created'
        or modifier.key in applied
        or producer.unresolved_actor
        or not producer.output
        or producer.output.event != observation.event
        or observation.check(producer.output, holder=producer.object_id, producer=True) is not True
        or match_modifier(modifier, observation) is not True
    ):
        return None
    quantity = producer.quantity
    if quantity is not None:
        quantity = cel.scale(quantity, change.factor)
    return ModifiedOccurrence(producer, replace(producer, quantity=quantity), (*applied, modifier.key))


@dataclass(frozen=True)
class ManaPacket:
    """Identity and units of an observed packet, independent of new mana production."""

    id: str
    actor: Literal['you', 'opponent']
    units: tuple[Literal['W', 'U', 'B', 'R', 'G', 'C'], ...]
    operation: Literal['unspent-mana-loss', 'spend', 'produce', 'retained']


def retain_mana(modifier: Ability, packet: ManaPacket) -> ManaPacket | None:
    """Only unspent loss recolors these same units; spending cannot match."""
    evidence = modifier.replacement
    if not evidence or evidence.role != 'modifier' or not isinstance(evidence.declaration.replace, ManaRetention):
        return None
    claim = evidence.declaration.replace
    if packet.operation != 'unspent-mana-loss' or claim.actor not in ('either', packet.actor):
        return None
    if evidence.declaration.guards or modifier.conditions:
        return None
    return replace(packet, units=tuple(claim.color for _ in packet.units), operation='retained')


def copy_entry(
    modifier: Ability, producer: Ability, observation: Observation, *, original: dict | None, accept: bool
) -> ModifiedOccurrence | None:
    """Preserve optional decline; a concrete eligible original is needed to accept.

    Copied text is retained as source evidence, never executed from a prose field.
    The caller must bind admitted abilities to the new holder independently.
    """
    from pipeline.transforms.strategy.fragments import compile_fragment

    evidence = modifier.replacement
    if (
        not evidence
        or not isinstance(evidence.declaration.replace, EntryCopy)
        or not producer.output
        or not producer.output.is_battlefield_entry
        or observation.facts.get('source', producer.object_id) != producer.object_id
        or observation.check(producer.output, holder=producer.object_id, producer=True) is not True
        or match_modifier(modifier, observation) is not True
    ):
        return None
    claim = evidence.declaration.replace
    if not accept:
        return ModifiedOccurrence(producer, producer, ()) if claim.optional else None
    if original is None:
        return None
    if original.get('zone', 'battlefield') != 'battlefield':
        return None
    selected = claim.original
    if selected.controller not in (None, 'either', original.get('controller')):
        return None
    if selected.zone != 'battlefield' or selected.guards or selected.token is not None or selected.destination:
        return None
    if compile_fragment(selected.fragment)(original) is not True:
        return None
    return ModifiedOccurrence(producer, producer, (modifier.key,), original, claim.added_ability)


@dataclass(frozen=True)
class ReplacementOutcome:
    """Evidence for a single proposal, never an assertion of game-state success.

    Permitted answers whether the operation can start under these rules. A
    permitted payment can leave no observed Event (CR 118.11). Only surviving
    receipts can qualify listeners. Unknown evidence proves neither outcome.
    """

    producer: Ability | None  # A supplied combat hit has no printed producer.
    proposed: Observation
    observed: Observation | None
    permitted: bool | None
    applied: tuple[AbilityKey, ...]
    status: Literal['unchanged', 'modified', 'prohibited', 'prevented', 'substituted', 'unknown', 'rejected']
    prevented: int | None = None
    consequences: tuple[Observation, ...] = ()
    unresolved_result: str | None = None


def _improvise_tap(component: Ability) -> bool:
    """CR 702.126a permits a separate tap per generic unit on this price."""
    return (
        component.keyword_rule == 'improvise'
        and component.payment_component is not None
        and component.output is not None
        and component.output.event == 'became-tapped'
    )


def _counter_domain(producer: Ability) -> str | None:
    """Both unrestricted counters and targeted responses consume the same stack objects."""
    result = producer.printed_result
    if isinstance(result, ev.ResponseOnly) and result.response.operation == 'counter':
        return result.response.kind
    if isinstance(result, ev.CounterEither):
        return 'either'
    if isinstance(result, ev.CounterAbility):
        return 'ability'
    if isinstance(result, ev.CounterSpell):
        return 'spell'
    return None


def _stack_evidence(producer: Ability, port: Endpoint, facts: dict) -> bool | None:
    """Retain the printed stack domain on every view of the same instruction."""
    from pipeline.transforms.strategy.combat_events import _identity
    from pipeline.transforms.strategy.participant_assignments import stack_ability
    from pipeline.transforms.strategy.provision_copies import stack_member

    result = producer.printed_result
    kind = facts.get('kind')
    if domain := _counter_domain(producer):
        if facts.get('counterable') is False:
            return False
        if domain != 'either':
            if kind not in (None, domain):
                return False
            facts['kind'] = kind = domain
        if kind == 'ability' and (
            not stack_ability(facts) or facts.get('is_card') is True or facts.get('destination') is not None
        ):
            return False
        if kind not in ('spell', 'ability'):
            return None if kind is None else False
    elif not isinstance(result, ev.ObjectResult):
        return True
    identity = _identity(facts.get('object'))
    acting = stack_member(producer, _identity(facts.get('stack_identity')))
    # Even a nontargeting group cannot assign the same ID to two different kinds.
    if identity and identity == acting.identity and kind and (kind != acting.kind or producer.targets):
        return False
    if kind == 'spell':
        if facts.get('ability_kind') is not None or facts.get('mana_ability') is True:
            return False
        copy, card = facts.get('copy'), facts.get('is_card')
        if any(value is not None and type(value) is not bool for value in (card, copy)):
            return False
        if copy is not None and copy is card:
            return False
        if copy is True:
            facts['is_card'] = False
        if domain and port.event == 'card-enters-graveyard':
            # The derived move is specifically the card branch of CR 701.6a.
            # Reject a copy here without denying the underlying counter.
            if facts.get('is_card') is False:
                return False
            facts['is_card'] = True
    return True if identity else None


def _card_witness(observation: Observation) -> bool | None:
    """Moving a spell copy cannot prove a card changed zones (CR 707.10, 704.5e)."""
    facts = observation.facts
    if (
        observation.event in ('card-exiled', 'card-enters-graveyard')
        and facts.get('origin') == 'stack'
        and facts.get('kind') == 'spell'
    ):
        return compare_values('eq', facts.get('is_card'), True, strict=True)
    return True


def _copy_original(graph: CompiledGraph, producer: Ability, pending: Observation) -> bool | None:
    """Bind the chosen original after the graph establishes template availability."""
    from pipeline.transforms.strategy.participant_assignments import selected_token

    result = producer.printed_result
    if not isinstance(result, ev.TokenResult):
        return None
    if isinstance(result.subject, participants.Ref):
        return selected_token(graph, producer, pending, result.subject)
    if isinstance(result.subject, participants.Object):
        return _implicit_original(producer, pending)
    return None


def _implicit_original(producer: Ability, pending: Observation) -> bool | None:
    """A shared choice has no named slot. Its original must identify the selected maker."""
    from pipeline.transforms.strategy.fragments import compile_fragment
    from pipeline.transforms.strategy.token_rules import definitions

    rule = definitions().get(producer.rule or '')
    if not rule or not rule.selection:
        return True
    evidence = pending.participants
    if evidence and evidence.edge is not producer:
        return False
    original = f'token:{producer.template}'
    checks = [
        compare_values('eq', pending.facts.get('original'), original),
        compare_values('ne', pending.facts.get('object'), original),
    ]
    # The branch already qualified the template. A supplied snapshot can
    # disqualify that survivor independently of the new token's characteristics.
    current = (pending.resolution or {}).get(original, pending.objects.get(original))
    if current is not None:
        checks.append(compile_fragment(rule.selection)(current))
        for key, expected in (('token', True), ('zone', 'battlefield')):
            if key in current:
                checks.append(compare_values('eq', current[key], expected))
        if 'controller' in current:
            controller = current['controller']
            if controller in ('you', 'opponent'):
                checks.append(controller == rule.controller)
            elif controller == 'either' or not evidence or evidence.actor in ('you', 'either'):
                checks.append(None)
            else:
                checks.append(compare_values('eq', controller, evidence.actor))
    return conjunction(checks)


def bind_pending(
    graph: CompiledGraph, producer: Ability, pending: Observation, *, payment: PaymentRoles | None = None
) -> tuple[bool | None, Observation]:
    """Bind the printed amount, subject and cause once. A proposal cannot overwrite evidence."""
    from pipeline.transforms.strategy import aftermath_rules
    from pipeline.transforms.strategy.named_counters import placement_alias

    if aftermath_rules.replaces(producer):
        return None, pending
    port = producer.output
    if port and port.event != pending.event:
        # A destination query proposes the very same move. Bind the whole
        # departure first so both names keep its selection and restrictions.
        if pending.event and producer.result_port(pending.event):
            pending = replace(pending, event=port.event)
        else:
            port = placement_alias(producer)
    facts = dict(pending.facts)
    source_id: str | None = producer.object_id
    result = producer.printed_result
    stack: bool | None = True
    if port and port.origin == 'stack':
        stack = _stack_evidence(producer, port, facts)
        if (
            producer.kind == 'spell'
            and isinstance(result, ev.ObjectResult)
            and any(guard.requirements.get('kind') == 'spell' for guard in port.guards)
        ):
            # Use the same acting occurrence as the participant check. A missing
            # identity cannot discharge an authored exclusion on the source.
            from pipeline.transforms.strategy.combat_events import _identity

            source_id = _identity(facts.get('stack_identity'))
    if (
        not port
        or port.event != pending.event
        or (port.is_battlefield_entry and facts.get('destination') not in (None, 'battlefield'))
        or pending.producer_key not in (None, producer.key)
        or pending.cause not in (None, producer.source_id)
        or pending.action not in (None, producer.source_id)
        or facts.get('source', source_id) != source_id
    ):
        return False, pending
    from pipeline.transforms.strategy import payment_evidence, payment_selection

    if CANONICAL and producer.casting:
        from pipeline.transforms.strategy.action_values import ActionValues

        use = pending.announcement
        if (
            isinstance(use, ActionValues)
            and use.owns(graph, producer)
            and payment_evidence.excluded_by_choice(producer, use)
        ):
            return False, pending

    if CANONICAL and producer.payment_component and payment is None:
        # Standalone proposals need the same identity checks as a joint price.
        # Only the internal binding path supplies reconciled roles.
        compatible, payer = payment_evidence.bind_payer(graph, producer, pending)
        if not compatible:
            return False, pending
        materials = payment_selection.bind_materials([(producer, pending)], payer=payer)
        if materials is None:
            return False, pending
        payment = payment_selection.payment_roles(materials, payer, casting=payment_evidence.cast_bound(producer))
    payer = payment.payer if payment else None
    if payment or pending.payment_roles:
        pending = replace(pending, payment_roles=payment)
    facts['source'] = source_id
    selected_price = payment_selection.selected(producer, pending)
    if selected_price:
        if payment_selection.sacrifice_x(producer):
            # The count is a constraint, not evidence of payment. The
            # complete selection must independently supply that many objects.
            expected = payment_selection.quantity(producer, pending)
            if expected is not None:
                if facts.get('x') is not None and compare_values('eq', facts['x'], expected, strict=True) is not True:
                    return False, pending
                facts['x'] = expected
        valid, bound = payment_selection.bind(producer, replace(pending, facts=facts))
        if valid is False:
            return False, pending
        facts = bound.facts
    else:
        valid = True
    obj = facts.get('object')
    checks: list[bool | None] = [
        valid,
        stack,
        True if isinstance(obj, str) and obj.strip() and obj != 'player' else None,
        None if producer.unresolved_actor else True,
    ]
    # CR 110.5b. Check the proposed creation before any replacement.
    # Deriving a token through a keyword does not change its entry defaults.
    ordinary = port.event == 'token-created' and isinstance(
        result, (ev.TokenResult, ev.KeywordEffect, ev.InvestigateResult)
    )
    tapped = producer.tapped
    if CANONICAL and ordinary and not producer.template:
        from pipeline.transforms.strategy.battle_cry import entry_facts

        if tapped is None:
            tapped = False
        if 'attacking' in facts:
            checks.append(
                compare_values('eq', facts['attacking'], entry_facts(producer).get('attacking', False), strict=True)
            )
    unearth = producer.keyword_rule == 'unearth' and port.origin == 'graveyard'
    if unearth:
        # CR 702.84a. Ownership constrains activation. Entry control belongs to the activator.
        entry = port.is_battlefield_entry
        if entry and tapped is None:
            tapped = False
        evidence = pending.participants
        seat = evidence.actor if evidence and evidence.edge is producer else None
        for field in ('object_controller',) if entry else ('object_owner', 'owner'):
            if field in facts:
                supplied = facts[field]
                actor = facts.get('actor') if supplied in ('you', 'opponent') else seat
                expected = producer.controller_on_entry(actor) if entry else actor
                checks.append(compare_values('eq', supplied, expected))
    if tapped is not None and (port.event == 'token-created' or ((CANONICAL or unearth) and port.is_battlefield_entry)):
        if facts.get('tapped') is None:
            facts['tapped'] = tapped
        else:
            checks.append(compare_values('eq', facts['tapped'], tapped, strict=True))
    # A shared selection supplies the original. The creator still controls the new token.
    # Entrant copies bind both participants through their own payment evidence.
    if ordinary and (
        producer.template or not isinstance(result, ev.TokenResult) or not isinstance(result.subject, participants.Ref)
    ):
        from pipeline.transforms.strategy.participant_assignments import (
            linked_token_target,
            token_controller,
        )

        checks.append(token_controller(producer, pending))
        if producer.template:
            checks.append(_copy_original(graph, producer, pending))
        if (
            isinstance(result, ev.TokenResult)
            and isinstance(result.subject, participants.LinkedToken)
            and result.subject.controller.via == 'controller-before-move'
        ):
            checks.append(linked_token_target(graph, producer, pending))
    if graph._cards[producer.position].get('aftermath'):
        checks.append(aftermath_rules.target_evidence(graph, producer, pending))
    if port.event == 'spell-cast' and pending.cast_payment is not None:
        from pipeline.transforms.strategy.event_evidence import CastPaymentTotal

        paid = pending.cast_payment
        if not isinstance(paid, CastPaymentTotal) or not paid.matches(
            spell=obj, cast_id=facts.get('cast_id'), caster=facts.get('caster')
        ):
            return False, pending
        facts.update(cast_id=paid.cast_id, caster=paid.caster)
    if producer.payment_component:
        checks.extend(
            payment_evidence.eligible(graph, producer, view, payer=payer)
            for view in payment_selection.views(producer, replace(pending, facts=facts))
        )
    if port.subject == 'player' and obj in ('you', 'opponent'):
        checks.append(compare_values('eq', obj, facts.get('actor')))
    if (
        port.event == 'permanent-sacrificed'
        and producer.payment_component
        and not selected_price
        and 'object_controller' in facts
    ):
        # A sacrifice needs control. Ownership alone neither grants nor precludes it.
        checks.append(compare_values('eq', facts.get('actor'), facts['object_controller']))
    improvise = _improvise_tap(producer)
    if improvise:
        # A proposed tap needs the artifact's state before payment. The
        # caster alone cannot establish control or that it is still untapped.
        checks.append(compare_values('eq', facts.get('actor'), facts.get('object_controller')))
        if facts.get('controller') is not None:
            checks.append(compare_values('eq', facts.get('actor'), facts['controller']))
        checks.append(compare_values('eq', facts.get('tapped'), False, strict=True))
        if CANONICAL or facts.get('origin') is not None:
            checks.append(compare_values('eq', facts.get('origin'), 'battlefield'))
    if port.event == 'counter-placed' or producer.counter_kind is not None:
        if port.subject != 'player' and facts.get('object_controller') is not None:
            checks.append(compare_values('eq', facts.get('actor'), facts['object_controller']))
        if producer.counter_kind is not None:
            if facts.get('counter_kind') is not None:
                checks.append(compare_values('eq', facts['counter_kind'], producer.counter_kind))
            facts['counter_kind'] = producer.counter_kind

    occurrence = replace(
        pending, cause=producer.source_id, action=producer.source_id, producer_key=producer.key, facts=facts
    )
    amount = port.amount if port.amount is not None else producer.quantity
    if CANONICAL and producer.payment_component and producer.cost and producer.cost.additional:
        possible, amount = payment_evidence.symbolic_price(graph, producer, pending)
        checks.append(possible)
    if selected_price:
        amount = payment_selection.quantity(producer, pending)
    elif amount is None and payment_evidence.fixed_unit(producer):
        amount = 1
    if producer.trigger_amount:
        proof = graph.trigger_quantity(producer, pending.trigger, occurrence)
        checks.append(proof.possible)
        amount = proof.amount
    result = producer.printed_result
    if isinstance(result, ev.InvestigateResult) and producer.investigate:
        from pipeline.transforms.strategy.action_values import ActionValues
        from pipeline.transforms.strategy.typed_guards import supply

        # Clues share the Investigate count. An offered total cannot supply
        # missing X or substitute the number of targets that actually moved.
        use = occurrence.announcement
        if not isinstance(use, ActionValues) or not use.owns(graph, producer):
            return None, occurrence
        key = f'{result.quantity.origin}.{result.quantity.property}'
        count = supply(frozenset({key}), occurrence.context()).get(key)
        if type(count) is not int:
            return None, occurrence
        amount = count
    if (isinstance(result, ev.CountedResult) and ev.is_selected_value(result.quantity)) or (
        isinstance(result, ev.TokenResult)
        and ev.is_population(result.quantity)
        and (occurrence.participants is not None or occurrence.trigger is not None)
    ):
        if occurrence.participants is None:
            return None, occurrence
        valid, amount = occurrence.participants.amount(graph, producer, occurrence)
        if valid is not True:
            return valid, occurrence
    # Check the offered price before replacements. A replacement
    # may still reduce the resulting occurrence to zero.
    minimum = payment_selection.minimum_discards(producer, pending)
    for field in ('amount', 'quantity'):
        supplied = facts.get(field)
        if supplied is None:
            continue
        if type(supplied) is not int or supplied < minimum:
            return False, pending
        if improvise and supplied != 1:
            return False, pending
        if amount is not None:
            checks.append(compare_values('eq', supplied, amount, strict=True))
        elif producer.trigger_amount:
            checks.append(None)
        else:
            amount = supplied
    if amount is not None:
        facts['amount'] = amount
        if 'quantity' in facts:
            facts['quantity'] = amount
    checks.extend((occurrence.check(port, holder=producer.object_id, producer=True), enabled(producer, occurrence)))
    from pipeline.transforms.strategy import ninjutsu
    from pipeline.transforms.strategy.action_values import bind_selection

    if CANONICAL and occurrence.participants is not None:
        from pipeline.transforms.strategy.participant_assignments import selected_target

        checks.append(selected_target(graph, producer, occurrence))
    if producer.result_port('card-exiled'):
        from pipeline.transforms.strategy.participant_assignments import exile_target

        checks.append(exile_target(graph, producer, occurrence))
    if isinstance(result, ev.ReturnToPlay):
        from pipeline.transforms.strategy.participant_assignments import return_target

        checks.append(return_target(graph, producer, occurrence))
    if producer.keyword_rule in ninjutsu.VARIANTS:
        checks.append(ninjutsu.bound_part(graph, producer, occurrence))
    return bind_selection(graph, producer, occurrence, conjunction(checks))


def _disposition(modifier: Ability):
    """Share the application rule with existing printed token multipliers."""
    assert modifier.replacement
    claim = modifier.replacement.declaration.replace
    if isinstance(claim, TokenMultiplier):
        return ev.MultiplyQuantity(kind='multiply', factor=claim.factor)
    return claim.disposition if isinstance(claim, ev.PendingReplacement) else claim


def matches_pending(modifier: Ability, producer: Ability | None, occurrence: Observation) -> bool | None:
    """Match at least one paid member, with all restrictions on the same witness."""
    from pipeline.transforms.strategy.payment_selection import views

    return cel.disjunction(_matches_member(modifier, producer, member) for member in views(producer, occurrence))


def _matches_member(modifier: Ability, producer: Ability | None, occurrence: Observation) -> bool | None:
    """An alternative resource name and its placement identify a single proposal."""
    from pipeline.transforms.strategy.named_counters import placement_alias

    if producer is None:
        # Supplied hits and their consequences have their own participants.
        player = None
        if occurrence.event == 'counter-placed' and occurrence.trigger:
            player = occurrence.trigger.facts.get('victim_type') == 'player'
        return match_modifier(modifier, occurrence, player=player)
    assert producer.output and modifier.replacement
    need = modifier.replacement.pending
    if need and need.event != occurrence.event:
        alias = placement_alias(producer)
        if (alias and {alias.event, producer.output.event} == {need.event, occurrence.event}) or (
            need.event == 'card-exiled' and producer.exile_port and occurrence.event == producer.output.event
        ):
            occurrence = replace(occurrence, event=need.event)
    match = match_modifier(modifier, occurrence, player=producer.output.subject == 'player', producer=producer.output)
    # Only resolve_damage receives the cast, source choice and remaining allowance.
    if isinstance(_disposition(modifier), ev.PreventNext):
        return conjunction((match, None))
    return match


def _prohibition(
    modifiers: Sequence[Ability], occurrence: Observation, producer: Ability | None
) -> tuple[bool | None, tuple[AbilityKey, ...]]:
    """A demonstrated prohibition takes precedence over an unresolved one."""
    possible = True
    for modifier in modifiers:
        if not isinstance(_disposition(modifier), ev.Prohibit):
            continue
        verdict = matches_pending(modifier, producer, occurrence)
        if verdict is True:
            return False, (modifier.key,)
        if verdict is None:
            possible = None
    return possible, ()


def payment_permission(
    graph: CompiledGraph,
    effect: Ability,
    occurrence: Observation,
    modifiers: Sequence[Ability],
    proposals: Sequence[Observation],
) -> tuple[bool | None, tuple[AbilityKey, ...]]:
    """Check the right to propose the price, independently of what survives.

    An operation on self can use the printed holder. A selected payment
    needs its own proposal, never the object receiving the effect. Each
    proposal names its exact graph component. Distinct Improvise taps
    can share one component, but cannot span casts. Do not assume affordability.
    """
    from pipeline.transforms.strategy import payment_evidence, payment_selection
    from pipeline.transforms.strategy.event_evidence import Observation
    from pipeline.transforms.strategy.named_counters import placement_alias

    if not effect.payment_id or effect.payment_component:
        return not proposals, ()
    components = {p.key: p for p in graph.payment_components if p.payment_id == effect.payment_id}
    supplied: dict[AbilityKey, list[Observation]] = {key: [] for key in components}
    tapped: set[str] = set()
    for proposal in proposals:
        key = proposal.producer_key
        if key is None or key not in components:
            return False, ()
        if _improvise_tap(components[key]):
            obj = payment_selection.unit_object(components[key], proposal)
            if isinstance(obj, str) and obj.strip():
                if obj in tapped:
                    return False, ()
                tapped.add(obj)
        elif supplied[key]:
            return False, ()
        supplied[key].append(proposal)

    payer = None
    if CANONICAL and effect.kind == 'activated':
        uses = [(effect, occurrence)]
        uses.extend((edge, item) for key, edge in components.items() for item in supplied[key])
        compatible, payer, choice = payment_evidence.bind_activation(graph, uses)
        if not compatible:
            return False, ()
        if choice is not None:
            # The choice can be attached to the result or a sibling price.
            # Bind it before projecting named slots or counting any members.
            for key, edge in components.items():
                if payment_selection.sacrifice_x(edge):
                    supplied[key] = [
                        payment_evidence.with_activation_choice(graph, edge, item, choice) for item in supplied[key]
                    ]
    casting = (
        payment_evidence.cast_bound(effect) or any(map(payment_evidence.cast_bound, components.values()))
        if CANONICAL
        else effect.casting or any(p.keyword_rule == 'bargain' or _improvise_tap(p) for p in components.values())
    )
    if casting:
        from pipeline.transforms.strategy.action_values import ActionValues

        # Only an announcement bound to this result or its own component
        # can supply a cast identity. A sibling result cannot pay the price.
        choices = []
        for edge in (effect, *components.values()):
            for item in (occurrence,) if edge is effect else supplied[edge.key]:
                use = item.announcement
                if isinstance(use, ActionValues) and use.identity_field == 'cast_id' and use.owns(graph, edge):
                    choices.append(use)
        spell = occurrence.facts.get('object') if occurrence.event == 'spell-cast' else effect.object_id
        identity = payment_evidence.cast_identity(spell, occurrence, proposals, choices)
        if identity is None:
            return False, ()
        payer = identity.caster if CANONICAL else None
    elif CANONICAL and effect.kind != 'activated':
        # A resolution offer can identify a payer independently of a cast.
        compatible, payer = payment_evidence.payment_seat(proposals)
        if not compatible:
            return False, ()
    if not graph.complete_payment(effect.payment_id, tuple(components.values())):
        return None, ()
    materials = payment_selection.bind_materials(
        [(edge, item) for key, edge in components.items() for item in supplied[key]], payer=payer
    )
    if materials is None:
        return False, ()
    roles = payment_selection.payment_roles(materials, payer, casting=bool(casting)) if CANONICAL else None
    possible = True
    for key, component in components.items():
        port = component.output
        assert port
        alias = placement_alias(component)
        events = {port.event, alias.event if alias else port.event}
        bans = [
            m
            for m in modifiers
            if m.replacement
            and m.replacement.pending
            and m.replacement.pending.event in events
            and isinstance(_disposition(m), ev.Prohibit)
        ]
        contributions = supplied[key]
        if not contributions:
            if not bans:
                continue
            # A ban cannot require a payment Event the announced route excludes.
            if CANONICAL and component.cost and component.cost.additional:
                selected, _ = payment_evidence.symbolic_price(graph, effect, occurrence)
                if selected is False:
                    continue
            if port.subject not in ('self', 'player') or port.actor == 'either':
                possible = None
                continue
            player = port.subject == 'player'
            recipient = port.actor if player else component.object_id
            facts = {'object': recipient, 'actor': port.actor, 'origin': port.origin}
            objects = occurrence.objects
            if not player:
                facts['object_controller'] = port.actor
                if recipient not in objects and not component.holder:
                    objects = {**objects, recipient: graph._cards[component.position]}
            contributions = [Observation(port.event, facts, objects)]
        for proposal in contributions:
            if CANONICAL and component.cost and component.cost.additional:
                proposal = payment_evidence.with_choice(graph, effect, occurrence, component, proposal)
            proposal = payment_selection.with_materials(component, proposal, materials)
            valid, receipt = graph._bind_pending(component, proposal, payment=roles)
            if valid is False:
                return False, ()
            if valid is None:
                possible = None
                continue
            allowed, blocked = _prohibition(bans, receipt, component)
            if blocked:
                return False, blocked
            if allowed is None:
                possible = None
    from pipeline.transforms.strategy import ninjutsu

    if effect.keyword_rule in ninjutsu.VARIANTS and occurrence.event == 'creature-enters-battlefield':
        possible = conjunction((possible, ninjutsu.pending_payment(effect, occurrence, proposals)))
    return possible, ()


def unresolved_result(producer: Ability | None, pending: Observation, modifiers: Sequence[Ability]) -> str | None:
    """An incomplete proposal leaves a destination open only under a compatible substitution."""
    for modifier in modifiers:
        change = _disposition(modifier)
        if (
            isinstance(change, ev.Substitute)
            and isinstance(change.result, ev.ObjectResult)
            and matches_pending(modifier, producer, pending) is not False
        ):
            return change.result.event
    return None


def distinct_modifiers(modifiers: Sequence[Ability]) -> bool:
    """CR 614.5. A rule gets one opportunity per event, even after the amount changes."""
    return len(modifiers) < 2 or len({m.key for m in modifiers}) == len(modifiers)


def apply_pending(producer: Ability | None, pending: Observation, modifiers: Sequence[Ability]) -> ReplacementOutcome:
    """Evaluate a caller's proposed order on the current batch, without searching for one."""
    if not distinct_modifiers(modifiers):
        return ReplacementOutcome(producer, pending, None, False, (), 'rejected')
    permitted, blocked = _prohibition(modifiers, pending, producer)
    if permitted is None:
        possible = unresolved_result(producer, pending, modifiers)
        return ReplacementOutcome(producer, pending, None, None, (), 'unknown', unresolved_result=possible)
    if not permitted:
        return ReplacementOutcome(producer, pending, None, False, blocked, 'prohibited')

    applied: tuple[AbilityKey, ...] = ()
    current = pending
    for modifier in modifiers:
        change = _disposition(modifier)
        if isinstance(change, ev.Prohibit):
            continue
        if current.facts.get('amount') == 0:
            break
        match = matches_pending(modifier, producer, current)
        if match is False:
            continue
        if match is None:
            possible = unresolved_result(producer, current, modifiers)
            return ReplacementOutcome(producer, pending, None, True, applied, 'unknown', unresolved_result=possible)
        if isinstance(change, (ev.AdjustQuantity, ev.MultiplyQuantity)):
            amount = current.facts.get('amount')
            if amount is None:
                return ReplacementOutcome(producer, pending, None, True, applied, 'unknown')
            n = (
                cel.adjust(amount, change.delta)
                if isinstance(change, ev.AdjustQuantity)
                else cel.scale(amount, change.factor)
            )
            facts = {**current.facts, 'amount': n}
            if 'quantity' in facts:
                facts['quantity'] = n
            current = replace(current, facts=facts)
        elif isinstance(change, ev.Substitute) and isinstance(change.result, ev.ObjectResult):
            event = change.result.event
            current = replace(current, event=event, facts={**current.facts, 'destination': RESULT_ZONE[event]})
            allowed, blocked = _prohibition(modifiers, current, producer)
            if allowed is not True:
                return ReplacementOutcome(
                    producer,
                    pending,
                    None,
                    True,
                    (*applied, modifier.key, *blocked),
                    'substituted' if blocked else 'unknown',
                    unresolved_result=None if blocked else current.event,
                )
        else:
            # Entry copies require a separate election and an eligible original.
            # A verified damage receipt requires the damage-specific rules.
            return ReplacementOutcome(producer, pending, None, True, applied, 'unknown')
        applied = (*applied, modifier.key)
    observed = None if current.facts.get('amount') == 0 else replace(current, facts=dict(current.facts), completed=True)
    return ReplacementOutcome(
        producer,
        pending,
        observed,
        True,
        applied,
        'substituted' if pending.event != current.event else 'modified' if applied else 'unchanged',
    )


def _applied_move(graph: CompiledGraph, outcome: ReplacementOutcome) -> str | None:
    """Only an applied substitution can change which move a listener sees."""
    from pipeline.transforms.strategy import aftermath_rules

    if outcome.producer and outcome.producer.key in outcome.applied and aftermath_rules.replaces(outcome.producer):
        return 'card-exiled'
    for modifier in graph.modifiers:
        if modifier.key in outcome.applied:
            change = _disposition(modifier)
            if isinstance(change, ev.Substitute) and isinstance(change.result, ev.ObjectResult):
                return change.result.event
    return None


def _same_stack_occurrence(proposed: Observation, seen: Observation) -> bool:
    """A zone change preserves the stack member's identity, kind and copy evidence."""
    before, after = dict(proposed.facts), dict(seen.facts)
    if zone := RESULT_ZONE.get(seen.event):
        before['destination'] = zone
        if after.get('destination') is None:
            after['destination'] = zone
    return before == after


def matches_outcome(graph: CompiledGraph, listener: Ability, outcome: ReplacementOutcome) -> bool | None:
    """Bind listener guards to the changed facts without rechecking a displaced amount."""
    from pipeline.transforms.strategy.conditional_edges import candidate_events
    from pipeline.transforms.strategy.named_counters import placement_alias
    from pipeline.transforms.strategy.payment_selection import views
    from pipeline.transforms.strategy.trigger_links import matches_trigger

    if outcome.proposed.event in ('damage-dealt', 'combat-damage-dealt'):
        from pipeline.transforms.strategy.damage_rules import matches

        return matches(graph, listener, outcome)
    if outcome.producer is None:
        return False
    source, need = outcome.producer, listener.trigger
    port = source.output
    if not need or not port or not compatible(source, listener):
        return False
    if (
        outcome.proposed.completed
        or outcome.proposed.producer_key != source.key
        or outcome.proposed.cause != source.source_id
    ):
        return False
    seen = outcome.observed
    substitute = _applied_move(graph, outcome) if outcome.applied else None
    if seen is not None and (
        not seen.completed
        or seen.producer_key != source.key
        or seen.cause != source.source_id
        or seen.facts.get('object') != outcome.proposed.facts.get('object')
        or seen.event != (substitute or outcome.proposed.event)
        or (port.origin == 'stack' and not _same_stack_occurrence(outcome.proposed, seen))
    ):
        return False
    if CANONICAL and source.payment_component and seen is not None:
        # A valid receipt for the same ability can describe a different
        # payment. Derive the permitted changes from the exact proposal.
        modifiers = {edge.key: edge for edge in graph.modifiers} if outcome.applied else {}
        if any(key not in modifiers for key in outcome.applied):
            return False
        proven = apply_pending(source, outcome.proposed, [modifiers[key] for key in outcome.applied])
        from pipeline.transforms.strategy.payment_receipts import same_evidence

        if proven != outcome or not same_evidence(proven.observed, seen):
            return False
    witness = source.result_port(need.event)
    if not matches_trigger(source, listener, witness or port, listener.trigger_from):
        return False
    if (port.subject == 'player') != (need.subject == 'player'):
        return False
    if seen is None:
        if outcome.status != 'unknown':
            return False
        if substitute:
            # A prohibition on the substitute cannot revive the displaced move (CR 614.6).
            return None if need.event == substitute else False
        alias = placement_alias(source)
        if witness or need.event in candidate_events(port) or (alias and need.event == alias.event):
            return None
        if need.event == outcome.unresolved_result:
            return None
        return False
    # Authenticate the complete receipt before projecting it. A view may
    # only witness the listener, never stand in for the original payment.
    return cel.disjunction(
        _matches_survivor(graph, source, listener, outcome.proposed, member) for member in views(source, seen)
    )


def _matches_survivor(
    graph: CompiledGraph, source: Ability, listener: Ability, proposed: Observation, seen: Observation
) -> bool | None:
    from pipeline.transforms.strategy.conditional_edges import candidate_events, event_accepts
    from pipeline.transforms.strategy.named_counters import placement_alias

    port, need = source.output, listener.trigger
    assert port and need
    eligible = True
    original = True
    if seen.event == port.event == 'token-created':
        # Replacements currently change the number of these tokens, never the
        # verified creator or entry state. A listener may ask for their side.
        if any(seen.facts.get(k) != proposed.facts.get(k) for k in ('actor', 'object_controller', 'tapped')):
            return False
        if source.template and (
            seen.participants is not proposed.participants
            or any(seen.facts.get(k) != proposed.facts.get(k) for k in ('original', 'token'))
        ):
            return False
        if source.template:
            for receipt in (proposed, seen):
                if receipt.action != source.source_id or receipt.facts.get('source') != source.object_id:
                    return False
            original = _copy_original(graph, source, proposed)
        actor = seen.facts.get('actor')
        if (
            actor in ('you', 'opponent')
            and seen.participants
            and seen.participants.edge is source
            and isinstance(source.printed_result, ev.TokenResult)
            and (source.template or not isinstance(source.printed_result.subject, participants.Ref))
        ):
            seen = replace(seen, facts=seen.facts | {'object_controller': actor})
    if seen.event == port.event and port.is_battlefield_entry and need.event in BATTLEFIELD_ENTRY_EVENTS:
        # A face-down entrant has no printed triggers. Other observers still see its entry.
        if (
            seen.event in FACE_DOWN_ENTRIES
            and listener.holder is None
            and listener.granted_by is None
            and seen.facts.get('object') == listener.object_id
        ):
            return False
        # The discovery index specializes self entry to the printed face.
        # A resolved occurrence uses the type restriction on its actual trigger.
        if need.subject == 'self' and listener.route_index is not None:
            from pipeline.transforms.strategy.ability_contract import Trigger, TriggeredAbility

            action = listener.declaration
            if isinstance(action, TriggeredAbility) and 0 <= listener.route_index < len(action.triggers):
                route = action.triggers[listener.route_index]
                if isinstance(route, Trigger) and route.match.event == 'permanent-enters-battlefield':
                    need = need.model_copy(update={'event': route.match.event})
        seen, eligible = _entry_view(seen, need)
    elif seen.event != need.event:
        alias = placement_alias(source)
        if (alias and {alias.event, port.event} == {seen.event, need.event}) or (
            seen.event == port.event and source.result_port(need.event)
        ):
            seen = replace(seen, event=need.event)
        elif seen.event == port.event and need.event in candidate_events(port):
            # A secondary port has the same participant. Keep entry and type
            # checks, and never project from the displaced operation.
            obj = seen.facts.get('object')
            subject = seen.objects.get(obj, {}) if isinstance(obj, str) else {}
            eligible = event_accepts(port.event, subject, need.event, token=seen.facts.get('token'))
            seen = replace(seen, event=need.event)
        else:
            return False
    bound = replace(seen, action=listener.source_id)
    return conjunction((original, eligible, _card_witness(bound), bound.check(need, holder=listener.object_id)))
