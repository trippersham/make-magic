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
    from pipeline.transforms.strategy.casting_payments import Assessment
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph
    from pipeline.transforms.strategy.delayed_draws import Upkeep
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
        if isinstance(result, ev.ReplacementRemoval):
            # CR 122.1c. The guard proves eligibility. It cannot supply the removal instruction.
            kind = result.counter_kind
            if not command.removesuffix('.').endswith(f' and remove a {kind.casefold()} counter from it'):
                raise ValueError('Cite removal of one matching counter from the damage recipient')
            if not any(
                g.slot == 'object'
                and g.snapshot == 'objects'
                and g.requirements.get('counter_kind') == kind
                and g.program
                and ('event.counter_count', '>', 0) in g.program.mandatory
                for g in port.guards
            ):
                raise ValueError('Require a positive balance of the removed kind on the damage recipient')
        elif isinstance(result, ev.ReplacementPlacement):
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
        if source.branch in outcome.after:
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
    values: list[tuple[int, ev.Effect]],
    copies: list[tuple[int, ev.TokenResult]],
    text: str,
    *,
    original: str = 'self',
) -> dict[int, int]:
    """Match one later copy relationship to its exact token in this route.

    A direct reference identifies the holder or the selected original. A token descriptor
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
            and _direct_reference(relation.original, original)
            and relation.line in (None, token.line)
            and not relation.result_id
            and not relation.mode
            and not relation.check
            and not relation.payment
            # A redundant success citation must identify the same creation
            # as the named child, never an alternative action.
            and (
                not relation.after
                or (CANONICAL and len(relation.after) == 1 and relation.after[0].origin == token.result_id)
            )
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


def ordinary_self(edge: Ability) -> bool:
    """The holder is the template. The new token belongs to the resolving actor."""
    result = edge.printed_result
    return bool(
        CANONICAL
        and not edge.replacement
        and isinstance(result, ev.TokenResult)
        and result.rule == 'copy'
        and _direct_reference(result.subject, 'self')
        and edge.output
        and edge.output.event == 'token-created'
        and edge.output.token_type
    )


def copied_source(edge: Ability) -> int | AbilityKey | None:
    """Resolve the original holder of a shared Myriad rule or a verified self-copy."""
    if edge.keyword_rule == 'myriad' and edge.output and edge.output.event == 'token-created':
        return edge.holder if edge.holder is not None else edge.position
    result = edge.printed_result
    if (
        isinstance(result, ev.TokenResult)
        and result.rule == 'copy'
        and ((edge.replacement and edge.replacement.role == 'replacement') or ordinary_self(edge))
    ):
        if edge.replacement and _direct_reference(result.subject, 'self'):
            return edge.holder if edge.holder is not None else edge.position
        if edge.declaration and edge.result_index is not None:
            linked = copy_receipts(
                list(enumerate(edge.declaration.effects)), [(edge.result_index, result)], edge.evidence
            )
            if edge.result_index in linked:
                return edge.holder if edge.holder is not None else edge.position
    return None


def _copy_fields(card: dict) -> dict:
    """Share intrinsic characteristics between replacement and ordinary self-copies."""
    type_line = card.get('type_line')
    if not isinstance(type_line, str) or not type_line.strip():
        raise ValueError('A copy needs the intrinsic type of its source')

    def stat(name):
        raw = card.get(name)
        return int(raw) if isinstance(raw, (str, int)) and re.fullmatch(r'-?[0-9]+', str(raw)) else None

    return {
        'token_type': type_line,
        'token_colors': card.get('colors'),
        'token_power': stat('power'),
        'token_toughness': stat('toughness'),
    }


def ordinary_self_copy(
    action: ac.TriggeredAbility, value: ev.TokenResult, ordinal: int, card: dict, text: str
) -> tuple[Endpoint, int]:
    """Bind an explicitly linked self-copy without inventing a replacement or another token."""
    from pipeline.transforms.strategy.ability_selection import population_test

    receipts = copy_receipts(list(enumerate(action.effects)), [(ordinal, value)], text)
    link = receipts.get(ordinal)
    if (
        link is None
        or not action.effects[link].after
        or action.effects[link].optional is not False
        or not _direct_reference(value.subject, 'self')
        or len(action.triggers) != 1
        or sum(isinstance(e, ev.TokenResult) and e.rule == 'copy' for e in action.effects) != 1
        or action.payments
        or action.choices
        or action.created_by
        or action.source_clause
        or value.quantity != 1
        or value.optional is not False
        or value.mode
        or value.payment
        or value.line not in (None, action.line)
        or value.guards
        or value.after
        or value.requires
        or (value.check and not population_test(value))
        or bool(value.conditions) != bool(value.check)
        or len(value.conditions) > 1
    ):
        raise RuleViolation(
            'Expected one directly linked self-copy',
            code='copy-template-unsupported',
            expected='One ordinary creation with a direct self reference and its own successful result.',
            observed=f'link={link}',
        )
    return Endpoint(event='token-created', subject='created', actor='you', fragment='', **_copy_fields(card)), link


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

    output = template.output.model_copy(update=_copy_fields(card))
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
        if CANONICAL:
            from pipeline.transforms.strategy.conditional_edges import _self_entry

            trigger = _self_entry(trigger, card)
        expected_entry = Endpoint(event='creature-enters-battlefield', subject='self', actor='you', fragment='')
        if (
            action.created_by
            or action.missing_trigger
            or len(action.triggers) != 1
            or not isinstance(entry := action.triggers[0], ac.Trigger)
            or entry.same_as
            or trigger is None
            or trigger.model_dump() != expected_entry.model_dump()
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
    """Unqualified object selectors include permanents of any type and entrants (CR 109.2, 122.6)."""
    if port.origin is not None or port.subject == 'player':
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


def _same_seat(left: object, right: object) -> bool | None:
    """Relative sides and named seats are separate frames without a shared anchor."""
    if left in ('either', 'player') or right in ('either', 'player'):
        return None
    if (left in ('you', 'opponent')) != (right in ('you', 'opponent')):
        return None
    return compare_values('eq', left, right)


def modifier_controller(modifier: Ability, observation: Observation) -> str | None:
    """Static rules follow their holder. A resolved shield keeps its original scope."""
    if modifier.kind is not None:
        return 'you'
    # Unqualified observations already use the modifier's frame. An explicit
    # unresolved controller cannot establish either side.
    side = observation.objects.get(modifier.object_id, {}).get('controller', 'you')
    return side if side in ('you', 'opponent') else None


def _modifier_view(modifier: Ability, observation: Observation) -> Observation:
    """Translate damage and placement roles for one check, leaving the receipt in the caller's frame."""
    from pipeline.transforms.strategy.targeting import relative

    side = modifier_controller(modifier, observation)
    if side == 'you':
        return observation
    facts = observation.facts.copy()
    for key in ('actor', 'object_controller', 'controller', 'dealer_controller'):
        if facts.get(key) in ('you', 'opponent'):
            facts[key] = relative(facts[key], True) if side else None
    return replace(observation, facts=facts)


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
    arrival = observation.trigger
    if (
        observation.event == port.event == 'counter-placed'
        and observation.facts.get('destination') == 'battlefield'
        and arrival is not None
        and arrival.event in (*BATTLEFIELD_ENTRY_EVENTS, *FACE_DOWN_ENTRIES)
        and arrival.facts.get('destination') in (None, 'battlefield')
        and arrival.facts.get('object') == observation.facts.get('object')
    ):
        # CR 122.6, 614.12. Initial counters belong to the prospective
        # permanent. Keep the placement's own facts, cause and other objects.
        observation, entry = _entry_view(replace(observation, event=arrival.event), port)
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
    if damage or port.event == 'counter-placed':
        bound = _modifier_view(modifier, bound)
    elif CANONICAL and port.event == 'token-created' and modifier.kind is None:
        # CR 614.4. A static modifier must be present before creation. Its
        # controller can differ from the controller of the producing action.
        holder = observation.objects.get(modifier.object_id, {})
        if 'zone' in holder:
            entry = compare_values('eq', holder['zone'], 'battlefield')
        controller = holder.get('controller', 'you')
        if controller in ('you', 'opponent'):
            bound = _modifier_view(modifier, bound)
        else:
            recipient = observation.facts.get('object_controller')
            same = _same_seat(controller, recipient)
            actor = None if same is None else 'you' if same else 'opponent'
            bound = replace(bound, facts={**bound.facts, 'actor': actor})
    zone = _counter_zone(port, bound) if port.event == 'counter-placed' else True
    verdict = conjunction((amount, zone, entry, _card_witness(bound), bound.check(pending, holder=modifier.object_id)))
    if (
        CANONICAL
        and damage
        and verdict is not False
        and isinstance(change := _disposition(modifier), ev.ConditionalMultiply)
    ):
        from pipeline.transforms.strategy.collection_evidence import graveyard_condition

        # Membership and ownership use the original frame, before translating the dealer guard.
        owner = modifier_controller(modifier, observation)
        verdict = conjunction((verdict, graveyard_condition(change.condition, modifier, observation, owner)))
    if (
        damage
        and verdict is not False
        and isinstance(change := _disposition(modifier), ev.Prevent)
        and isinstance(change.result, ev.ReplacementRemoval)
    ):
        from pipeline.transforms.strategy.damage_rules import counter_balance

        if player:
            return False
        # An inconsistent recipient snapshot cannot prove the guard, even on a direct eligibility query.
        balance = counter_balance(bound, change.result.counter_kind)
        verdict = conjunction((verdict, compare_values('gt', balance, 0)))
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


def retain_mana(modifier: Ability, packet: ManaPacket, *, during_combat: bool | None = None) -> ManaPacket | None:
    """Check unspent loss. For firebending, supply the producing key and its own combat window."""
    if modifier.keyword_rule == 'firebending':
        from pipeline.transforms.strategy.keyword_rules import _numbered_rules

        # CR 702.189a protects only the remaining units of the attack packet.
        # Its duration belongs to the verified production, independent of a recoloring rule.
        effect = _numbered_rules()['firebending']['effect']
        if (
            during_combat is True
            and packet.operation == 'unspent-mana-loss'
            and packet.id == str(modifier.key)
            and modifier.trigger
            and modifier.trigger.event == 'creature-attacks'
            and modifier.output
            and modifier.output.event == 'mana-produced'
            and modifier.output.actor == packet.actor
            and modifier.conditions == tuple(effect['conditions'])
            and modifier.production
            and modifier.production.symbol == effect['symbol']
            and modifier.quantity
            and 0 < len(packet.units) <= modifier.quantity
            and all(unit == modifier.production.symbol for unit in packet.units)
        ):
            return replace(packet, operation='retained')
        return None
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
    if CANONICAL and (claim.changes or claim.creature_changes or claim.entry):
        # Only CompiledGraph.copy_entry can bind the typed projection to a holder.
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
    returned: ReplacementOutcome | None = None
    cast: Assessment | None = None

    def precedes_spell_resolution(self, cast_id: str | None) -> bool | None:
        """Does this spell's own cast trigger precede resolution of the specified cast?

        The bound proposal identifies the trigger even if its effect is declined
        or countered. Neither the trigger nor the spell is assumed to resolve.
        """
        from pipeline.transforms.strategy.combat_events import _identity

        edge, proposal = self.producer, self.proposed
        if edge is None:
            return None
        trigger = edge.trigger
        if edge.kind != 'triggered' or not trigger or (trigger.event, trigger.subject) != ('spell-cast', 'self'):
            return False
        cast = proposal.trigger
        if not cast or not proposal.producer_key or not proposal.action or not proposal.cause:
            return None
        identity = _identity(cast.facts.get('cast_id'))
        return conjunction(
            (
                proposal.producer_key == edge.key,
                proposal.action == proposal.cause == edge.source_id,
                proposal.participants is None or proposal.participants.edge is edge,
                cast.action in (None, edge.source_id),
                cast.check(trigger, holder=edge.object_id),
                compare_values('eq', identity, _identity(cast_id)),
                compare_values('eq', identity, proposal.facts.get('cast_id', identity)),
                compare_values('ne', identity, _identity(proposal.facts.get('stack_identity'))),
            )
        )

    def excludes_resolution(self, stack_identity: str | None) -> bool | None:
        """CR 701.6a. Does this response rule out this particular stack object's result?

        A failed counter does not establish that its target resolved. Payments
        already made and separately triggered abilities retain their own evidence.
        """
        from pipeline.transforms.strategy.combat_events import _identity

        edge, seen = self.producer, self.observed
        if edge is None or _counter_domain(edge) is None or not _identity(stack_identity):
            return None
        if seen is None:
            return False if self.permitted is False else None
        if (
            not seen.completed
            or self.permitted is not True
            or seen.event not in ('ability-countered', 'spell-countered', 'spell-or-ability-countered')
            or seen.event != self.proposed.event
            or self.proposed.completed
            or seen.producer_key != edge.key
            or self.proposed.producer_key != edge.key
            or seen.cause != edge.source_id
            or self.proposed.cause != edge.source_id
            or seen.facts.get('object') != self.proposed.facts.get('object')
            or not _preserves_offer(self.proposed, seen, edge)
        ):
            return None
        return compare_values('eq', _identity(seen.facts.get('object')), stack_identity)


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
    if isinstance(result, (ev.CounterSpell, ev.CounterUnlessPaid)):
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
    elif isinstance(result, ev.SpellCopy):
        # CR 707.10. The new spell has its own stack identity and was
        # never cast. A permanent spell copy only becomes a token on entry.
        for field, expected in (
            ('kind', 'spell'),
            ('cast', False),
            ('token', False),
            ('copy', True),
            ('is_card', False),
        ):
            if facts.get(field) is not None and compare_values('eq', facts[field], expected, strict=True) is not True:
                return False
            facts[field] = expected
        kind = 'spell'
    elif not isinstance(result, ev.ObjectResult):
        return True
    identity = _identity(facts.get('object'))
    acting = stack_member(producer, _identity(facts.get('stack_identity')))
    # Even a nontargeting group cannot assign the same ID to two different kinds.
    if (
        identity
        and identity == acting.identity
        and kind
        and (kind != acting.kind or producer.targets or isinstance(result, ev.SpellCopy))
    ):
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
        # CR 701.6a. Check a claimed destination only for an ordinary spell
        # card. A replacement or destination guard governs its own move.
        if (
            domain
            and card is True
            and port.event in ('spell-countered', 'spell-or-ability-countered')
            and producer.replacement is None
            and port.destination is None
            and facts.get('destination') not in (None, 'graveyard')
            and not any('event.destination' in guard.names for guard in port.guards)
        ):
            return False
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


def _return_attachment(
    graph: CompiledGraph, producer: Ability, entry: Observation, result: ev.ReturnToPlay
) -> bool | None:
    """Use the selected card's enchant clauses and the recipient's current characteristics."""
    from pipeline.transforms.strategy.attachment_roles import entering_attached
    from pipeline.transforms.strategy.combat_events import _identity
    from pipeline.transforms.strategy.fragments import compile_fragment

    obj = _identity(entry.facts.get('object'))
    if not obj:
        return None
    is_aura = compile_fragment('t:aura')
    current = is_aura((entry.resolution or {}).get(obj, {}))
    if current is None:
        # An earlier face can establish the need for a check, never its outcome.
        if 'recipient' in entry.facts or 'attached_to' in entry.facts or is_aura(entry.objects.get(obj, {})):
            return None
        return True
    if not current:
        return True
    holder = obj
    evidence, ref = entry.participants, result.subject
    if evidence and evidence.edge is producer and isinstance(ref, participants.Ref) and isinstance(ref.origin, str):
        # An occurrence can have a different identity from its printed position.
        selected = evidence.assignments.get(ref.origin, ())
        for member in selected:
            if member.identity == obj and member.position is not None:
                holder = str(member.position)
                break
    if not any(a.object_id == holder and a.property_name == 'enchant' for a in graph.abilities):
        return None
    return entering_attached(graph, entry, holder=holder)


def _linked_choice(graph: CompiledGraph, producer: Ability, entry: Observation) -> bool | None:
    """An attachment must follow its own creation or the selection of its linked return."""
    from pipeline.transforms.strategy.provision_auras import linked_return

    if CANONICAL:
        suppliers = graph.dependency_roles(producer).get('subject', ())
        if None in suppliers:
            return None
        tokens = {f'token:{s.key}' for s in suppliers if s and s.result_port('token-created')}
        if tokens:
            # Token status alone cannot establish which action created the bearer.
            bearer = entry.facts.get('object')
            if not graph.is_token_identity(bearer):
                return None
            return bearer in tokens
    evidence = entry.participants
    if not evidence or not (move := linked_return(graph, producer)):
        return True
    result = move.printed_result
    if not isinstance(result, ev.ReturnToPlay) or not isinstance(result.subject, participants.Ref):
        return True
    ref = result.subject
    if ref.via or not isinstance(ref.origin, str) or not move.single_target:
        return True
    if evidence.edge is not producer and evidence.edge is not move:
        return False
    if ref.origin not in evidence.assignments:
        return None
    if len(evidence.assignments[ref.origin]) != 1:
        return False
    return compare_values('eq', evidence.assignments[ref.origin][0].identity, entry.facts.get('object'))


def _ward_grant(graph: CompiledGraph, ward: Ability, target: Observation) -> bool | None:
    """A continuous grant must cover this holder when targeted, even if it ends before resolution."""
    if not ward.granted_by:
        return True
    grant = next((a for a in graph.abilities if a.key == ward.granted_by), None)
    if not grant or not grant.output or grant.key in graph._withheld:
        return None
    source = target.objects.get(grant.object_id, {})
    holder = target.objects.get(ward.object_id, {})
    controller = target.facts.get('object_controller', holder.get('controller'))
    origin = target.facts.get('origin', holder.get('zone'))
    checks = [
        compare_values('eq', source.get('zone'), 'battlefield'),
        _same_seat(source.get('controller'), controller),
    ]
    if controller in ('you', 'opponent'):
        checks.append(compare_values('ne', controller, target.facts.get('actor')))
    if 'controller' in holder:
        checks.append(_same_seat(holder['controller'], controller))
    if 'zone' in holder:
        checks.append(compare_values('eq', holder['zone'], origin))
    # Evaluate the selector in the issuer's frame. The targeting action's
    # actor and source are independent of the grant's participants.
    facts = {
        'source': grant.object_id,
        'object': ward.object_id,
        'actor': grant.output.actor,
        'origin': origin,
        'token': target.facts.get('token', holder.get('token')),
        'source_controller': source.get('controller'),
        'object_controller': controller,
    }
    view = replace(target, event=grant.output.event, facts=facts, resolution=None)
    checks.append(view.check(grant.output, holder=grant.object_id, producer=True))
    return conjunction(checks)


def _ward_counter(graph: CompiledGraph, ward: Ability, pending: Observation, facts: dict) -> bool | None:
    """CR 702.21a. Only the unpaid response needs a counterable spell or ability."""
    checks = [compare_values('eq', facts.get('paid'), False, strict=True)]
    if not pending.trigger or not ward.trigger:
        return conjunction((*checks, None))
    incoming = pending.trigger.facts
    checks.append(_ward_target(graph, ward, pending.trigger, facts.get('object'), facts))
    for evidence in (incoming, facts):
        if 'counterable' in evidence:
            checks.append(compare_values('eq', evidence['counterable'], True, strict=True))
    if 'counterable' not in incoming and 'counterable' not in facts:
        checks.append(None)
    return conjunction(checks)


def _ward_target(graph: CompiledGraph, ward: Ability, target: Observation, stack: object, facts: dict) -> bool | None:
    """A price and a counter attempt concern the same targeting action."""
    if not ward.trigger:
        return None
    incoming = target.facts
    checks = [
        target.completed,
        target.check(ward.trigger, holder=ward.object_id),
        incoming.get('kind') not in ('player', 'spell', 'ability'),
        compare_values('eq', stack, incoming.get('stack_identity')),
        _ward_grant(graph, ward, target),
    ]
    # A slot can identify a target without a snapshot. A supplied card
    # must agree with that slot, even when its effective types change.
    if not ward.holder and ward.object_id in target.objects:
        holder = target.objects[ward.object_id]
        checks.append(compare_values('eq', holder.get('oracle_id'), graph.sources[ward.position].oracle_id))
    kind = ward.mode or facts.get('kind')
    if 'targeting_kind' in incoming:
        checks.append(compare_values('eq', incoming['targeting_kind'], kind))
    if incoming.get('targeting_cast') is True:
        checks.append(kind == 'spell')
    # A redirector does not supply the original action's ability kind.
    if target.producer_key and not incoming.get('redirected'):
        source = next((a for a in graph.abilities if a.key == target.producer_key), None)
        if not source:
            checks.append(None)
        else:
            checks.append(target.action in (None, source.source_id))
            checks.append(incoming.get('targeting_source', source.object_id) == source.object_id)
            if source.kind in ('activated', 'triggered', 'delayed', 'loyalty'):
                checks.append(kind == 'ability')
                if 'ability_kind' in facts:
                    actual = 'activated' if source.kind == 'loyalty' else source.kind
                    checks.append(compare_values('eq', facts['ability_kind'], actual))
            elif source.kind == 'spell':
                checks.append(kind == 'spell')
    return conjunction(checks)


def ward_payment(graph: CompiledGraph, ward: Ability, price: Observation, modifiers: Sequence[Ability]) -> bool | None:
    """CR 702.21a, 614.17b. The targeting opponent must be able to receive the full price."""
    from pipeline.transforms.strategy.corpus_triggers import TERMS, ward_poison

    if ward.keyword_rule != 'ward' or not ward.output or ward.output.event not in TERMS['Ward']:
        return False
    count = ward_poison(ward)
    if count is None:
        return None
    if price.completed or price.event != 'counter-placed' or not distinct_modifiers(modifiers):
        return False
    target = price.trigger
    facts = {'amount': count, 'counter_kind': 'poison', 'source': ward.object_id, **price.facts}
    # The resolution offers the payment. Its counter result cannot
    # produce that payment, nor can a completed occurrence pay again.
    if price.producer_key or price.payment_roles or facts.get('origin') is not None:
        return False
    if any(facts.get(k) is not None and type(facts[k]) is not int for k in ('amount', 'quantity')):
        return False
    checks = [
        None if price.action is None else price.action == ward.source_id,
        price.cause in (None, ward.source_id),
        compare_values('eq', facts['source'], ward.object_id),
        compare_values('eq', facts['counter_kind'], 'poison'),
        compare_values('eq', facts.get('amount'), count, strict=True),
        compare_values('eq', facts.get('quantity', count), count, strict=True),
    ]
    if not target:
        return conjunction((*checks, None))
    actor = target.facts.get('actor')
    holder = target.objects.get(ward.object_id, {})
    # Bind the price to the card at targeting. It may leave before
    # payment, but a later snapshot cannot substitute a different card.
    if not ward.holder:
        if ward.object_id not in target.objects:
            checks.append(None)
        current = price.objects.get(ward.object_id, {})
        if 'oracle_id' in current:
            checks.append(compare_values('eq', current['oracle_id'], graph.sources[ward.position].oracle_id))
    checks.extend(
        (
            _ward_target(graph, ward, target, facts.get('stack_identity'), facts),
            compare_values('eq', target.facts.get('origin', holder.get('zone')), 'battlefield'),
            compare_values('eq', target.facts.get('object_controller', holder.get('controller')), 'you'),
            compare_values('eq', holder.get('zone', 'battlefield'), 'battlefield'),
            compare_values('eq', holder.get('controller', 'you'), 'you'),
            compare_values('eq', facts.get('placer', actor), actor),
            not isinstance(actor, str) or actor not in price.objects,
            compare_values('eq', facts.get('actor'), actor),
            compare_values('eq', facts.get('object'), actor),
            compare_values('eq', facts.get('payer', actor), actor),
        )
    )
    # The target of the spell is not the recipient of this placement.
    placement = replace(price, facts=facts, trigger=None, cause=ward.source_id)
    allowed, _ = _prohibition(modifiers, placement, None)
    return conjunction((*checks, allowed))


def conditional_tapped(graph: CompiledGraph, rule: Ability, pending: Observation, tapped: ev.TappedWhen) -> bool | None:
    """Read the incoming controller's exhaustive population before adding this permanent."""
    proof = pending.population
    obj = pending.facts.get('object')
    controller = pending.facts.get('object_controller')
    if not proof or not obj or any(m.identity == obj for m in proof.pool.members):
        return None
    if pending.facts.get('controller', controller) != controller:
        return None
    for view in (pending.objects, pending.resolution or {}):
        if view.get(obj, {}).get('oracle_id', rule.oracle_id) != rule.oracle_id:
            return None
    try:
        size = graph.population_value(rule, proof, actor=controller)
    except (ValueError, IndexError):
        return None
    return tapped.matches(size.amount)


def _entry_tapped(graph: CompiledGraph, producer: Ability, pending: Observation, result: ev.EntryResult) -> bool | None:
    """CR 110.5b. Check the actual entrant's own static rule before defaulting to untapped."""
    from pipeline.transforms.strategy import ability_contract as ac

    obj = pending.facts.get('object')
    if not isinstance(obj, str) or not obj:
        return None
    if isinstance(result.tapped, ev.TappedWhen):
        return conditional_tapped(graph, producer, pending, result.tapped) if obj == producer.object_id else None
    proof, ref = pending.participants, result.subject
    if proof and isinstance(ref, participants.Ref) and isinstance(ref.origin, str) and ref.origin in proof.assignments:
        members = [m for m in proof.assignments[ref.origin] if m.identity == obj]
        if proof.edge is not producer or len(members) != 1 or members[0].position is None:
            return None
        positions = {members[0].position}
    else:
        # An occurrence identifier need not be a deck position. Use the
        # supplied card's printed identity, never a namesake or a sibling.
        card = (pending.resolution or {}).get(obj, pending.objects.get(obj, {}))
        oracle_id = card.get('oracle_id')
        positions = {s.position for s in graph.sources if oracle_id and s.oracle_id == oracle_id}
    if positions.intersection(graph.incomplete):
        return None
    for rule in graph.abilities:
        if rule.position not in positions or rule.holder or not isinstance(rule.declaration, ac.StaticAbility):
            continue
        entry = rule.printed_result
        if isinstance(entry, ev.EntryResult) and ev.own_tapped_entry(entry):
            if isinstance(entry.tapped, ev.TappedWhen):
                return conditional_tapped(graph, rule, pending, entry.tapped)
            if rule.optional or rule.conditions or rule.requires or not rule.output or rule.output.guards:
                return None
            return True
    return False


def bind_pending(
    graph: CompiledGraph,
    producer: Ability,
    pending: Observation,
    *,
    payment: PaymentRoles | None = None,
    payments: Sequence[Observation] = (),
    upkeep: Upkeep | None = None,
    cast: Assessment | None = None,
) -> tuple[bool | None, Observation]:
    """Bind the printed amount, subject and cause once. A proposal cannot overwrite evidence."""
    from pipeline.transforms.strategy import aftermath_rules
    from pipeline.transforms.strategy.combat_events import _identity
    from pipeline.transforms.strategy.command_holders import CommandObservation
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
    command: bool | None = True
    if isinstance(pending, CommandObservation):
        command = pending.binds(graph, producer, pending.participants.actor if pending.participants else None)
        source_id = pending.holder.identity
        if command is False:
            return False, pending
        if source_id is None or facts.get('source') is None:
            return None, pending
    result = producer.printed_result
    # This edge describes the same creation. Its evidence is the maker's
    # receipt, never a second, independently proposed copy occurrence.
    if (
        CANONICAL
        and isinstance(result, ev.CreatureCopy)
        and producer.after
        and any(edge and ordinary_self(edge) for edge in graph.dependency_roles(producer).get('after', ()))
    ):
        return None, pending
    stack: bool | None = True
    if port and port.origin == 'stack':
        from pipeline.transforms.strategy.participant_assignments import bind_stack_subject

        bound_stack = bind_stack_subject(graph, producer, pending, facts)
        stack = conjunction((bound_stack, _stack_evidence(producer, port, facts)))
        if (
            producer.kind == 'spell'
            and isinstance(result, ev.ObjectResult)
            and any(guard.requirements.get('kind') == 'spell' for guard in port.guards)
        ):
            # Use the same acting occurrence as the participant check. A missing
            # identity cannot discharge an authored exclusion on the source.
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

    if port.event == 'permanent-transformed' and port.subject == 'self':
        from pipeline.transforms.strategy.selected_face import transform_in_place

        if not transform_in_place(graph, producer, pending):
            return False, pending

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
        command,
        True if isinstance(obj, str) and obj.strip() and obj != 'player' else None,
    ]
    if port.origin == 'command':
        # The graph owns the designation. A proposed object snapshot cannot promote a legend.
        position = next((i for i in range(len(graph._cards)) if str(i) == obj), None)
        role = graph._cards[position].get('role') if position is not None else None
        if position in graph._opposing:
            return False, pending
        if 'owner' in facts:
            checks.append(compare_values('eq', facts['owner'], facts.get('actor')))
        if 'commander' in facts:
            checks.append(compare_values('eq', facts['commander'], True, strict=True))
        facts['commander'] = compare_values('eq', role, 'commander')
    if producer.requires_creature_tap:
        # Priority and control apply at activation, independently of later resolution.
        if producer.payment_component or port.event == 'ability-activated':
            for name, expected in (('source_controller', port.actor), ('priority', True)):
                if name in facts:
                    checks.append(compare_values('eq', facts[name], expected, strict=True))
        if port.event == 'ability-activated':
            if facts.get('keyword') not in (None, producer.keyword_rule):
                return False, pending
            facts['keyword'] = producer.keyword_rule
        else:
            facts.pop('keyword', None)
    if producer.granted_by and producer.kind == 'activated' and port.subject == 'self':
        from pipeline.transforms.strategy.ability_inheritance import inherited_grant

        grant = next((a for a in graph.abilities if a.key == producer.granted_by), None)
        if grant and inherited_grant(grant):
            # A loan's self price and output belong to the same controlled permanent.
            for field in ('source_controller', 'object_controller', 'controller'):
                if field in facts:
                    checks.append(compare_values('eq', facts[field], port.actor))
    if isinstance(result, ev.CreatureCopy) and port.subject == 'self':
        from pipeline.transforms.strategy.provision_copies import entry_proposal

        checks.append(entry_proposal(graph, producer, pending))
    if CANONICAL and producer.optional_choice and not producer.mode and 'choice' in facts:
        # A resolution election belongs to this proposed result. It cannot
        # remove the earlier target requirement or override a mandatory sibling.
        choice = facts['choice']
        use = _identity(facts.get('stack_identity'))
        if use and choice in ('accept', 'decline'):
            checks.append(compare_values('eq', choice, 'accept'))
            if producer.trigger and producer.trigger.event == 'spell-cast' and pending.trigger:
                checks.append(compare_values('ne', use, pending.trigger.facts.get('cast_id')))
        else:
            checks.append(None)
    if upkeep is not None:
        # CR 603.7d. The creator controls the trigger in the caster's frame.
        # Its linked player is independently determined at resolution.
        creators = graph.dependency_roles(producer).get('created-by', ())
        if creators == (None,):
            return None, pending
        if len(creators) != 1 or creators[0] is not upkeep.creator:
            return False, pending
        draw = next((r for r in graph.delayed_draws(upkeep) if r.ability is producer), None)
        if draw is None:
            return False, pending
        checks.append(draw.matches(obj) if isinstance(obj, str) else None)
        checks.append(compare_values('eq', facts.get('source_controller'), 'you'))
        for witness in (pending, pending.trigger):
            if witness is None:
                continue
            if 'cast_id' in witness.facts:
                checks.append(compare_values('eq', witness.facts['cast_id'], upkeep.stack_identity))
            if 'caster' in witness.facts:
                checks.append(_same_seat(witness.facts['caster'], 'you'))
        if pending.trigger and producer.trigger:
            checks.append(pending.trigger.action in (None, producer.source_id))
            checks.append(pending.trigger.check(producer.trigger, holder=producer.object_id))
        count = facts.get('amount', facts.get('quantity'))
        if count is not None and type(count) is not int:
            return False, pending
        checks.append(graph.propose_counts((producer, True, count)).possible)
    elif producer.next_upkeep_from:
        checks.append(None)
    elif producer.unresolved_actor:
        from pipeline.transforms.strategy.participant_assignments import attacking_recipient

        checks.append(attacking_recipient(graph, producer, pending) if CANONICAL else None)
    if (
        CANONICAL
        and producer.trigger
        and pending.trigger
        and any('event.source_ability' in guard.names for guard in producer.trigger.guards)
    ):
        # The incoming producer and the listener are distinct citations.
        # Bind the listener here so the caller cannot substitute its sibling.
        incoming = pending.trigger
        checks.append(incoming.action in (None, producer.source_id))
        checks.append(replace(incoming, action=producer.source_id).check(producer.trigger, holder=producer.object_id))
    if CANONICAL and not producer.payment_component and port.event in ('became-tapped', 'untap'):
        # CR 110.5. Only a battlefield permanent can change status. Check the
        # recipient when the effect happens, independently of any earlier cost.
        if 'origin' in facts:
            checks.append(compare_values('eq', facts['origin'], 'battlefield', strict=True))
        snapshot = pending.resolution if pending.resolution is not None else pending.objects
        recipient = snapshot.get(obj, {}) if isinstance(obj, str) else {}
        if 'zone' in recipient:
            checks.append(compare_values('eq', recipient['zone'], 'battlefield', strict=True))
    if isinstance(result, ev.SpellCopy) and isinstance(result.original, participants.Ref):
        # CR 707.10. A targeted copy has three distinct stack identities.
        # Only a self copy derives its characteristics from the acting spell.
        name = result.original.origin
        stack_id = facts.get('stack_identity')
        original_id = facts.get('original')
        if name == 'self':
            original_id = stack_id
        elif isinstance(name, str) and pending.participants:
            chosen = pending.participants.assignments.get(name)
            if chosen is not None and len(chosen) == 1:
                original_id = chosen[0].identity
        if facts.get('original') is not None:
            checks.append(compare_values('eq', facts['original'], original_id))
        checks.append(compare_values('ne', obj, original_id))
        original = pending.objects.get(original_id, {}) if isinstance(original_id, str) else {}
        if name == 'self' and not original:
            original = pending.objects.get(producer.object_id, {})
        duplicate = pending.objects.get(obj, {}) if isinstance(obj, str) else {}
        for field in ('name', 'mana_cost', 'type_line'):
            if original.get(field) and duplicate.get(field):
                checks.append(compare_values('eq', duplicate[field], original[field]))
    if CANONICAL and isinstance(result, ev.CountedResult) and port.event == 'draw-a-card':
        # CR 121.1. Any supplied movement evidence belongs to this drawer.
        for field, expected in (
            ('origin', 'library'),
            ('destination', 'hand'),
            ('library_rank', 1),
            ('origin_player', obj),
            ('destination_player', obj),
        ):
            if field in facts:
                checks.append(compare_values('eq', facts[field], expected, strict=True))
            if field in ('origin', 'destination', 'library_rank'):
                facts[field] = expected
    if CANONICAL and isinstance(result, ev.CountedResult) and participants.is_unguarded_you(result.subject):
        # The population supplies a quantity. It doesn't replace the recipient.
        if pending.participants and ev.is_population(result.quantity):
            for seat in (obj, facts.get('source_controller', 'you')):
                if seat in ('you', 'opponent'):
                    checks.append(compare_values('eq', seat, 'you'))
                else:
                    checks.append(_same_seat(seat, pending.participants.actor))
        elif obj not in ('you', 'opponent') and 'source_controller' in facts:
            checks.append(_same_seat(obj, facts['source_controller']))
    if (
        CANONICAL
        and port.event == 'search-library'
        and port.subject == 'deck'
        and isinstance(result, ev.SearchResult)
        and participants.is_unguarded_you(result.library_owner)
    ):
        # A card in the searcher's library is owned by that player (CR 400.3).
        for field in ('object_owner', 'owner', 'origin_player'):
            if field in facts:
                owner = facts[field]
                seat = 'you' if owner in ('you', 'opponent') else facts.get('source_controller')
                checks.append(_same_seat(owner, seat))
    if producer.keyword_rule == 'ward' and port.origin == 'stack' and producer.trigger:
        checks.append(_ward_counter(graph, producer, pending, facts))
    if port.event == 'ability-granted' and isinstance(result, ev.GrantResult):
        from pipeline.transforms.strategy.ability_inheritance import current_recipient
        from pipeline.transforms.strategy.ability_restrictions import _same_player

        checks.append(current_recipient(producer, pending))
        if (
            result.until == 'while-source-applies'
            and port.subject == 'deck'
            and port.actor == 'you'
            and 'source_controller' in facts
        ):
            # A continuous "you control" selector follows its source. An
            # already issued temporary grant keeps its original assignment.
            checks.append(_same_player(facts['source_controller'], facts.get('object_controller')))
    if CANONICAL and (port.event == 'card-exiled' or port.destination == 'exile'):
        from pipeline.transforms.strategy import immediate_exile

        # CR 406.3. A bound search may specify its own visibility. A
        # foretell setup is private, unlike an ordinary exile (CR 702.143a).
        private = producer.keyword_rule == 'foretell' and port.origin == 'hand'
        if private and producer.cost and 'mana_spent' in facts:
            from pipeline.transforms.strategy.casting_costs import SelectedCost

            # The fixed setup payment belongs to the special action, not the later cast.
            setup = SelectedCost(base_mana=producer.cost.mana, modes=(), additional=())
            checks.append(compare_values('eq', facts['mana_spent'], setup.total_mana, strict=True))
        if immediate_exile.gated(producer):
            _, moved = graph._movements.get(producer.key, (None, None))
            private = moved.facts.get('face_down') if moved else None
        if type(private) is bool:
            if 'face_down' in facts:
                checks.append(compare_values('eq', facts['face_down'], private, strict=True))
            if 'face_up' in facts:
                checks.append(compare_values('eq', facts['face_up'], not private, strict=True))
            facts['face_up'] = not private
    # CR 110.5b. Check the proposed creation before any replacement.
    # Deriving a token through a keyword does not change its entry defaults.
    ordinary = port.event == 'token-created' and (
        isinstance(result, (ev.TokenResult, ev.KeywordEffect, ev.InvestigateResult))
        or producer.keyword_rule == 'fabricate'
    )
    tapped = producer.tapped
    # CR 110.5b. Check the proposed entry before applying entry modifiers.
    if CANONICAL and isinstance(result, ev.EntryResult) and port.is_battlefield_entry and tapped is None:
        tapped = _entry_tapped(graph, producer, pending, result)
        # An unresolved entry rule leaves the state unspecified. It cannot
        # certify an explicit state or erase independent entry evidence.
        if tapped is None and (isinstance(result.tapped, ev.TappedWhen) or facts.get('tapped') is not None):
            checks.append(None)
    if CANONICAL and tapped is None and isinstance(result, ev.ReturnToPlay) and port.is_battlefield_entry:
        from pipeline.transforms.strategy.participant_assignments import returned_tapped

        tapped = returned_tapped(graph, producer, pending)
        if tapped is None and pending.participants is None:
            facts.setdefault('tapped', False)
        elif tapped is None and facts.get('tapped') is not None:
            checks.append(None)
    if CANONICAL and ordinary:
        if producer.template and 'counter_count' in facts:
            checks.append(compare_values('eq', facts['counter_count'], 0, strict=True))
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
        producer.template
        or ordinary_self(producer)
        or not isinstance(result, ev.TokenResult)
        or not isinstance(result.subject, participants.Ref)
    ):
        from pipeline.transforms.strategy.participant_assignments import (
            linked_token_target,
            token_controller,
        )

        checks.append(token_controller(producer, pending))
        if producer.template:
            checks.append(_copy_original(graph, producer, pending))
        elif ordinary_self(producer):
            cause = pending.trigger
            if cause and producer.trigger:
                checks.append(cause.action in (None, producer.source_id))
                checks.append(cause.check(producer.trigger, holder=producer.object_id))
            else:
                checks.append(None)
            child = facts.get('object')
            checks.append(compare_values('ne', child, producer.object_id))
            checks.append(compare_values('eq', facts.get('original', producer.object_id), producer.object_id))
        if (
            isinstance(result, ev.TokenResult)
            and isinstance(result.subject, participants.LinkedToken)
            and result.subject.controller.via == 'controller-before-move'
        ):
            checks.append(linked_token_target(graph, producer, pending))
    if CANONICAL and port.event == 'type-granted':
        from pipeline.transforms.strategy.ability_restrictions import station_type
        from pipeline.transforms.strategy.fragments import compile_fragment

        if station_type(producer):
            # CR 205.1b. Becoming an artifact creature retains the artifact
            # type. Check only the supplied result on this holder.
            current = (pending.resolution or {}).get(producer.object_id)
            if 'origin' in facts:
                checks.append(compare_values('eq', facts['origin'], 'battlefield'))
            if current is not None:
                if 'zone' in current:
                    checks.append(compare_values('eq', current['zone'], 'battlefield'))
                if port.granted_type and port.granted_type.casefold() == 'creature':
                    checks.append(compile_fragment('t:creature')(current))
                    if compile_fragment('t:artifact')(graph._cards[producer.position]):
                        checks.append(compile_fragment('t:artifact')(current))
    if graph._cards[producer.position].get('aftermath'):
        checks.append(aftermath_rules.target_evidence(graph, producer, pending))
    if CANONICAL and port.event == 'spell-cast' and producer.keyword_rule == 'foretell':
        # Shared exile identifies neither the caster nor the setup.
        if 'caster' in facts and facts['caster'] in (None, 'either'):
            checks.append(None)
        if None in graph.dependencies(producer):
            checks.append(None)
        for key, expected in (('face_up', True), ('face_down', False), ('this_turn', False)):
            if key in facts:
                checks.append(compare_values('eq', facts[key], expected, strict=True))
    if port.event == 'spell-cast' and pending.cast_payment is not None:
        from pipeline.transforms.strategy.event_evidence import CastPaymentTotal

        paid = pending.cast_payment
        if not isinstance(paid, CastPaymentTotal) or not paid.matches(
            spell=obj, cast_id=facts.get('cast_id'), caster=facts.get('caster')
        ):
            return False, pending
        facts.update(cast_id=paid.cast_id, caster=paid.caster)
        if CANONICAL and producer.keyword_rule in ('flashback', 'foretell'):
            from pipeline.transforms.strategy.casting_payments import keyword_spend

            checks.append(keyword_spend(graph, producer, paid.mana_spent))
    if CANONICAL and port.event == 'spell-cast' and producer.keyword_rule == 'flashback':
        from pipeline.transforms.strategy.ability_restrictions import _same_player

        # A named caster needs their own graveyard. An anonymous port
        # inspection alone can still establish which zone this route uses.
        if 'origin_player' in facts or (
            'caster' in facts and not any(p.payment_id == producer.payment_id for p in graph.payment_components)
        ):
            checks.append(_same_player(facts.get('caster'), facts.get('origin_player')))
    port, controlled = payment_evidence.token_activation_port(graph, producer, port, pending, payments)
    checks.append(controlled)
    if producer.payment_component:
        # CR 400.3. A specified hand or graveyard belongs to the moving
        # object's owner. A replaced sacrifice may go elsewhere.
        if (
            CANONICAL
            and 'destination_player' in facts
            and (
                (port.event == 'permanent-sacrificed' and facts.get('destination') == 'graveyard')
                or (port.event == 'permanent-returned' and facts.get('destination') == 'hand')
            )
        ):
            owner = facts.get('object_owner', facts.get('owner'))
            checks.append(_same_seat(owner, facts['destination_player']))
        checks.extend(
            payment_evidence.eligible(graph, producer, view, payer=payer, port=port)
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
    if (
        port.event == 'search-library'
        and port.subject != 'player'
        and isinstance(result, ev.SearchResult)
        and isinstance(result.library_owner, participants.Player)
        and result.library_owner.player == 'you'
        and any(key in facts for key in ('object_owner', 'owner', 'source_controller', 'origin_player'))
    ):
        # The searcher and library owner are independent. Only an explicit
        # own-library instruction binds the found card to this controller.
        from pipeline.transforms.strategy.ability_restrictions import _same_player

        owner = facts.get('object_owner', facts.get('owner'))
        controller = 'you' if owner in ('you', 'opponent') else facts.get('source_controller')
        checks.append(_same_player(owner, controller))
        if 'owner' in facts and 'object_owner' in facts:
            checks.append(_same_player(facts['owner'], facts['object_owner']))
    if port.event == 'ring-bearer-chosen' and isinstance(result, ev.PlayerResult) and result.event == 'ring-tempts':
        # CR 701.54a. The choice is untargeted, but it still requires control.
        from pipeline.transforms.strategy.ability_restrictions import _same_player

        controller = facts.get('object_controller')
        actor = facts.get('actor')
        if controller not in ('you', 'opponent') and actor in ('you', 'opponent'):
            actor = (
                (pending.participants.actor if pending.participants else facts.get('source_controller'))
                if actor == 'you'
                else None
            )
        checks.append(_same_player(controller, actor))
    if CANONICAL and port.event == 'proliferate':
        from pipeline.transforms.strategy.named_counters import proliferation

        checks.append(proliferation(pending)[0])
    if (
        port.event == 'mana-produced'
        and producer.production
        and ('mana_symbol' in facts or producer.production.symbol == 'commander-color')
    ):
        checks.append(producer.production.accepts(facts.get('mana_symbol'), pending.trigger, graph._commander_colors))
    if port.event == 'counter-placed' and producer.keyword_rule == 'fabricate':
        # The choice follows entry. Only the counter alternative needs the
        # original permanent to remain on the battlefield at resolution.
        current = (pending.resolution or {}).get(producer.object_id, {})
        if 'zone' in current or 'zone' in facts:
            for supplied in (current, facts):
                if 'zone' in supplied:
                    checks.append(compare_values('eq', supplied['zone'], 'battlefield'))
        elif 'origin' in facts:
            # This is placement on an existing permanent, never a move or entry.
            checks.append(compare_values('eq', facts['origin'], 'battlefield'))
    if port.event == 'counter-placed' or producer.counter_kind is not None:
        if port.subject != 'player' and facts.get('object_controller') is not None:
            checks.append(compare_values('eq', facts.get('actor'), facts['object_controller']))
        if producer.counter_kind is not None:
            if facts.get('counter_kind') is not None:
                checks.append(compare_values('eq', facts['counter_kind'], producer.counter_kind))
            facts['counter_kind'] = producer.counter_kind

    if (
        CANONICAL
        and producer.kind == 'activated'
        and pending.participants
        and pending.participants.edge is producer
        and not producer.payment_component
    ):
        # Keep the activator on the receipt. The moved card's owner (actor
        # on a zone change) need not control a reflexive trigger it creates.
        facts.setdefault('source_controller', pending.participants.actor)
    occurrence = replace(
        pending, cause=producer.source_id, action=producer.source_id, producer_key=producer.key, facts=facts
    )
    amount = port.amount if port.amount is not None else producer.quantity
    damage = result.amount if isinstance(result, ev.DamageResult) and result.event == port.event else None
    if ev.is_power(damage):
        from pipeline.transforms.strategy.damage_rules import dealer_power

        valid, amount = dealer_power(graph, producer, occurrence, damage)
        checks.append(valid)
    if (
        CANONICAL
        and isinstance(result, ev.PlacementResult)
        and result.event == port.event
        and ev.is_power(result.quantity)
    ):
        # The recipient, a printed stat or a proposed count cannot supply the holder's power.
        if producer.targets and occurrence.participants is None:
            checks.append(None)
        holder_state = (occurrence.resolution or {}).get(source_id) if source_id else None
        power = holder_state.get('power') if isinstance(holder_state, dict) else None
        if type(power) is not int:
            checks.append(None)
        else:
            checks.append(compare_values('gt', power, 0))
            amount = power
    if CANONICAL and isinstance(result, ev.PlacementResult) and result.event == port.event == 'counter-removed':
        # A threshold permits the instruction but cannot supply its removal quantity.
        if isinstance(result.quantity, ev.CounterBalance):
            from pipeline.transforms.strategy.counter_evidence import balance

            amount = balance(pending.resolution, source_id, result.quantity.kind, facts=facts)
            # Missing stock cannot be supplied by the proposal. Preserve a
            # decisive exclusion such as a declined offer or a mismatched kind.
            checks.append(compare_values('gt', amount, 0, strict=True))
        elif isinstance(result.quantity, int):
            amount = result.quantity
        elif any(facts.get(key) is not None for key in ('amount', 'quantity')):
            checks.append(None)
    if producer.requires_spent_mana:
        from pipeline.transforms.strategy.casting_payments import paid_trigger

        checks.append(paid_trigger(graph, producer, pending, cast))
        if isinstance(result, ev.CountedResult) and isinstance(result.quantity, int):
            amount = result.quantity
    if isinstance(result, ev.SpellCopy):
        amount = 1
    if CANONICAL and producer.payment_component and producer.cost and producer.cost.additional:
        possible, amount = payment_evidence.symbolic_price(graph, producer, pending)
        checks.append(possible)
    if selected_price:
        amount = payment_selection.quantity(producer, pending)
    elif amount is None and payment_evidence.fixed_unit(producer):
        amount = 1
    trigger = producer.trigger
    if trigger and producer.kind == 'triggered':
        subject = getattr(result, 'subject', None)
        recipient = result.recipient if isinstance(result, (ev.DamageResult, ev.AttachmentResult)) else subject
        same_subject = producer.relation == 'same' and _direct_reference(recipient, 'trigger')
        # A from-anywhere arrival binds both the card and its owner. The
        # shuffle still depends on that arrival if the card has left again.
        arrival = (
            trigger.event == 'card-enters-graveyard'
            and trigger.subject == 'self'
            and not trigger.origin
            and isinstance(subject, participants.Ref)
            and subject.origin == 'trigger'
        )
        # A destination match cannot discharge restrictions on the actual
        # unblocked trigger that supplied this player (CR 509.3g).
        unblocked = CANONICAL and trigger.event == 'creature-unblocked' and isinstance(result, ev.LifeTotalResult)
        incoming = pending.trigger
        if same_subject or arrival or producer.keyword_rule == 'prowess' or unblocked:
            checks.append(incoming.check(trigger, holder=producer.object_id) if incoming else None)
        if same_subject and incoming:
            # A matching filter cannot distinguish two occurrences of the same card.
            # A completed receipt can still name the action that produced it.
            checks.append(
                incoming.action in (None, producer.source_id)
                or (incoming.completed and incoming.action == incoming.cause)
            )
            checks.append(compare_values('eq', _identity(obj), _identity(incoming.facts.get('object'))))
            # On entry the actor is the entrant's controller. Later control may differ.
            if trigger.is_battlefield_entry and incoming.facts.get('object_controller') in ('you', 'opponent'):
                checks.append(_same_seat(incoming.facts.get('actor'), incoming.facts['object_controller']))
    if CANONICAL and producer.keyword_rule == 'station' and port.event == 'counter-placed':
        # Payment permission independently validates the tap and reconciles
        # the activation. A proposed total cannot supply missing power.
        amount = corpus_actions.station_charges(graph, producer, pending, payments)
        if amount is None:
            checks.append(None)
    if CANONICAL and isinstance(result, ev.PlayerResult) and port.event == 'extra-turn':
        # CR 500.7 inserts one turn directly after the turn specified by the effect.
        # Compare the proposed immediate predecessor at insertion. The caller supplies
        # the anchor. A PlayerResult's prose cannot bind it to the current turn.
        if amount is None:
            amount = 1
        if 'specified_turn' in facts or 'preceding_turn' in facts:
            anchor = facts.get('specified_turn')
            prior = facts.get('preceding_turn')
            checks.append(compare_values('eq', anchor, prior) if isinstance(anchor, str) else None)
    if producer.trigger_amount:
        proof = graph.trigger_quantity(producer, pending.trigger, occurrence)
        checks.append(proof.possible)
        amount = proof.amount
    result = producer.printed_result
    from pipeline.transforms.strategy.counted_choices import life_action_amount, uses_life_x

    variable_life = uses_life_x(result)
    if variable_life:
        valid, amount = life_action_amount(graph, producer, occurrence)
        checks.append(valid)
    factor = result.x_factor if isinstance(result, ev.DamageResult) else None
    variable_creation = (
        isinstance(result, ev.TokenResult) and port.event == result.event and ev.is_effective_x(result.quantity)
    )
    holder = pending.holder.identity if isinstance(pending, CommandObservation) else producer.object_id
    if variable_creation or factor is not None or (isinstance(result, ev.InvestigateResult) and producer.investigate):
        from pipeline.transforms.strategy.action_values import result_x

        valid, amount = result_x(graph, producer, occurrence)
        checks.append(valid)
        if factor is None and amount is None:
            # A missing X cannot bind this creation to a cast. The endpoint
            # can still exclude the proposed token controller.
            checks.append(occurrence.check(port, holder=holder, producer=True))
            return conjunction(checks), occurrence
        if factor is not None and factor > 1 and amount is not None:
            amount = cel.scale(amount, factor)
    from pipeline.transforms.strategy.ability_selection import population_test

    selected = isinstance(result, ev.CountedResult) and ev.is_selected_value(result.quantity)
    counted = isinstance(result, (ev.ManaResult, ev.CountedResult)) and ev.is_population(result.quantity)
    # An identity-only token query can verify the definition and creator
    # without answering how many tokens were made. A proposed batch size
    # or an actual trigger/selection must have its own population evidence.
    tokens = (
        isinstance(result, ev.TokenResult)
        and ev.is_population(result.quantity)
        and (
            occurrence.participants is not None
            or occurrence.trigger is not None
            or 'amount' in facts
            or 'quantity' in facts
        )
    )
    if selected or counted or tokens or (result and population_test(result)):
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
        elif (
            producer.trigger_amount
            or ev.is_power(damage)
            or variable_life
            or factor is not None
            or (isinstance(result, ev.PlacementResult) and isinstance(result.quantity, ev.CounterBalance))
        ):
            checks.append(None)
        else:
            amount = supplied
    if amount is not None:
        facts['amount'] = amount
        if 'quantity' in facts:
            facts['quantity'] = amount
    from pipeline.transforms.strategy import ninjutsu
    from pipeline.transforms.strategy.action_values import bind_selection
    from pipeline.transforms.strategy.entrant_copy import TargetCopy
    from pipeline.transforms.strategy.target_copy import bound_target_copy

    if isinstance(port, TargetCopy):
        # The chosen participant is the template, never the new Event object.
        checks.append(bound_target_copy(graph, producer, occurrence))
    elif CANONICAL and occurrence.participants is not None and not producer.trigger_amount:
        from pipeline.transforms.strategy.participant_assignments import fixed_group_port, selected_target

        checks.append(selected_target(graph, producer, occurrence))
        port = fixed_group_port(producer, occurrence, port)
    checks.extend((occurrence.check(port, holder=holder, producer=True), enabled(producer, occurrence)))
    if (producer.from_results and port.event in ('permanent-attached', 'permanent-sacrificed')) or (
        CANONICAL and port.event == 'permanent-sacrificed' and 'source_controller' in facts
    ):
        from pipeline.transforms.strategy.provision_auras import pending_use

        checks.append(pending_use(graph, producer, occurrence))
        if port.event == 'permanent-attached':
            checks.append(_linked_choice(graph, producer, occurrence))
    if producer.result_port('card-exiled'):
        from pipeline.transforms.strategy.participant_assignments import exile_target

        checks.append(exile_target(graph, producer, occurrence))
    if isinstance(result, ev.ReturnToPlay):
        from pipeline.transforms.strategy.participant_assignments import return_target

        checks.append(return_target(graph, producer, occurrence))
        checks.append(_return_attachment(graph, producer, occurrence, result))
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

    # A standalone activation price still depends on the legality of its
    # siblings. Cast allocation checks its own components together.
    if not effect.payment_id or (effect.payment_component and (proposals or effect.kind != 'activated')):
        return not proposals, ()
    if effect.payment_component and not any(isinstance(_disposition(m), ev.Prohibit) for m in modifiers):
        return True, ()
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
    if CANONICAL and effect.kind == 'activated' and not effect.payment_component:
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
    possible: bool | None = True
    if CANONICAL and effect.kind == 'activated' and occurrence.event == 'mana-produced' and occurrence.cast_payment:
        # A named cast is requesting the produced unit. A permission-only
        # query may omit prices, but cannot establish this allocation.
        activation = occurrence.facts.get('activation_id')
        possible = conjunction(
            (
                True if all(supplied.values()) else None,
                *(compare_values('eq', proposal.facts.get('activation_id'), activation) for proposal in proposals),
            )
        )
    for key, component in components.items():
        if component is effect:
            # A known ban on this exact proposal outranks missing sibling evidence.
            _, blocked = _prohibition(modifiers, occurrence, component)
            if blocked:
                return False, blocked
            continue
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
        # The mana-producing permanent can carry pre-tap evidence itself.
        # Check it against the same tap rule even without a separate proposal.
        if (
            occurrence.event == 'mana-produced'
            and port.event == 'became-tapped'
            and port.subject == 'self'
            and occurrence.facts.get('object') == component.object_id
            and 'tapped' in occurrence.facts
        ):
            possible = conjunction((possible, payment_evidence.eligible(graph, component, occurrence, payer=payer)))
            if possible is False:
                return False, ()
        if not contributions:
            if component.requires_creature_tap and not effect.payment_component:
                # A conditional route can be discovered without selecting a
                # creature. A completed activation still needs its own tap.
                possible = None
                continue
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
    if (
        CANONICAL
        and not casting
        and effect.kind == 'spell'
        and occurrence.participants is not None
        and isinstance(effect.printed_result, ev.ReturnToPlay)
        and effect.printed_result.payment
    ):
        from pipeline.transforms.strategy.participant_assignments import return_target

        possible = conjunction((possible, return_target(graph, effect, occurrence, for_payment=True)))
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


def token_creation_choice(
    graph: CompiledGraph,
    producer: Ability,
    pending: Observation,
    first: Ability,
    alternative: Ability,
    *,
    chooser: str | None,
) -> bool | None:
    """CR 111.2, 701.7b and 616.1e. Can this creator choose either static multiplier first?

    Both effects must compete for this initial creation. This checks authority
    at that stage only. Use replace_pending to test the proposed order.
    """
    from pipeline.transforms.strategy.combat_events import _identity

    result = producer.printed_result
    if not isinstance(result, ev.TokenResult) or not isinstance(result.subject, participants.Object):
        return False
    pair = first, alternative
    if not distinct_modifiers(pair):
        return False
    valid, occurrence = graph.bind_pending(producer, pending)
    creator = occurrence.facts.get('object_controller')
    checks = [valid, _same_seat(chooser, creator), True if _identity(creator) else None]
    for rule in pair:
        if not any(rule is m for m in graph.modifiers):
            return None
        if rule.kind is not None or not isinstance(_disposition(rule), ev.MultiplyQuantity):
            return False
        holder = occurrence.objects.get(rule.object_id, {})
        checks.append(compare_values('eq', holder.get('zone'), 'battlefield'))
        checks.append(matches_pending(rule, producer, occurrence))
        if rule.replacement and rule.replacement.pending and rule.replacement.pending.actor == 'you':
            checks.append(_same_seat(holder.get('controller'), creator))
    return conjunction(checks)


def exile_receipt(
    graph: CompiledGraph, producer: Ability, pending: Observation, exiles: Sequence[ReplacementOutcome]
) -> bool | None:
    """Bind a linked return to the completed move of this member on the original assignment."""
    sources = graph.dependency_roles(producer).get('subject', ())
    if len(sources) != 1 or not producer.output or producer.output.origin != 'exile':
        return False
    source = sources[0]
    proof = pending.participants
    identity = pending.facts.get('object')
    if not source or not graph._available(source) or not proof or not identity:
        return None
    if proof.edge is not source or not source.result_port('card-exiled'):
        return False
    matching = [r for r in exiles if r.proposed.facts.get('object') == identity]
    if not matching:
        return None
    if len(matching) != 1:
        return False
    move = matching[0]
    if move.producer is not source or move.proposed.participants is not proof:
        return False
    if move.permitted is not True:
        return move.permitted
    seen = move.observed
    if not seen or not seen.completed or seen.event != 'card-exiled' or seen.producer_key != source.key:
        return False
    if seen.participants is not proof or seen.announcement is not move.proposed.announcement:
        return False
    if proof._action and seen.announcement is not proof._action:
        return False
    if pending.announcement is not None and pending.announcement is not seen.announcement:
        return False
    # A successful sibling can share the entire assignment. Recheck this
    # member against its original resolution image and the applied rules.
    from pipeline.transforms.strategy.payment_receipts import same_evidence

    modifiers = {edge.key: edge for edge in graph.modifiers} if move.applied else {}
    if any(key not in modifiers for key in move.applied):
        return False
    # The original X announcement belongs to its issuing graph. A projection
    # can omit an unrelated result without invalidating that announcement.
    issuer = proof._action.graph if proof._action else graph
    if not any(edge is source for edge in issuer.abilities):
        return False
    replay = issuer.replace_pending(source, move.proposed, [modifiers[key] for key in move.applied])
    if replay.permitted is not True:
        return replay.permitted
    if replay != move or not same_evidence(replay.observed, seen):
        return False
    return conjunction(
        (
            *(
                compare_values('eq', pending.facts[k], seen.facts.get(k))
                for k in ('cast_id', 'caster')
                if k in pending.facts
            ),
            compare_values('eq', seen.facts.get('object'), identity),
            compare_values('eq', seen.facts.get('destination', 'exile'), 'exile'),
            compare_values('eq', seen.facts.get('token'), False, strict=True),
            compare_values('eq', seen.facts.get('object_owner'), pending.facts.get('object_owner')),
        )
    )


def cast_departure(
    graph: CompiledGraph, producer: Ability, pending: Observation, modifiers: Sequence[Ability], cast: Assessment
) -> ReplacementOutcome:
    """A cast replacement changes the destination of the same pending stack move."""
    from pipeline.transforms.strategy.casting_payments import stack_exit

    facts = pending.facts
    receipt = pending.cast_payment
    if not receipt:
        return ReplacementOutcome(producer, pending, None, None, (), 'unknown')
    valid, edge = stack_exit(graph, cast, identity=facts.get('object'), spell=receipt.spell, caster=facts.get('caster'))
    zone = RESULT_ZONE.get(pending.event)
    valid = conjunction(
        (
            valid,
            receipt == cast.spell.cast_payment,
            zone in ('graveyard', 'hand', 'exile'),
            compare_values('eq', facts.get('destination', zone), zone),
            compare_values('eq', facts.get('cast_id'), receipt.cast_id),
            compare_values('eq', facts.get('origin'), 'stack'),
            compare_values('eq', facts.get('kind'), 'spell'),
            compare_values('eq', facts.get('is_card'), True, strict=True),
            compare_values('eq', facts.get('copy'), False, strict=True),
        )
    )
    if valid is not True:
        return ReplacementOutcome(producer, pending, None, valid, (), 'rejected' if valid is False else 'unknown')
    if edge is None or zone == 'exile':
        return apply_pending(producer, pending, modifiers)
    result = _exile_instead(producer, pending, modifiers, edge)
    return replace(result, cast=cast) if result.permitted else result


def returned_departure(
    graph: CompiledGraph,
    producer: Ability,
    pending: Observation,
    modifiers: Sequence[Ability],
    returned: ReplacementOutcome,
) -> ReplacementOutcome:
    """CR 702.84a. Only a completed Unearth entry replaces that permanent's later departure."""
    from pipeline.transforms.strategy.combat_events import _identity
    from pipeline.transforms.strategy.payment_receipts import same_evidence
    from pipeline.transforms.strategy.payment_selection import identities

    def unavailable(valid: bool | None) -> ReplacementOutcome:
        return ReplacementOutcome(
            producer,
            pending,
            None,
            valid,
            (),
            'rejected' if valid is False else 'unknown',
            unresolved_result='card-exiled' if valid is None else None,
        )

    # In particular, an exile proceeds normally even without proof of a return.
    if pending.event not in (
        'permanent-sacrificed',
        'permanent-dies',
        'permanent-returned',
        'permanent-leaves-battlefield',
        'card-enters-graveyard',
    ):
        return apply_pending(producer, pending, modifiers)
    entry = returned.producer
    if entry is None or not graph._available(entry):
        return unavailable(None)
    if not any(entry is edge for edge in graph.abilities):
        return unavailable(False if any(edge.key == entry.key for edge in graph.abilities) else None)
    if entry.keyword_rule != 'unearth' or not entry.output or not entry.output.is_battlefield_entry:
        return unavailable(False)
    if returned.permitted is not True:
        return unavailable(returned.permitted)
    seen = returned.observed
    if seen is None:
        return unavailable(None if returned.status == 'unknown' else False)
    # An activation, haste grant and return share a citation. Replay the exact
    # return before treating it as the source of a mandatory replacement.
    rules = {m.key: m for m in graph.modifiers} if returned.applied else {}
    if any(k not in rules for k in returned.applied):
        return unavailable(None)
    replay = graph.replace_pending(entry, returned.proposed, [rules[k] for k in returned.applied])
    if replay != returned or not same_evidence(replay.observed, seen) or seen.event != entry.output.event:
        return unavailable(False)
    facts = pending.facts
    subjects = identities(producer, pending)
    if not subjects or not all(_identity(obj) for obj in subjects):
        return unavailable(None)
    if seen.facts.get('object') not in subjects:
        return apply_pending(producer, pending, modifiers)
    if len(subjects) != 1:
        # A single destination cannot represent a split group payment.
        return unavailable(None)
    origin = facts.get('origin', producer.output.origin if producer.output else None)
    if origin is None and pending.event == 'card-enters-graveyard':
        return unavailable(None)
    if origin not in (None, 'battlefield') or facts.get('token') is True:
        return unavailable(False)
    destination = facts.get('destination', RESULT_ZONE.get(pending.event))
    if destination is None:
        return unavailable(None)
    if destination == 'exile':
        return apply_pending(producer, pending, modifiers)
    if destination not in ('hand', 'graveyard', 'library', 'command'):
        return unavailable(False)
    # The object key normally names the occurrence. When a printing is reused
    # across zone changes, both sides must identify its battlefield incarnation.
    if 'incarnation' in seen.facts or 'incarnation' in facts:
        returned_id = _identity(seen.facts.get('incarnation'))
        departing_id = _identity(facts.get('incarnation'))
        if not returned_id or not departing_id:
            return unavailable(None)
        if returned_id != departing_id:
            return apply_pending(producer, pending, modifiers)
    result = _exile_instead(producer, pending, modifiers, entry)
    return replace(result, returned=returned) if result.permitted else result


def _exile_instead(
    producer: Ability, pending: Observation, modifiers: Sequence[Ability], edge: Ability
) -> ReplacementOutcome:
    """Keep the producer and object on a replacement supplied by another rule."""
    # A prohibition on the original proposal still wins before replacement.
    allowed, blocked = _prohibition(modifiers, pending, producer)
    if allowed is not True:
        return ReplacementOutcome(
            producer, pending, None, allowed, blocked, 'prohibited' if allowed is False else 'unknown'
        )
    moved = dict(pending.facts, destination='exile')
    if edge.keyword_rule == 'unearth':
        moved['origin'] = 'battlefield'
    moved.pop('destination_player', None)
    result = apply_pending(producer, replace(pending, event='card-exiled', facts=moved), modifiers)
    if result.permitted is not True:
        return replace(result, proposed=pending)
    return replace(result, proposed=pending, applied=(edge.key, *result.applied), status='substituted')


def _life_change(
    producer: Ability, pending: Observation, total: Observation, modifiers: Sequence[Ability]
) -> ReplacementOutcome:
    """CR 119.5, 119.9. Use only the affected player's life at resolution."""
    player = total.facts['object']
    before = (total.resolution or {}).get(player, {}).get('life')
    after = total.facts.get('amount')
    unchanged = ReplacementOutcome(producer, pending, total, True, (), 'unchanged')
    if type(before) is not int or type(after) is not int or before == after:
        return unchanged
    gain = before < after
    change = replace(
        total,
        event='lifegain' if gain else 'life-loss-drain',
        facts={
            'source': producer.object_id,
            'object': player,
            'actor': total.facts.get('actor'),
            'amount': cel.adjust(after, -before) if gain else cel.adjust(before, -after),
        },
        trigger=total,
        completed=False,
    )
    applied = apply_pending(None, change, modifiers)
    if not applied.observed or applied.observed.facts['amount'] != change.facts['amount']:
        # A prohibited increase cannot establish the new total. A changed
        # magnitude needs its own final total before it can witness a set.
        return ReplacementOutcome(
            producer,
            pending,
            None,
            applied.permitted,
            applied.applied,
            'prohibited' if applied.status == 'prohibited' else 'unknown',
        )
    return replace(unchanged, consequences=(applied.observed,), applied=applied.applied)


def _departure_reveal(move: Observation) -> tuple[Observation, ...]:
    """CR 708.9. The owner discloses the departing face-down permanent during the move."""
    facts = move.facts
    destination = RESULT_ZONE.get(move.event)
    obj = facts.get('object')
    if (
        facts.get('origin') != 'battlefield'
        or not isinstance(obj, str)
        or not obj
        or destination in (None, 'battlefield')
        or facts.get('destination', destination) != destination
    ):
        return ()
    # Event.face_up describes arrival. Only this object's pre-move face
    # establishes a disclosure, even if it was manifested earlier.
    subject = (move.resolution or {}).get(obj, move.objects.get(obj, {}))
    if subject.get('face_up') is not False:
        return ()
    evidence = {'object': obj, 'actor': facts.get('object_owner'), 'origin': 'battlefield'}
    return (replace(move, event='card-revealed', facts=evidence),)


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

    # CR 701.3b. Equipping the same bearer is legal but cannot trigger a
    # listener for a new attachment. Use the supplied pre-move link only.
    if pending.event == 'permanent-attached':
        attachment = pending.facts.get('attachment')
        recipient = pending.facts.get('object')
        if (
            isinstance(attachment, str)
            and isinstance(recipient, str)
            and recipient
            and pending.objects.get(attachment, {}).get('attached_to') == recipient
        ):
            return ReplacementOutcome(producer, pending, None, True, (), 'unchanged')
    if (
        pending.event == 'permanent-attached'
        and producer is not None
        and (choice := pending.participants) is not None
        and choice.edge is producer
        and isinstance(result := producer.printed_result, ev.AttachmentResult)
        and isinstance(result.source, participants.Ref)
        and isinstance(result.source.origin, str)
    ):
        for item in choice.assignments.get(result.source.origin, ()):
            if item.identity == pending.facts.get('attachment') and item.facts.get('attached_to') == pending.facts.get(
                'object'
            ):
                return ReplacementOutcome(producer, pending, None, True, (), 'unchanged')

    # An explicit prestate can rule out a change without barring the
    # instruction. Tap costs have their own eligibility checks.
    if (
        producer is not None
        and producer.payment_component is None
        and pending.event in ('became-tapped', 'untap', 'creature-suspected')
        and (key := 'suspected' if pending.event == 'creature-suspected' else 'tapped') in pending.facts
    ):
        prior = pending.facts[key]
        if not isinstance(prior, bool):
            # Unknown prestate withholds an occurrence, not permission to try.
            return ReplacementOutcome(producer, pending, None, True, (), 'unknown')
        if prior == (pending.event != 'untap'):
            return ReplacementOutcome(producer, pending, None, True, (), 'unchanged')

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
    # A possible life change can survive all prohibitions without establishing
    # a positive occurrence. Zero still rules out a change outright.
    if CANONICAL and current.event in ('life-loss-drain', 'lifegain'):
        amount = current.facts.get('amount')
        if type(amount) is not int or amount < 0:
            return ReplacementOutcome(producer, pending, None, True, applied, 'unknown')
    observed = None if current.facts.get('amount') == 0 else replace(current, facts=dict(current.facts), completed=True)
    if CANONICAL and producer and observed and observed.event == 'life-total-set' and not applied:
        return _life_change(producer, pending, observed, modifiers)
    consequences = _departure_reveal(observed) if CANONICAL and observed else ()
    if CANONICAL and observed and observed.event == 'proliferate':
        from pipeline.transforms.strategy.named_counters import proliferation

        # A prohibition can stop a placement without stopping proliferation.
        consequences = tuple(
            result.observed
            for placement in proliferation(observed)[1]
            if (result := apply_pending(None, placement, modifiers)).observed is not None
        )
    return ReplacementOutcome(
        producer,
        pending,
        observed,
        True,
        applied,
        'substituted' if pending.event != current.event else 'modified' if applied else 'unchanged',
        consequences=consequences,
    )


def _applied_move(graph: CompiledGraph, outcome: ReplacementOutcome) -> str | None:
    """Only an applied substitution can change which move a listener sees."""
    from pipeline.transforms.strategy import aftermath_rules
    from pipeline.transforms.strategy.adventure_rules import AdventureExit

    if outcome.cast is not None:
        # matches_outcome replays the election before releasing this move.
        return 'card-exiled'
    if outcome.returned is not None and outcome.returned.producer and outcome.returned.producer.key in outcome.applied:
        return 'card-exiled'
    if (
        outcome.producer
        and outcome.producer.key in outcome.applied
        and (aftermath_rules.replaces(outcome.producer) or isinstance(outcome.producer, AdventureExit))
    ):
        return 'card-exiled'
    for modifier in graph.modifiers:
        if modifier.key in outcome.applied:
            change = _disposition(modifier)
            if isinstance(change, ev.Substitute) and isinstance(change.result, ev.ObjectResult):
                return change.result.event
    return None


def _preserves_offer(proposed: Observation, seen: Observation, producer: Ability) -> bool:
    if not isinstance(producer.printed_result, ev.CounterUnlessPaid):
        return True
    from pipeline.transforms.strategy.participant_assignments import controller_declined

    return (
        proposed.participants is seen.participants
        and proposed.facts.get('stack_identity') == seen.facts.get('stack_identity')
        and controller_declined(producer, proposed) is True
        and controller_declined(producer, seen) is True
    )


def _same_stack_occurrence(proposed: Observation, seen: Observation, producer: Ability) -> bool:
    """A zone change preserves the stack member's identity, kind and copy evidence."""
    from pipeline.transforms.strategy.adventure_rules import AdventureExit

    before, after = dict(proposed.facts), dict(seen.facts)
    # The owner's graveyard is displaced. Exile has no destination owner.
    if isinstance(producer, AdventureExit) and (
        before.pop('destination_owner', None) != before.get('owner') or before.get('destination') != 'graveyard'
    ):
        return False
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
        or not _preserves_offer(outcome.proposed, seen, source)
        # Cast replay below checks all fields, including the displaced graveyard owner.
        or (
            port.origin == 'stack'
            and outcome.cast is None
            and not _same_stack_occurrence(outcome.proposed, seen, source)
        )
    ):
        return False
    if (
        outcome.returned is not None
        or outcome.cast is not None
        or (seen is not None and CANONICAL and (source.payment_component or ordinary_self(source)))
    ):
        # Derive the permitted changes from the exact proposal, including
        # the entry or cast that supplied a replacement outside graph.modifiers.
        keys = outcome.applied[1:] if outcome.returned or outcome.cast else outcome.applied
        modifiers = {edge.key: edge for edge in graph.modifiers} if keys else {}
        if any(key not in modifiers for key in keys):
            return False
        rules = [modifiers[key] for key in keys]
        if outcome.cast is not None:
            proven = cast_departure(graph, source, outcome.proposed, rules, outcome.cast)
        elif outcome.returned is not None:
            proven = returned_departure(graph, source, outcome.proposed, rules, outcome.returned)
        else:
            proven = apply_pending(source, outcome.proposed, rules)
        from pipeline.transforms.strategy.payment_receipts import same_evidence

        if proven != outcome or not same_evidence(proven.observed, seen):
            return False
    if port.event == 'permanent-sacrificed' and seen is not None and seen.event == port.event:
        from pipeline.transforms.strategy.payment_receipts import same_evidence

        # Authenticate the original payer and card before any listener-relative projection.
        if not same_evidence(outcome.proposed, replace(seen, completed=False)):
            return False
    witness = source.result_port(need.event)
    if not matches_trigger(source, listener, witness or port, listener.trigger_from):
        return False
    if (port.subject == 'player') != (need.subject == 'player'):
        return False
    if CANONICAL and port.event == 'life-total-set' and need.event in ('lifegain', 'life-loss-drain'):
        proposal = outcome.proposed
        player = proposal.facts.get('object')
        before = (proposal.resolution or {}).get(player, {}).get('life') if isinstance(player, str) else None
        if seen is None:
            if outcome.status != 'unknown':
                return False
            # Even an uncertain trigger cannot produce a gain or loss when
            # the proposed player's total already equals the printed amount.
            direction = 'gt' if need.event == 'lifegain' else 'lt'
            possible = compare_values(direction, source.quantity, before, strict=True)
            return False if possible is False else None
        if type(before) is not int:
            return None
        # A copied consequence cannot change its recipient, cause or amount.
        rules = {edge.key: edge for edge in graph.modifiers}
        if any(key not in rules for key in outcome.applied):
            return False
        proven = apply_pending(source, outcome.proposed, [rules[key] for key in outcome.applied])
        if proven != outcome:
            return False
        return cel.disjunction(
            replace(child, action=listener.source_id).check(need, holder=listener.object_id)
            for child in proven.consequences
        )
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
    if outcome.returned is not None and (
        need.event == 'permanent-leaves-battlefield' or need.event == port.event == 'permanent-sacrificed'
    ):
        # The sacrifice and departure survive. Neither death nor arrival in
        # the graveyard follows the substituted move (CR 700.4, 701.21a).
        seen = replace(seen, event=need.event)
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
            and (
                source.template
                or ordinary_self(source)
                or not isinstance(source.printed_result.subject, participants.Ref)
            )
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
        if isinstance(source.printed_result, ev.ReturnToPlay):
            from pipeline.transforms.strategy.provision_characteristics import return_view

            seen = return_view(graph, source, proposed, seen, need)
        seen, eligible = _entry_view(seen, need)
        if isinstance(source.printed_result, ev.ReturnToPlay):
            eligible = conjunction((eligible, _return_attachment(graph, source, seen, source.printed_result)))
        elif {'attached_to', 'recipient'}.intersection(seen.facts) and seen.facts.get('cast') is False:
            from pipeline.transforms.strategy.attachment_roles import entering_attached

            eligible = conjunction((eligible, entering_attached(graph, seen)))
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
            eligible = event_accepts(port.event, subject, need.event, token=seen.facts.get('token'), listener=need)
            seen = replace(seen, event=need.event)
        else:
            return False
    if (
        port.event == 'permanent-sacrificed'
        and seen.event == 'card-enters-graveyard'
        and need.subject == 'self'
        and not need.origin
    ):
        from pipeline.transforms.strategy.event_evidence import graveyard_listener_facts

        facts = seen.guard_facts()
        destination = facts.get('destination', RESULT_ZONE[port.event])
        checks = [eligible, cel.compare_values('eq', destination, 'graveyard')]
        if 'destination_player' in seen.facts:
            owner = seen.facts.get('object_owner', seen.facts.get('owner'))
            checks.append(cel.compare_values('eq', seen.facts['destination_player'], owner))
        eligible = conjunction(checks)
        seen = replace(seen, facts=graveyard_listener_facts(facts), payment_roles=None)
    bound = replace(seen, action=listener.source_id)
    zone = _counter_zone(need, bound) if need.event == 'counter-placed' else True
    return conjunction((original, eligible, zone, _card_witness(bound), bound.check(need, holder=listener.object_id)))
