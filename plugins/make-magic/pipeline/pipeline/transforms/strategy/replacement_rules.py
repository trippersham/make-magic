"""Qualify replace edges and apply them to a demonstrated pending occurrence.

Application preserves the original producer and its cause. No helper schedules
an Event, selects a board, or turns a static modifier into an independent output.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy import ability_participants as participants
from pipeline.transforms.strategy import corpus_actions
from pipeline.transforms.strategy.ability_events import (
    EntryCopy,
    LocalReplacement,
    ManaRetention,
    ReplacementResult,
    TokenMultiplier,
)
from pipeline.transforms.strategy.bindings import conjunction
from pipeline.transforms.strategy.card_rules import Endpoint
from pipeline.transforms.strategy.compiler_diagnostics import RuleViolation

if TYPE_CHECKING:
    from pipeline.transforms.strategy import ability_contract as ac
    from pipeline.transforms.strategy.event_evidence import Ability, AbilityKey, Observation


@dataclass(frozen=True)
class ReplacementEvidence:
    """An exclusive group belongs to one action, holder and checked declaration."""

    declaration: ReplacementResult
    pending: Endpoint | None
    source: AbilityKey | None
    group: tuple[AbilityKey, int]
    role: Literal['cause', 'original', 'replacement', 'modifier']


def _citation(value: ReplacementResult, text: str) -> None:
    import re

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
    if isinstance(claim, EntryCopy):
        if not re.search(r'\benters?(?: the battlefield)? as (?:a )?copy\b', command):
            raise ValueError('Entry copy requires a printed entry-copy replacement')
        if claim.added_ability and claim.added_ability not in clause:
            raise ValueError('An additional copied ability needs its own printed text')
    elif not re.search(r'\binstead\b', command):
        raise ValueError('Replacement requires a printed displacement clause')
    if isinstance(claim, TokenMultiplier):
        if 'under your control' in command and claim.match.actor != 'you':
            raise ValueError('Token creation must preserve the printed controller')
        factor = {2: 'twice', 3: 'three times'}.get(claim.factor)
        scales = (factor, f'{claim.factor} times') if factor else (f'{claim.factor} times',)
        if (
            not re.search(r'\btokens?\b', command)
            or not re.search(r'\bwould\b[^.]*\bcreat(?:e|ed)\b', command)
            or not any(re.search(r'\b' + re.escape(term) + r'\b', command) for term in scales)
        ):
            raise ValueError('Token multiplier requires printed pending creation and scale')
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


def qualify_local(edges: list[Ability], value: ReplacementResult, index: int, text: str) -> list[Ability]:
    """Bind both sides to unique admitted results in this action and route."""
    _citation(value, text)
    claim = value.replace
    if not isinstance(claim, LocalReplacement):
        raise ValueError('An external replacement must be declared as a static modifier')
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
    if source.replacement or outcome.replacement:
        raise ValueError('Ambiguous overlapping local replacements')
    if claim.consequence == 'counter-graveyard':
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
        pending = source.output
        role = 'original'
    evidence = ReplacementEvidence(value, pending, source.key, (source.key, index), role)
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


def copy_receipts(values: list[tuple[int, ev.Effect]], copies: list[tuple[int, ev.TokenResult]]) -> dict[int, int]:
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
            and set(relation.conditions) <= set(token.conditions)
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
    """Only the validated local self-copy path can issue a placeholder creation."""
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
            linked = copy_receipts(list(enumerate(edge.declaration.effects)), [(edge.result_index, result)])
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
        or isinstance(value.quantity, ev.CollectionSize)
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
    import re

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


def static_edge(
    action: ac.Ability, value: ReplacementResult, index: int, card: dict, position: int, number: int, text: str
) -> Ability:
    """Publish a cited input match without a trigger or production port."""
    from pipeline.transforms.strategy import ability_contract as ac
    from pipeline.transforms.strategy.event_evidence import Ability

    _citation(value, text)
    if (
        not isinstance(action, ac.StaticAbility)
        or action.modifies
        or action.payments
        or action.choices
        or action.requires
        or action.source_clause
        or value.line not in (None, action.line)
        or isinstance(value.replace, LocalReplacement)
    ):
        raise ValueError('External replacement needs its own unpriced static source')
    claim = value.replace
    pending = claim.match.as_endpoint() if isinstance(claim, (TokenMultiplier, EntryCopy)) else None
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
        result_index=index,
        occurrence=action.occurrence,
        conditions=(*action.conditions, *value.conditions),
    )
    return replace(edge, replacement=ReplacementEvidence(value, pending, None, (edge.key, index), 'modifier'))


def coverage_lines(edges: list[Ability], lines: list[str]) -> list[str]:
    """A verified modifier accounts for its clause, not unrelated source commands.

    The ordinary omission checker treats unsupported would/instead prose as a
    gap. Exclude only the exact clause already represented by a checked static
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
    if not isinstance(claim, LocalReplacement) or claim.consequence != 'counter-graveyard':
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
    context = replace(
        observation.context(),
        facts={**observation.facts, 'source': edge.object_id, 'listener': edge.object_id},
        action=edge.source_id,
    )
    verdict = conjunction(
        g.as_guard().check(observation.facts, observation.objects, observation.resolution, context=context)
        for g in result.guards
    )
    if verdict is True and result.conditions and not result.guards:
        verdict = None
    claim = result.replace
    if evidence.role == 'original':
        if isinstance(claim, LocalReplacement) and claim.optional:
            return True
        return None if verdict is None else not verdict
    return verdict


def match_modifier(modifier: Ability, observation: Observation) -> bool | None:
    """Require a pending occurrence of the right kind, actor and participant."""
    evidence = modifier.replacement
    if not evidence or evidence.role != 'modifier' or not evidence.pending:
        return False
    guards = [*evidence.pending.guards, *(g.as_guard() for g in evidence.declaration.guards)]
    pending = evidence.pending.model_copy(update={'guards': guards})
    bound = replace(observation, action=modifier.source_id)
    verdict = bound.check(pending, holder=modifier.object_id)
    if modifier.conditions and not evidence.declaration.guards:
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
        or not isinstance(evidence.declaration.replace, TokenMultiplier)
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
        quantity *= evidence.declaration.replace.factor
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
