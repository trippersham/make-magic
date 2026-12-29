"""Bind a Saga's quoted tap ability to the chapter that grants it (CR 715.2)."""

import re

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy import ability_participants as p
from pipeline.transforms.strategy.ability_proof import activation_source, is_holder_placement
from pipeline.transforms.strategy.compiler_diagnostics import RuleViolation
from pipeline.transforms.strategy.event_evidence import Ability
from pipeline.transforms.strategy.token_rules import Cost

_NUMERALS = ('I', 'II', 'III', 'IV', 'V', 'VI')


def chapter_threshold(line: str) -> int:
    """The chapter symbol fixes the threshold for a lore placement (CR 715.2)."""
    return _NUMERALS.index(line.rpartition(' | ')[2].partition(' — ')[0]) + 1


def chapter_line(line: str) -> bool:
    """A missing grant must not turn its quotation into an intrinsic action."""
    return ' — This Saga gains "' in line.rpartition(' | ')[2]


def _self(subject: object) -> bool:
    return isinstance(subject, p.Ref) and subject.origin == 'self' and not subject.role and not subject.via


def _creation(doc: ac.Extraction, name: str, body: str) -> bool:
    """Check the stated colorless token and nested quotation against this action alone."""
    definitions = [item.token for item in doc.tokens if item.definition == name]
    if len(definitions) != 1:
        return False
    token = definitions[0]
    types, _, subtype = token.type_line.removeprefix('Token ').partition(' — ')
    if (
        token.name
        or token.colors != []
        or token.keywords
        or not subtype
        or 'Creature' not in types.split()
        or len(token.lines) != 1
        or not token.abilities
    ):
        return False
    description = f'{token.power}/{token.toughness} colorless {subtype} {types.lower()}'
    return body == f"Create a {description} token with '{token.lines[0]}'"


def validate(action: ac.ActivatedAbility, doc: ac.Extraction, lines: list[str], card: dict) -> None:
    """Verify one declaration pair. Only an admitted grant can subsequently enable the use."""
    links = [
        (issuer, grant)
        for issuer in doc.abilities
        for grant in issuer.effects
        if isinstance(grant, ev.GrantResult) and grant.granted_ability == action.id
    ]
    if len(links) != 1:
        raise ValueError('A chapter action requires one grant')
    issuer, grant = links[0]
    text = lines[action.line - 1].rpartition(' | ')[2]
    chapter, _, command = text.partition(' — ')
    matches_quote = command == f'This Saga gains "{action.source_clause}"'
    if (
        chapter not in _NUMERALS
        or 'Saga' not in (card.get('type_line') or '').split()
        or not isinstance(issuer, ac.TriggeredAbility)
        or issuer.line != action.line
        or issuer.source_clause
        or issuer.targets
        or issuer.created_by
        or len(issuer.triggers) != 1
        or len(issuer.effects) != 1
        or not _self(grant.subject)
        or grant.line not in (None, action.line)
        or grant.until
        or grant.grant_amount
        or grant.optional
        or not action.source_clause
        or not matches_quote
        or not issuer.conditions
        or issuer.conditions[0] != chapter
        or any(
            label != chapter
            for condition in action.conditions
            for label in re.findall(r'\b[Cc]hapter ([IVX]+)\b', condition)
        )
    ):
        raise RuleViolation(
            'Unverified chapter grant or recipient',
            code='chapter-grant',
            expected='One trigger grants one unconditional quoted ability to self on this Saga line. '
            'Cite the chapter numeral on the issuer. The chapter rule supplies its threshold.',
            observed=f'Chapter {chapter!r}, issuer line {issuer.line}, issuer kind {issuer.kind}, '
            f'self={_self(grant.subject)}, matching quote={matches_quote}, '
            f'issuer condition count={len(issuer.conditions)}, first matches={issuer.conditions[:1] == [chapter]}',
        )
    # Archived answers also supplied a redundant explanation. Reject a
    # conflicting legacy assertion without using it to set the threshold.
    threshold = chapter_threshold(text)
    if len(issuer.conditions) > 1 and not re.search(
        rf'\bfrom less than {threshold} to at least {threshold}\b', issuer.conditions[1]
    ):
        raise RuleViolation(
            'A lore count alone cannot establish the chapter crossing',
            code='chapter-threshold',
            expected=f'Cite only the printed numeral {chapter}. Its threshold is {threshold}.',
            observed=f'Issuer on line {issuer.line}, conditions[1]={issuer.conditions[1]!r}',
        )
    trigger = issuer.triggers[0]
    if (
        not isinstance(trigger, ac.Trigger)
        or trigger.same_as
        or not is_holder_placement(trigger.match.as_endpoint(), 'lore')
    ):
        raise ValueError('A chapter needs lore placement on this holder')
    cost = action.cost.as_cost()
    if (
        cost != Cost(tap=True, mana=cost.mana)
        or not activation_source(action.line, action.source_clause, cost, lines)
        or action.targets
        or action.choices
        or action.payments
        or action.moves_library
        or len(action.effects) != 1
    ):
        raise ValueError('Unverified quoted chapter activation')
    effect = action.effects[0]
    if effect.line not in (None, action.line):
        raise ValueError('A chapter result must be in the quotation')
    body = action.source_clause.partition(': ')[2]
    if isinstance(effect, ev.ManaResult):
        if (
            _self(effect.subject)
            and effect.quantity == 1
            and not effect.spell_filter
            and body == f'Add {{{effect.symbol}}}.'
        ):
            return
    elif (
        isinstance(effect, ev.TokenResult)
        and effect.definition
        and _creation(doc, effect.definition, body)
        and effect.quantity == 1
        and isinstance(effect.subject, p.Object)
        and effect.subject.controller == 'you'
    ):
        return
    raise ValueError('Unsupported chapter action result')


def chapter_origin(action: ac.ActivatedAbility, edges: list[Ability]) -> Ability:
    """Keep the grant's actual key on both the payment and the result."""
    matches = [
        edge
        for edge in edges
        if edge.line == action.line
        and edge.output
        and edge.output.event == 'ability-granted'
        and edge.output.subject == 'self'
        and isinstance(value := edge.printed_result, ev.GrantResult)
        and value.granted_ability == action.id
    ]
    if len(matches) != 1:
        raise RuleViolation(
            'Missing admitted chapter grant',
            code='chapter-supplier',
            expected=(
                'An earlier admitted chapter grant on this line must name this quoted '
                'activation by ID. Check the supplier before the use.'
            ),
            observed=f'activation={action.id!r}, matching grants={len(matches)}',
        )
    return matches[0]


def supplies_activation(grant: Ability, edge: Ability) -> bool:
    """A successful grant on the same printed object can enable a distinct paid action."""
    value = grant.printed_result
    return (
        grant.key == edge.granted_by
        and grant.position == edge.position
        and grant.line == edge.line
        and grant.holder is None
        and edge.holder is None
        and isinstance(value, ev.GrantResult)
        and _self(value.subject)
        and isinstance(edge.declaration, ac.ActivatedAbility)
        and value.granted_ability == edge.declaration.id
    )
