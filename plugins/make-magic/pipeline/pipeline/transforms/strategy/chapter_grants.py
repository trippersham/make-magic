"""Bind a Saga's quoted tap ability to the chapter that grants it (CR 715.2)."""

import re
from collections.abc import Iterator, Mapping
from dataclasses import replace
from typing import TYPE_CHECKING

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy import ability_participants as p
from pipeline.transforms.strategy.ability_proof import activation_source, is_holder_placement
from pipeline.transforms.strategy.card_rules import Endpoint
from pipeline.transforms.strategy.compiler_diagnostics import RuleViolation
from pipeline.transforms.strategy.event_evidence import Ability, Observation
from pipeline.transforms.strategy.token_rules import Cost, token_type_line

if TYPE_CHECKING:
    from pipeline.transforms.strategy.conditional_edges import CompiledGraph

_NUMERALS = ('I', 'II', 'III', 'IV', 'V', 'VI')


def chapter_threshold(line: str) -> int:
    """The chapter symbol fixes the threshold for a lore placement (CR 715.2)."""
    return _NUMERALS.index(line.rpartition(' | ')[2].partition(' — ')[0]) + 1


def chapter_line(line: str) -> bool:
    """A missing grant must not turn its quotation into an intrinsic action."""
    return ' — This Saga gains "' in line.rpartition(' | ')[2]


def chapter_order(
    actions: Iterator[tuple[int, ac.Ability]], grants: Mapping[str, object]
) -> Iterator[tuple[int, ac.Ability]]:
    """Defer only a validated chapter use. Preserve wire coordinates and unrelated action order."""
    pending: dict[str, tuple[int, ac.Ability]] = {}
    seen: set[str] = set()
    for index, action in actions:
        if (
            isinstance(action, ac.ActivatedAbility)
            and action.id
            and grants.get(action.id) is action
            and action.id not in seen
        ):
            pending[action.id] = index, action
            continue
        yield index, action
        for result in action.effects:
            if isinstance(result, ev.GrantResult) and result.granted_ability:
                seen.add(result.granted_ability)
                if use := pending.pop(result.granted_ability, None):
                    yield use
    # Let chapter_origin report a missing supplier, even if its route was rejected.
    yield from pending.values()


def _chapter_placement(port: Endpoint) -> bool:
    """Keep the authored actor, ordinal and CEL tests. Every match must still place lore on this Saga."""
    if port != Endpoint(
        event='counter-placed', subject='self', actor=port.actor, fragment='', ordinal=port.ordinal, guards=port.guards
    ):
        return False
    kinds = set()
    for guard in port.guards:
        if guard.slot != 'object' or guard.snapshot != 'objects' or guard.fragment:
            return False
        if (kind := guard.requirements.get('counter_kind')) is not None:
            kinds.add(kind)
    return not port.guards or kinds == {'lore'}


def bind_chapter(edge: Ability, lines: list[str], card: dict) -> Ability:
    """An independent chapter's results share its own crossing, never a prior grant."""
    from pipeline.transforms.strategy.ability_restrictions import ChapterCrossing

    action = edge.declaration
    if not isinstance(action, ac.TriggeredAbility) or action.source_clause or action.created_by:
        return edge
    text = lines[action.line - 1]
    chapter, separator, _ = text.rpartition(' | ')[2].partition(' — ')
    if (
        not separator
        or chapter not in _NUMERALS
        or chapter_line(text)
        or 'Saga' not in (card.get('type_line') or '').split()
    ):
        return edge
    # The printed symbol supplies the threshold even when the author does not repeat it.
    citations = [action.conditions, *(result.conditions for result in action.effects)]
    if (
        any([c for c in conditions if c in _NUMERALS] not in ([], [chapter]) for conditions in citations)
        or len(action.triggers) != 1
        or not isinstance(trigger := action.triggers[0], ac.Trigger)
        or trigger.same_as
        or not _chapter_placement(trigger.match.as_endpoint())
    ):
        raise ValueError('A chapter needs consistent numerals and lore placement on this holder')
    # CR 715.2b supplies the kind as well as the crossing. Preserve the
    # authored trigger and never let a generic placement match another kind.
    if edge.trigger and not trigger.match.as_endpoint().guards:
        from pipeline.transforms.strategy.bindings import Guard

        lore = Guard.equals('counter_kind', 'lore')
        placement = edge.trigger.model_copy(update={'guards': [*edge.trigger.guards, lore]})
        edge = replace(edge, trigger=placement)
    return replace(edge, restrictions=(*edge.restrictions, ChapterCrossing(chapter_threshold(text))))


def _self(subject: object) -> bool:
    return isinstance(subject, p.Ref) and subject.origin == 'self' and not subject.role and not subject.via


def _creation(doc: ac.Extraction, name: str, body: str) -> bool:
    """Check the stated colorless token and nested quotation against this action alone."""
    definitions = [item.token for item in doc.tokens if item.definition == name]
    if len(definitions) != 1:
        return False
    token = definitions[0]
    types, _, subtype = token_type_line(token.type_line).partition(' — ')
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
        or not (issuer.conditions or grant.conditions)
        or (issuer.conditions and issuer.conditions[0] != chapter)
        or (grant.conditions and grant.conditions != [chapter])
        or len(issuer.conditions) > 2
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
            'Cite the chapter numeral on the issuer or its grant. The chapter supplies its threshold.',
            observed=f'Chapter {chapter!r}, issuer line {issuer.line}, issuer kind {issuer.kind}, '
            f'self={_self(grant.subject)}, matching quote={matches_quote}, '
            f'condition count={len(issuer.conditions)}, issuer conditions={issuer.conditions!r}, '
            f'grant conditions={grant.conditions!r}',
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
    if effect.line not in (None, action.line) or effect.optional:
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
        and effect.subject.token is True
        and not effect.tapped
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
                'An admitted chapter grant on this line must name this quoted '
                'activation by ID. Check the grant and its trigger.'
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


def intrinsic_operations(
    card: dict, position: int, edges: list[Ability], *, lines: Mapping[int, str], complete: bool
) -> Iterator[tuple[Ability, Endpoint]]:
    """CR 715.3-4. Expose conditional native actions, never triggered chapter results."""
    from pipeline.transforms.strategy.ability_restrictions import ChapterCrossing
    from pipeline.transforms.strategy.bindings import Guard
    from pipeline.transforms.strategy.fragments import compile_fragment

    if not compile_fragment('t:enchantment t:saga')(card):
        return
    source = Ability(
        card['name'],
        position,
        0,
        'counter-placed',
        card['type_line'],
        card.get('oracle_id'),
        counter_kind='lore',
        quantity=1,
    )
    lore = Guard.equals('counter_kind', 'lore')
    controller = Guard(condition='event.actor == event.object_controller')
    placement = Endpoint(
        event='counter-placed',
        subject='self',
        actor='you',
        fragment='t:saga',
        guards=[lore, controller, Guard(condition='event.amount == 1')],
    )
    keywords = card.get('keywords')
    if isinstance(keywords, list) and all(
        isinstance(k, str) and k.strip() and k.strip().casefold().replace('-', ' ') != 'read ahead' for k in keywords
    ):
        entry = Guard.equals('destination', 'battlefield')
        yield (
            replace(source, conditions=('As this Saga enters the battlefield.',)),
            placement.model_copy(update={'guards': [*placement.guards, entry]}),
        )

    chapters = {
        (edge.source_id.line, r.threshold)
        for edge in edges
        if edge.position == position and not edge.holder and edge.trigger and edge.source_id.line in lines
        for r in edge.restrictions
        if isinstance(r, ChapterCrossing)
    }
    if not chapters:
        return
    main = Guard(condition='event.own_main_phase && !event.priority')
    yield (
        replace(
            source,
            branch='precombat-main',
            occurrence=2,
            conditions=('As the precombat main phase of the controller begins.',),
        ),
        placement.model_copy(update={'guards': [*placement.guards, main]}),
    )
    # An unsupported chapter can raise the final threshold. Never retire a
    # Saga using only a lower bound on its greatest chapter number.
    for number, text in lines.items():
        symbol, dash, _ = text.rpartition(' | ')[2].partition(' — ')
        if (
            dash
            and re.fullmatch(r'[IVX]+(?:, [IVX]+)*', symbol)
            and (symbol not in _NUMERALS or (number, chapter_threshold(text)) not in chapters)
        ):
            return
    if complete:
        final = Guard(condition=f'event.counters >= {max(n for _, n in chapters)}')
        sacrifice = Endpoint(
            event='permanent-sacrificed',
            subject='self',
            actor='you',
            fragment='t:saga',
            origin='battlefield',
            guards=[lore, controller, final],
        )
        yield (
            replace(
                source,
                branch=sacrifice.event,
                quantity=None,
                counter_kind=None,
                occurrence=3,
                conditions=('No triggered chapter of this Saga is pending or on the stack.',),
            ),
            sacrifice,
        )


def _native_match(event: Observation, edge: Ability, port: Endpoint, origin: str | None) -> bool | None:
    """Bind optional provenance and holder evidence to this one native operation."""
    from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction
    from pipeline.transforms.strategy.fragments import compile_fragment

    holder = edge.object_id
    facts = event.facts
    face = event.objects.get(holder, {})
    zones = (None, 'battlefield', origin)
    if (
        face.get('zone') not in zones
        or facts.get('zone') not in zones
        or (origin is not None and facts.get('origin') not in (None, origin))
        or (event.event == 'counter-placed' and facts.get('destination') not in (None, 'battlefield'))
        or event.producer_key not in (None, edge.key)
        or event.action not in (None, edge.source_id)
        or event.cause not in (None, edge.source_id)
        or face.get('oracle_id') not in (None, edge.oracle_id)
    ):
        return False
    checks = [
        compare_values('eq', facts.get('source'), holder),
        event.check(port, holder=holder, producer=True),
    ]
    for controller in (
        facts.get('object_controller'),
        facts.get('source_controller'),
        facts.get('controller'),
        face.get('controller'),
    ):
        if controller is not None:
            checks.append(compare_values('eq', controller, facts.get('actor')))
    if port.is_battlefield_entry and 'type_line' in face:
        checks.append(compile_fragment('t:saga')(face))
    return conjunction(checks)


def bind_intrinsic(
    graph: 'CompiledGraph',
    position: int,
    proposal: Observation,
    *,
    entry: Observation | None = None,
    step: ac.Step | None = None,
    outstanding: tuple[Ability, ...] | None = None,
) -> bool | None:
    """Bind one native proposal to an entry, phase start or outstanding chapter snapshot.

    An explicit empty tuple asserts no outstanding chapters. An empty stack
    alone says nothing about triggers waiting to go on it (CR 715.4).
    """
    from pipeline.transforms.strategy.ability_restrictions import ChapterCrossing
    from pipeline.transforms.strategy.cel_predicates import compare_values, conjunction, disjunction

    if proposal.completed or (entry is not None and step is not None):
        return False
    origin = 'battlefield'
    if proposal.event == 'counter-placed':
        if entry is not None:
            branch = 'counter-placed'
            origin = entry.facts.get('origin')
            scope = disjunction(
                _native_match(entry, a, p, origin)
                for a, p in graph.native
                if a.position == position and p.event == entry.event and p.is_battlefield_entry
            )
            scope = conjunction(
                (
                    scope,
                    compare_values('eq', entry.facts.get('object'), proposal.facts.get('object')),
                    compare_values('eq', entry.facts.get('actor'), proposal.facts.get('actor')),
                )
            )
        elif step is not None:
            branch = 'precombat-main'
            scope = step == ac.Step(step='precombat-main', player='you')
        else:
            return None
    elif proposal.event == 'permanent-sacrificed':
        branch = proposal.event
        if outstanding is not None and any(not any(a is item for a in graph.abilities) for item in outstanding):
            raise ValueError('Outstanding ability belongs to another graph')
        scope = (
            None
            if outstanding is None
            else not any(
                item.position == position
                and not item.holder
                and any(isinstance(r, ChapterCrossing) for r in item.restrictions)
                for item in outstanding
            )
        )
    else:
        return False
    matches = disjunction(
        _native_match(replace(proposal, facts={'source': edge.object_id, **proposal.facts}), edge, port, origin)
        for edge, port in graph.native
        if edge.position == position and edge.branch == branch and port.event == proposal.event
    )
    return conjunction((scope, matches))
