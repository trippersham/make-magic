"""Translate resolved role assignments into the shared reader's instructions."""

import json
import re
from dataclasses import replace
from typing import Any

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy import ability_participants as p
from pipeline.transforms.strategy.ability_permissions import PermissionEffect, printed_permission
from pipeline.transforms.strategy.ability_resolution import PlayerLink, Scope, Supply, participant
from pipeline.transforms.strategy.bindings import Guard
from pipeline.transforms.strategy.card_rules import (
    BATTLEFIELD_ENTRY_EVENTS,
    COMMANDER_OWNER,
    Endpoint,
    RedirectToSource,
)
from pipeline.transforms.strategy.compiler_diagnostics import AuthorOmission, RuleViolation
from pipeline.transforms.strategy.corpus_actions import discover_limit
from pipeline.transforms.strategy.corpus_rules import _printed
from pipeline.transforms.strategy.fragments import compile_fragment, covers_all_permanents, object_fragment
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.instructions import Effect
from pipeline.transforms.strategy.mana_rules import IDENTITY
from pipeline.transforms.strategy.payment_selectors import cards_match
from pipeline.transforms.strategy.token_rules import Definition, Mana, TokenSpec, definitions


class DealerEndpoint(Endpoint):
    """A selected damage source has its own receipt, distinct from the victim's."""

    dealer_from: tuple[str, ...]


def requirements(item: ev.Evidence) -> dict[str, Any]:
    """The shared verifier checks the literal clause and its scope on expansion."""
    prior = [r for r in item.requires if isinstance(r, ev.RequiredEvent)]
    if len(prior) > 1:
        raise ValueError('Multiple prior Events at one scope require a conjunctive join')
    req = prior[0].as_required() if prior else None
    conditions = list(item.conditions)
    for requirement in item.requires:
        if requirement.clause not in conditions:
            conditions.append(requirement.clause)
    return {'conditions': conditions, 'requires': req}


def activation_guard(trigger: Endpoint, conditions: list[str], text: str) -> Endpoint:
    """Preserve an explicit activation restriction even on an unavailable paid outcome."""
    if trigger.event != 'ability-activated':
        return trigger
    printed = _printed(text).partition('"')[0].casefold()
    for clause in ("if it isn't a mana ability", 'if it is not a mana ability'):
        cited = clause in {condition.casefold().rstrip(',.') for condition in conditions}
        if f', {clause},' not in printed:
            if cited:
                raise ValueError('Unverified mana ability restriction')
            continue
        checks = [g.requirements['mana_ability'] for g in trigger.guards if 'mana_ability' in g.requirements]
        if checks:
            if any(check is not False for check in checks):
                raise ValueError('Contradictory activation guard')
            return trigger
        if not cited:
            raise ValueError('Missing nonmana activation restriction')
        return Endpoint.model_validate(
            {**trigger.model_dump(), 'guards': [*trigger.guards, Guard(condition='!event.mana_ability')]}
        )
    return trigger


def declined_payment(a: ac.Ability, text: str) -> str | None:
    """CR 118.12a. Corroborate a declared cost against the exact negative condition.

    Only a single named permanent type has an unambiguous match here. The
    author supplies both the selector and the result on declining the cost.
    """
    if not isinstance(a, ac.TriggeredAbility) or len(a.payments) != 1 or len(a.effects) != 1 or a.targets or a.choices:
        return None
    payment, effect = a.payments[0], a.effects[0]
    cost = payment.cost
    if (
        not payment.optional
        or payment.line != a.line
        or not cost.sacrifice
        or cost.sacrifice_count not in (None, 1)
        or cost.as_cost().model_dump(exclude_defaults=True, exclude={'sacrifice', 'sacrifice_count'})
        or effect.payment
        or effect.line not in (None, a.line)
    ):
        return None
    noun = cost.sacrifice.removeprefix('t:')
    if not cost.sacrifice.startswith('t:') or not noun.isalpha():
        return None
    printed = _printed(text).partition('"')[0].casefold()
    for condition in effect.conditions:
        clause = condition.casefold().removesuffix('.')
        if clause in (f'unless you sacrifice a {noun}', f'unless you sacrifice an {noun}') and printed.endswith(
            ' ' + clause + '.'
        ):
            return clause.removeprefix('unless ')
    return None


def _selection_original(source: object, rule: Definition) -> bool:
    """Only the exact resolution selector can share a rule's template enumeration."""
    return (
        isinstance(source, p.Object)
        and source.zone == 'battlefield'
        and source.snapshot == 'resolution'
        and source.controller == rule.controller
        and source.token is True
        and source.fragment == rule.selection
        and not (source.destination or source.guards)
    )


def _selection_subject(obj: p.Object | p.LinkedToken | p.ObjectRef, rule: Definition, scope: Scope) -> bool:
    """A direct subject describes the copy. A named choice identifies its original."""
    if isinstance(obj, p.Ref):
        if not isinstance(obj.origin, str) or obj.via:
            return False
        original = scope.single(obj, {'object'})
        slot = original.object_slot
        return (
            original.selection
            and slot is not None
            and slot.id == obj.origin
            and slot.mode == scope.mode
            and not (slot.targeting or slot.group_by or slot.distinct_from)
            and (original.single_selection or (isinstance(slot.count, p.PossibleCount) and slot.count.amount == 1))
            and _selection_original(slot.eligible, rule)
        )
    return (
        isinstance(obj, p.Object)
        and obj.token is not False
        and not obj.fragment
        and obj.zone in (None, 'battlefield')
        and obj.destination in (None, 'battlefield')
        and obj.snapshot == 'objects'
        and obj.controller in (None, rule.controller)
        and not obj.guards
    )


def explicit_selection_copy(creation: ev.Effect, annotation: ev.Effect) -> bool:
    """Recognize two descriptions of the same selection, never two creations.

    The shared rule owns the original selector and the copy. An explicit
    annotation may corroborate it only on the very same instruction. Keep
    additional restrictions and references on the ordinary validation path.
    """
    if not isinstance(creation, ev.TokenResult) or not isinstance(annotation, ev.CreatureCopy):
        return False
    rule = definitions().get(creation.rule) if creation.rule else None
    if not rule or not rule.selection or not creation.result_id:
        return False
    link, source = annotation.copy_result, annotation.original
    if not isinstance(link, p.Ref) or link.origin != creation.result_id or link.role or link.via:
        return False
    return (
        _selection_original(source, rule)
        and annotation.payment == creation.payment
        and annotation.line == creation.line
        and annotation.mode == creation.mode
        and annotation.optional == creation.optional
        and not (
            annotation.conditions
            or annotation.guards
            or annotation.requires
            or annotation.after
            or annotation.check
            or annotation.result_id
        )
    )


def _creation(
    value: ev.TokenResult, custom: dict[str, tuple[dict, TokenSpec]], extra: dict, link: PlayerLink | None
) -> dict:
    if bool(value.definition) == bool(value.rule) or not isinstance(value.subject, (p.Object, p.LinkedToken)):
        raise RuleViolation(
            'Identify one token rule or definition and its created object',
            code='token-creation',
            expected=(
                'Supply exactly one token rule or definition. The subject must describe the created object, '
                'including its controller if linked, instead of referencing an existing object.'
            ),
            observed=(
                f'rule={value.rule!r}, definition={value.definition!r}, '
                f'subject={value.subject.model_dump(by_alias=True)}'
            ),
        )
    obj = value.subject
    if isinstance(obj, p.LinkedToken) and not link:
        raise ValueError('Unresolved token creator')
    if (
        obj.token is False
        or obj.zone not in (None, 'battlefield')
        or obj.destination not in (None, 'battlefield')
        or obj.snapshot != 'objects'
    ):
        raise ValueError('Invalid created object selector')
    if value.rule:
        rule = definitions().get(value.rule)
        if not rule or not rule.type_line:
            raise ValueError('Unknown token rule or missing copy lineage')
        fields = {'token_type': rule.type_line}
        extra['rule'] = value.rule
        template = rule
    else:
        if value.definition not in custom:
            raise RuleViolation(
                'Missing or incomplete custom token definition',
                code='token-definition',
                expected=(
                    'Use a unique token definition with the matching name, verified '
                    'characteristics and supported quoted abilities. Check the referenced token '
                    'first.'
                ),
                observed=f'definition={value.definition!r}, admitted definitions={sorted(custom)!r}',
            )
        fields, extra['token_card'] = custom[value.definition]
        template = extra['token_card']
    characteristics = {
        'type_line': fields['token_type'],
        'colors': fields.get('token_colors', getattr(template, 'colors', None)),
        'power': fields.get('token_power', getattr(template, 'power', None)),
        'toughness': fields.get('token_toughness', getattr(template, 'toughness', None)),
        'name': template.name,
        'keywords': template.keywords,
        'cmc': 0,
    }
    if compile_fragment(obj.fragment)(characteristics) is not True:
        raise ValueError('The created definition cannot establish its selector')
    # A count stays symbolic on the qualified result until the caller supplies its pool.
    extra.update(tapped=value.tapped, quantity=value.quantity if isinstance(value.quantity, int) else None)
    return dict(
        subject='created',
        actor='either' if link else obj.controller or 'you',
        fragment=obj.fragment,
        guards=[g.as_guard() for g in obj.guards],
        **fields,
    )


_CARD_LIST = r'(?:an? [^.,:;]+ card, )+or an? [^.,:;]+ card'


def _verify_search_list(text: str, fragment: str) -> None:
    """A list of alternatives cannot lose a qualifier on an individual arm."""
    body = _printed(text).casefold()
    match = re.search(rf'library for ({_CARD_LIST})(?:, | and )reveals? ', body)
    if not match:
        return

    # Collapse a complete permanent-type union for comparison only. Keep
    # the submitted fragment unchanged for traversal.
    def condense(group: re.Match[str]) -> str:
        return 't:permanent' if covers_all_permanents(group[0]) else group[0]

    terms = re.sub(r'\([^()]*\)', condense, object_fragment(fragment.casefold()))
    if terms.startswith('(') and terms.endswith(')'):
        terms = terms[1:-1].strip()
    arms = [arm[1:-1] if arm.startswith('(') and arm.endswith(')') else arm for arm in terms.split(' or ')]
    for phrase in match[1].split(', '):
        for arm in arms:
            if cards_match(phrase.removeprefix('or '), 1, arm):
                arms.remove(arm)
                break
        else:
            raise ValueError('Unverified library selection')
    if arms:
        raise ValueError('Additional library selection')


def _search(value: ev.SearchResult, scope: Scope, link: PlayerLink | None, text: str) -> dict:
    if link:
        # The target establishes who searches. Its filters belong only to the
        # original selection, never to the card that player finds.
        if (
            not isinstance(value.subject, p.Ref)
            or link.role != 'controller-before-move'
            or value.library_owner != value.subject
        ):
            raise ValueError('Search requires the same selected controller and library owner')
        actor = participant(scope.linked_player(link))
        if actor.fields['actor'] == 'either':
            raise ValueError('Search needs a known controller of the selected permanent')
    else:
        actor = scope.single(value.subject, {'player'})
        if value.library_owner:
            owner = scope.single(value.library_owner, {'player'})
            # Only a direct selector carries an explicit empty guard list.
            if owner.fields != actor.fields and not (
                p.is_unguarded_you(value.subject) and p.is_unguarded_you(value.library_owner)
            ):
                raise ValueError('Separate library owner requires its own assignment')
    if not value.found:
        return actor.fields.copy()
    if actor.fields.get('guards') or actor.fields['actor'] == 'either':
        raise ValueError('Unresolved searcher for the selected card')
    _verify_search_list(text, value.found.fragment)
    obj = participant(value.found)
    # Unrestricted control of a library card says nothing about its owner.
    # Resolve the searcher and library independently before accepting it.
    if CANONICAL and value.found.controller == 'either':
        compatible = value.library_owner == value.subject or (
            p.is_unguarded_you(value.subject) and p.is_unguarded_you(value.library_owner)
        )
    else:
        compatible = value.found.controller in (None, actor.fields['actor'])
    if value.found.zone != 'library' or not compatible:
        raise ValueError('Search needs a library selection by the same actor')
    # The search supplies the selection in the library. A later entry must
    # have its own receipt and cite this found role.
    if value.found.destination == 'battlefield':
        if not value.result_id:
            raise ValueError('A search with a battlefield destination needs a named selection')
        obj.fields.pop('destination')
    return {**obj.fields, 'actor': actor.fields['actor']}


def _commands(text: str, kind: str) -> str:
    """Check the opening instructions of a single, unquoted ability."""
    body = _printed(text).casefold().removesuffix('.')
    if '"' in body:
        return ''
    if kind == 'triggered':
        body = body.partition(', ')[2]
    elif kind == 'activated':
        body = body.partition(': ')[2]
    return body


def _reveal_citation(value: ev.RevealResult, kind: str, text: str) -> ev.RevealResult:
    """Check equivalent citations without changing the declaration or its output.

    A named top reveal must pass the complete own-library command check.
    Its explicit actor stays on the output. Adjacent parts of a symbolic
    quantity must reproduce the exact printed command together.
    """
    obj = value.subject
    if not value.from_top or not value.result_id or not isinstance(obj, p.Object) or kind == 'static':
        return value
    conditions = value.conditions
    command = 'reveal the top x cards of your library'
    if (
        len(conditions) == 2
        and conditions[0].casefold() == command
        and conditions[1].casefold().startswith('where x is ')
    ):
        conditions = [', '.join(conditions)]
    if (
        obj.controller == 'you'
        and len(conditions) == 1
        and conditions[0].casefold().startswith(command + ', where x is ')
        and conditions[0].casefold().removesuffix('.') == _commands(text, kind).partition('. ')[0]
    ):
        obj = obj.model_copy(update={'controller': None})
    return value.model_copy(update={'subject': obj, 'conditions': conditions})


def _searcher_reveals(actor: str, text: str, scope: Scope, kind: str) -> bool:
    """Corroborate a single reveal within the search command.

    The found role identifies the card. A separate instruction to reveal
    that card can have a different actor.
    """
    body = _printed(text).casefold()
    if '"' in body or body.count('search') != 1 or body.count('reveal') != 1:
        return False
    if actor == 'you':
        search, reveal = r'(?:you may )?search your library', 'reveal'
    elif actor == 'opponent':
        search, reveal = r'(?:an|target) opponent searches their library', 'reveals'
    else:
        return False
    # Commas can separate alternative card descriptions. Do not carry
    # the searcher's identity across an intervening instruction.
    command = rf'{search} for ([^.,:;]+|{_CARD_LIST})(?:, | and ){reveal} (?:it|them|those cards)'
    if kind == 'triggered':
        # Use the resolved route, independent of the wording of its header.
        triggers = scope.names.get('trigger', [])
        if len(triggers) != 1:
            return False
        trigger = triggers[0]
        header, _, body = body.partition(', ')
        if not header or '.' in header:
            return False
        if trigger.event == 'upkeep-begins' and trigger.kind == 'player':
            # The player must also be the explicitly named optional searcher.
            if trigger.fields['actor'] != actor or actor != 'you':
                return False
            command = rf'if [^.,:;]+, (?=you may ){command}'
        elif trigger.event not in BATTLEFIELD_ENTRY_EVENTS or trigger.fields['subject'] != 'self':
            return False
        match = re.fullmatch(rf'{command}(?:, [^.:;]+)?\.?', body)
    else:
        match = re.search(rf'(?:^|[.:] ){command}\b', body)
    # Another coordinated command can introduce its own acting player.
    return bool(match and ' and ' not in match[1])


def _found_controller(actor: str, guards: list[Guard], text: str) -> str:
    """An explicit entry assignment supersedes the putting player, never the search receipt."""
    for guard in guards:
        for fact, value in guard.requirements.items():
            if fact in ('actor', 'object_controller') and value in ('you', 'opponent'):
                return str(value)
        if any(
            guard.links(role, owner) for role in ('actor', 'object_controller') for owner in ('owner', 'object_owner')
        ):
            return 'either'  # The guard binds the entrant to its actual owner.
    # A printed exception needs an executable guard. Control of a trigger
    # participant on the same line says nothing about this placement.
    printed = _printed(text).casefold()
    if re.search(r'\bonto the battlefield [^.,]*?under [^.,]+? control\b', printed):
        raise ValueError('Missing controller assignment for the found permanent')
    other = 'an opponent' if actor == 'you' else 'you'
    if re.search(
        rf'\b(?:{other}|another player|another opponent) (?:may )?puts? [^.,]+ onto the battlefield\b', printed
    ):
        raise ValueError('A different putting player needs a separate assignment')
    return actor


def _trigger_amount(scope: Scope, value: ev.Incoming) -> None:
    """Resolve the supplier in each alternative before admitting the dependent output."""
    if value.property == 'amount':
        source = p.DirectRef.model_validate({'from': value.origin, 'role': 'source', 'via': None})
        if scope.damage_source(source):
            return
        if CANONICAL:
            player = p.DirectRef.model_validate({'from': value.origin, 'role': None, 'via': None})
            if scope.single(player, {'player'}).event in ('life-loss-drain', 'lifegain'):
                return
            raise ValueError('An amount requires a damage or life change trigger')
        raise ValueError('A hit amount requires a damage trigger')
    else:
        spell = p.DirectRef.model_validate({'from': value.origin, 'role': None, 'via': None})
        if scope.single(spell, {'spell'}).event != 'spell-cast':
            raise ValueError('Mana spent requires a cast trigger')


def _second_role(scope: Scope, value: ev.DamageResult | ev.AttachmentResult, guards: list[Guard]) -> tuple[str, ...]:
    role = 'dealer' if isinstance(value, ev.DamageResult) else 'attachment'
    if isinstance(value, ev.DamageResult) and isinstance(value.source, p.Ref) and scope.damage_source(value.source):
        # The trigger supplies the dealer. Its primary participant is still the victim.
        event = scope.names['trigger'][0].event
        assert event is not None
        guards.append(
            Guard(
                slot='dealer',
                condition=f'event.dealer == event.trigger_dealer && event.trigger_event == {json.dumps(event)}',
            )
        )
        return ()
    source = scope.single(value.source, {'object', 'spell'})
    if source.fields['subject'] == 'self':
        guards.append(Guard(condition=f'event.{role} == event.source'))
        return ()
    if (
        source.fields.get('guards')
        or source.fields.get('token') is not None
        or source.fields.get('origin') not in (None, 'battlefield')
        or source.fields.get('destination')
        or (role != 'attachment' and source.fields.get('snapshot', 'objects') != 'objects')
        or not source.fields.get('fragment')
        or (source.receipt and (not source.selection or role != 'dealer'))
    ):
        raise RuleViolation(
            f'Unsupported restriction on the {role} role',
            code=f'{role}-restriction',
            expected=(
                'A nonempty source fragment with origin battlefield or null, no guards, token filter or destination. '
                'A dealer requires snapshot=objects. Only a dealer selection may use a receipt.'
            ),
            observed=(
                f'{role} from={getattr(value.source, "origin", None)!r}, selection={source.selection}, '
                f'receipt={source.receipt!r}, fields={source.fields}'
            ),
        )
    actor = source.fields['actor']
    guards.append(
        Guard(
            slot=role,
            snapshot=source.fields.get('snapshot', 'objects'),
            fragment=source.fields['fragment'],
            condition=None if actor == 'either' else f'event.{role}_controller == {json.dumps(actor)}',
        )
    )
    return (source.receipt,) if source.receipt else ()


def _kinds(value: ev.Effect) -> set[str]:
    if isinstance(value, (ev.PlayerResult, ev.CountedResult, ev.LifeTotalResult, ev.VoteResult)):
        return {'player'}
    if isinstance(value, ev.SpellResult) and value.event == 'spell-cast' and isinstance(value.subject, p.Ref):
        # Only a cast can put a selected card on the stack. Check the
        # actual selection and permission before accepting an object here.
        return {'spell', 'object'}
    if isinstance(value, (ev.SpellResult, ev.CounterSpell, ev.CounterUnlessPaid)):
        return {'spell'}
    if isinstance(value, (ev.CounterAbility, ev.ActivationResult)):
        return {'ability'}
    if isinstance(value, ev.CounterEither):
        return {'ability', 'spell'}
    if isinstance(value, (ev.DamageResult, ev.AttachmentResult, ev.PlacementResult)):
        return {'object', 'player'}
    if isinstance(value, ev.GrantResult):
        return {'object', 'player', 'spell'}
    if isinstance(value, ev.ObjectResult) and value.event in ('card-exiled', 'card-enters-graveyard'):
        # A spell can leave the stack without being countered, even if it is a copy.
        return {'spell', 'object'}
    if isinstance(value, (ev.ManaResult, ev.TypeGrantResult)):
        return {'spell', 'object'}
    return {'object'}


def _cast_types(fragment: str) -> str:
    """Render a declared card type or pair for comparison with the printed selection."""
    from pipeline.transforms.strategy.fragments import _CARD_TYPES

    if fragment.startswith('(') and fragment.endswith(')'):
        fragment = fragment[1:-1]
    terms = fragment.split(' or ')
    if len(terms) > 2 or any(not t.startswith('t:') or t[2:] not in _CARD_TYPES or t == 't:land' for t in terms):
        raise ValueError('Unverified card type for a cast')
    return ' or '.join(t[2:] for t in terms)


def _cast_from_group(
    value: ev.SpellResult, source: Supply, scope: Scope, commands: list[str], conditions: list[str]
) -> None:
    """Check the stopping condition on the cast, leaving the rest of the exile unfiltered."""
    target = [s for options in scope.names.values() for s in options if s.selection]
    if (
        len(target) != 1
        or not target[0].single_target
        or target[0].kind != 'player'
        or target[0].fields['actor'] != 'opponent'
        or source.event != 'card-exiled'
        or source.fields.get('origin') != 'library'
        or source.fields['actor'] != 'opponent'
        or len(value.guards) != 1
    ):
        raise ValueError('Require the selected library, the local exile and a cast restriction')
    guard = value.guards[0].as_guard()
    noun = _cast_types(guard.fragment)
    article = 'an' if noun[0] in 'aeiou' else 'a'
    permission = 'you may cast that card without paying its mana cost'
    if (
        guard != Guard(fragment=guard.fragment)
        or conditions != [permission]
        or commands[:2]
        != [
            f'target opponent exiles cards from the top of their library until they exile {article} {noun} card',
            permission,
        ]
    ):
        raise ValueError('The cast must select the card that ends the exile')


def _cast_card(value: ev.SpellResult, scope: Scope, text: str, kind: str) -> None:
    """Corroborate a cast by the ability controller, independently of the card's owner."""
    ref = value.subject
    if (
        not isinstance(ref, p.Ref)
        or not isinstance(ref.origin, str)
        or not (kind == 'activated' or (kind == 'triggered' and 'trigger' in scope.names))
        or value.mode
    ):
        raise ValueError('A cast needs one card on the same route')
    source = scope.single(ref, {'object'})
    commands = _commands(text, kind).split('. ')
    conditions = [c.casefold().removesuffix('.') for c in value.conditions]
    if kind == 'triggered' and source.selection:
        # A graveyard target has no separate battlefield targeting port.
        # Its full selector remains on the cast itself.
        fields = source.fields
        noun = _cast_types(fields['fragment'])
        command = f'you may cast target {noun} card from your graveyard this turn'
        if (
            not source.single_target
            or fields['origin'] != 'graveyard'
            or fields['actor'] != 'you'
            or fields['destination']
            or fields['token']
            or fields['snapshot'] != 'objects'
            or commands != [command]
            or conditions not in (['you may', 'this turn'], [command])
        ):
            raise ValueError('Unverified graveyard cast selection')
        return

    # The earlier operation must be admitted. Its local input alone
    # cannot prove success, nor can an exile on a different action.
    selected = scope.spell_inputs.get(ref.origin)
    if not source.receipt or not selected or selected.kind != 'object' or source.fields['subject'] != 'deck':
        raise ValueError('Missing local exile for the cast')
    fields = selected.fields
    if fields.get('token') or fields.get('snapshot') != 'objects':
        raise ValueError('Missing eligible card selection for the cast')
    if kind == 'activated':
        if fields.get('fragment') or fields.get('guards') or source.selection:
            raise ValueError('The original exile cannot narrow its selection to the stopping card')
        _cast_from_group(value, source, scope, commands, conditions)
        return
    noun = _cast_types(fields['fragment'])
    citation = ', and '.join(conditions)
    if commands.count(citation) != 1:
        raise ValueError('The cast must cite the complete permission')
    before = commands[: commands.index(citation)]
    article = 'an' if noun[0] in 'aeiou' else 'a'
    if (
        source.event == 'card-exiled'
        and fields['origin'] == 'library'
        and fields['actor'] == 'you'
        and citation == 'for as long as that card remains exiled, you may cast it'
        and before
        and before[0].endswith(' of your library')
        and before.count(f'you may exile {article} {noun} card from among them') == 1
    ):
        return
    if source.event == 'recursion-from-graveyard' and source.fields.get('destination') == 'exile':
        zone = {'you': 'your graveyard', 'opponent': "an opponent's graveyard"}.get(fields['actor'])
        permission = 'you may cast it this turn'
        spending = 'mana of any type can be spent to cast that spell'
        if (
            selected.single_target
            and fields['origin'] == 'graveyard'
            and zone
            and before == [f'exile target {noun} card from {zone}']
            and citation in (permission, f'{permission}, and {spending}')
        ):
            return
    raise ValueError('Cast needs a verified move to exile and its own permission')


def _keyword(value: ev.KeywordEffect, scope: Scope, extra: dict) -> Effect:
    if value.guards or value.result_id:
        raise ValueError('A derived keyword cannot declare a separate result or guard')
    if value.rule == 'earthbend':
        land = scope.single(value.participant, {'object'})
        if (
            land.fields.get('fragment') != 't:land'
            or land.fields['actor'] != 'you'
            or land.fields.get('guards')
            or land.fields.get('origin') not in (None, 'battlefield')
            or land.fields.get('destination')
            or land.fields.get('snapshot', 'objects') != 'objects'
            or land.fields.get('token') is not None
        ):
            raise ValueError('Earthbend selects a land you control')
        return Effect(output=None, earthbend=True, **extra)
    who = scope.single(value.participant, {'player'})
    if who.fields.get('guards'):
        raise ValueError('Unsupported Investigate player restriction')
    return Effect(
        output=Endpoint(
            event='token-created',
            subject='created',
            actor=who.fields['actor'],
            fragment='',
            token_type=definitions()['clue'].type_line,
        ),
        rule='clue',
        quantity=value.quantity if isinstance(value.quantity, int) else None,
        investigate=True,
        **extra,
    )


def _response(value: ev.ResponseOnly, scope: Scope, extra: dict) -> Effect:
    response = value.response.as_response()
    kinds = {'spell', 'ability'} if response.kind == 'either' else {response.kind}
    try:
        slots = scope.resolve(value.action, kinds)
    except RuleViolation as exc:
        if not CANONICAL:
            raise
        raise exc.nested('/response/action') from exc
    if (
        value.guards
        or value.result_id
        or {s.kind for s in slots} != kinds
        or any(
            not s.selection
            or s.fields['fragment']
            or s.fields.get('guards')
            or s.fields['actor'] != 'either'
            or s.fields.get('origin') not in (None, 'stack')
            for s in slots
        )
    ):
        raise ValueError('Unsupported restriction on the selected stack action or replacement')
    if value.replacement:
        ref = value.replacement
        if response.operation != 'change' or ref.origin != 'self' or ref.via or ref.role:
            if CANONICAL:
                raise RuleViolation(
                    'Unresolved replacement participant',
                    code='invalid-effect',
                    suffix='/response/destination',
                    expected='Only the source is supported. Use destination.from=self, role and via null.',
                    observed=ref.model_dump_json(),
                )
            raise ValueError('Unresolved replacement participant')
        directed = RedirectToSource.model_validate(response.model_dump())
        return Effect(response=directed, output=directed.target(), **extra)
    event = 'spell-or-ability-countered' if response.kind == 'either' else response.kind + '-countered'
    port = (
        Endpoint(event=event, subject='deck', origin='stack', actor='either', fragment='')
        if response.operation == 'counter'
        else None
    )
    return Effect(response=response, output=port, **extra)


def damage_assignments(scope: Scope, value: ev.Effect) -> list[Scope]:
    """Bind a result and its success test to the same alternative of a mixed hit.

    Each route has one receipt. An independent success test may follow either
    hit, while a use of the recipient must keep its kind and identity.
    Leave incompatible references intact for the ordinary scope diagnostics.
    """
    if value.result_id and value.result_id in scope.names:
        return []
    subject = (
        value.recipient
        if isinstance(value, (ev.DamageResult, ev.AttachmentResult))
        else getattr(value, 'subject', None)
    )
    if isinstance(subject, p.Ref) and isinstance(subject.origin, str) and not subject.via:
        name = subject.origin
        if (
            isinstance(value, ev.DamageResult)
            and value.result_id
            and subject.role in (None, 'subject')
            and (choices := scope.mixed_damage(name, selection=True))
        ):
            return [replace(scope, names={**scope.names, name: [choice]}) for choice in choices]
        if subject.role == 'recipient' and (hits := scope.mixed_damage(name)):
            return [replace(scope, names={**scope.names, name: [hit]}) for hit in hits if hit.kind in _kinds(value)]
    if value.after:
        name = value.after[0].origin
        return [replace(scope, names={**scope.names, name: [hit]}) for hit in scope.mixed_damage(name)]
    return []


def prerequisite(value: ev.Effect, scope: Scope, *, independent: bool) -> tuple[str, ...]:
    """Resolve success separately from assignment of the result's participant.

    The reader can enforce only the case where the ordinary object receipt
    already proves success. A direct edge can also require a distinct result.
    """
    if not value.after:
        return ()
    ref = value.after[0]
    if not independent:
        subject = getattr(value, 'subject', None)
        if (
            not isinstance(subject, p.Ref)
            or ref.origin != subject.origin
            or subject.via
            or ref.role not in (None, subject.role)
            or any(not s.receipt or s.selection for s in scope.resolve(subject, {'object'}))
        ):
            raise ValueError('An ordered prerequisite needs an independent receipt')
        return ()

    # An explicit action or an unqualified name requires the operation's
    # success. Resolve its actual port so scope, payment and receipt checks
    # still apply. A search can expose the found object as its primary port.
    options = scope.names.get(ref.origin)
    role = ref.role
    if options and (role in (None, 'action') or (role == 'subject' and options[0].event == 'search-library')):
        role = options[0].role
    # Success belongs to the operation. A draw can authorize a discard
    # without making the drawing player the card that gets discarded.
    prior = scope.single(
        p.DirectRef.model_validate({'from': ref.origin, 'role': role, 'via': None}), {'object', 'player', 'spell'}
    )
    if not prior.receipt or prior.selection or not prior.event:
        raise ValueError('Only an earlier result can satisfy an ordered prerequisite')
    return (prior.receipt,)


def _occurrence(fields: dict[str, Any]) -> dict[str, Any]:
    """An alternative predicate cannot change the controller, zone or snapshot."""
    return {key: val for key, val in fields.items() if key not in ('fragment', 'guards')}


def _alternative_guard(options: list[dict[str, Any]]) -> Guard:
    """Require a matching fragment and all of its own guards on the same object."""
    return Guard(
        any_of=[
            [
                Guard(fragment=option.get('fragment', ''), snapshot=option.get('snapshot', 'objects')),
                *option.get('guards', []),
            ]
            for option in options
        ]
    )


def target_alternatives(slot: p.Declaration, supplies: list[Supply]) -> list[Supply]:
    """Issue one target receipt for the alternative filters of one named object slot.

    Keep the declaration intact for participant binding and resolution. Only the
    projection shared by the announcement and its dependent results needs a union.
    """
    if not isinstance(slot, p.NamedParticipant) or not slot.targeting or len(supplies) < 2:
        return supplies
    first = supplies[0]
    common = _occurrence(first.fields)
    if any(s.kind != 'object' or _occurrence(s.fields) != common for s in supplies):
        return supplies
    options = [s.fields for s in supplies]
    fragments = [o['fragment'].strip() for o in options]
    if all(fragments) and all(o['guards'] == first.fields['guards'] for o in options):
        # OR has the lowest precedence in a fragment. Each validated expression
        # retains its conjunctions, including any nested alternatives.
        fragment = ' or '.join(fragments)
        try:
            compile_fragment(fragment)
        except ValueError:
            # Individually valid filters can exceed the fragment limit together.
            # Keep the full predicates in separate guard branches below.
            pass
        else:
            return [replace(first, fields={**first.fields, 'fragment': fragment})]
    fields = {**common, 'fragment': '', 'guards': [_alternative_guard(options)]}
    return [replace(first, fields=fields)]


def _holder_power(value: ev.Power, scope: Scope) -> None:
    """Keep the linked property on the result. An independent object needs its own assignment."""
    ref = value.origin
    if ref.origin != 'self' or ref.via or ref.role not in (None, 'subject'):
        raise ValueError('Quantity requires a linked power assignment')
    scope.single(ref, {'object'})


def lower(
    value: ev.Effect,
    scope: Scope,
    extra: dict[str, Any],
    custom: dict[str, tuple[dict, TokenSpec]],
    grants: dict[str, Mana | ac.StaticAbility | ac.ActivatedAbility],
    *,
    text: str,
    kind: str,
    player_link: PlayerLink | None = None,
    exile_route: bool = False,
    entry_targets: frozenset[str] = frozenset(),
    declined: bool = False,
) -> tuple[Effect, tuple[str, ...]]:
    """Only alternatives of the primary role can enter the shared OR receipt list."""
    if isinstance(value, (ev.CreatureCopy, ev.SpellCopy)):
        from pipeline.transforms.strategy.provision_copies import lower_copy

        return lower_copy(value, scope, extra)
    if isinstance(value, ev.RuleResult):
        raise ValueError('Non-Event results require dedicated admission')
    if isinstance(value, ev.ReplacementResult):
        raise ValueError('Replacement evidence requires the direct graph builder')
    if isinstance(value, ev.MissingResult):
        raise AuthorOmission(value.unavailable)
    if isinstance(value, ev.StaticProperty):
        if value.guards or value.result_id:
            raise RuleViolation(
                'Unsupported property restriction',
                code='property-restriction',
                expected='Static properties lack guards and result_id support. Preserve printed limits as gaps.',
                observed=f'property={value.property!r}, guards={value.guards!r}, result_id={value.result_id!r}',
            )
        return Effect(output=None, property=value.property, **extra), ()
    if isinstance(value, ev.KeywordEffect):
        return _keyword(value, scope, extra), ()
    if isinstance(value, ev.ResponseOnly):
        return _response(value, scope, extra), ()
    event = value.event
    guards = [g.as_guard() for g in value.guards]
    if declined:
        # The verified optional price already binds this result to its decline.
        # Preserve the condition even when the author omits the redundant guard.
        unpaid = Guard(slot='action', condition='!event.paid')
        if unpaid not in guards:
            guards.append(unpaid)
    guards.extend(extra.pop('_holder_guards', ()))
    fields: dict[str, Any]
    origins: tuple[str, ...] = ()
    dealer: tuple[str, ...] = ()
    incoming = ev.incoming_value(value)
    if incoming:
        _trigger_amount(scope, incoming)
    if isinstance(value, ev.TokenResult):
        if ev.is_effective_x(value.quantity) and kind not in ('spell', 'activated'):
            raise ValueError('A resolving amount needs a cast or activation')
        if value.rule and (definition := definitions().get(value.rule)) and definition.selection:
            # A selection copies the eligible token on the chosen route.
            # No template or count can be attached to that selection.
            obj = value.subject
            if (
                value.definition
                or value.guards
                or value.result_id
                or value.tapped is not None
                or value.quantity not in (None, 1)
                or not _selection_subject(obj, definition, scope)
            ):
                raise RuleViolation(
                    'Unsupported restriction on a token selection',
                    code='token-selection',
                    expected=(
                        'Use a direct token subject at the objects snapshot or name one non-targeted '
                        'choice in the same mode. The original must match the rule exactly at resolution. '
                        'Preserve additional restrictions as gaps if needed.'
                    ),
                    observed=(
                        f'rule={value.rule!r}, subject={obj.model_dump(by_alias=True)}, quantity={value.quantity!r}, '
                        f'definition={value.definition!r}, result_id={value.result_id!r}, '
                        f'tapped={value.tapped!r}, guards={len(value.guards)}'
                    ),
                )
            return Effect(rule=value.rule, output=None, **extra), ()
        fields = _creation(value, custom, extra, player_link)
    elif isinstance(value, ev.ObjectResult) and isinstance(value.subject, ev.Commander):
        fields = {
            'subject': 'deck',
            'actor': 'you',
            'fragment': '',
            'origin': 'command',
            'destination': 'hand',
            'token': False,
        }
        # This selector supplies both zones implicitly. Ground the endpoints
        # in one source span without prescribing the verb or word order.
        zones = {fields['origin'], fields['destination']}
        if not any(zones.issubset(command.split()) for command in _commands(text, kind).split('. ')):
            raise ValueError('Cite both zones of the declared transfer on its own instruction')
        if any(quote not in _printed(text) for quote in value.conditions):
            raise ValueError('The commander transfer must cite its own source')
        guards.append(Guard(condition=COMMANDER_OWNER))
    elif (
        isinstance(value, ev.ObjectResult)
        and event in ('permanent-returned', 'permanent-destroyed')
        and isinstance(value.subject, p.Ref)
        and scope.damage_source(value.subject)
    ):
        # The damage recipient stays on the trigger. Only an incoming damage
        # witness can bind the permanent, including when a spell chose it.
        fields = {'subject': 'deck', 'actor': 'either', 'fragment': '', 'origin': 'battlefield'}
        if event == 'permanent-returned':
            fields['destination'] = 'hand'
        guards.append(Guard(condition='event.object == event.dealer'))
    elif (
        isinstance(value, ev.LifeTotalResult)
        and isinstance(value.subject, p.Ref)
        and value.subject.role == 'destination'
    ):
        scope.attack_destination(value.subject, 'creature-unblocked')
        fields = {'subject': 'player', 'actor': 'opponent', 'fragment': ''}
        guards.append(Guard(condition='event.subject_player == event.trigger_destination'))
    elif isinstance(value, ev.SearchResult):
        fields = _search(value, scope, player_link, text)
        # A missing prerequisite on the search applies even if no card is
        # found. Keep it distinct from a missing filter on the found object.
        guards = [g.model_copy(update={'slot': 'player'}) if g.unavailable else g for g in guards]
        if exile_route:
            # The search selects in the library. Only the linked move proves exile.
            fields.pop('destination')
    elif isinstance(value, (ev.Fight, ev.DetachmentResult)):
        raise RuleViolation(
            f'No joint assignment for {event}',
            code='joint-result-unsupported',
            expected='Graph resolution of the two participants together. Preserve the declared relationship.',
            observed=f'{event} lacks a joint consumer',
        )
    elif isinstance(value, (ev.Exploit, ev.CombatDamageResult)):
        expected = (
            'Declare exploit as a keyword. The shared rule supplies the Event from its sacrifice.'
            if isinstance(value, ev.Exploit)
            else 'Combat supplies combat damage. An effect dealing damage during resolution uses damage-dealt.'
        )
        raise RuleViolation(
            f'No joint assignment for {event} as a standalone effect',
            code='invalid-event-producer',
            expected=expected,
            observed=f'{event} authored directly as an effect',
        )
    else:
        if isinstance(value, (ev.DamageResult, ev.AttachmentResult)):
            subject = value.recipient
            dealer = _second_role(scope, value, guards)
        else:
            subject = value.subject
        if isinstance(value, ev.DamageResult) and isinstance(subject, p.Ref) and scope.damage_controller(subject):
            trigger_event = scope.names['trigger'][0].event
            guards.append(
                Guard(
                    condition=(
                        'event.subject_player == event.trigger_dealer_controller && '
                        f'event.trigger_event == {json.dumps(trigger_event)}'
                    )
                )
            )
            subject = p.Player(kind='player', player='either', guards=[])
        elif player_link:
            subject = scope.linked_player(player_link)
        assert not isinstance(subject, ev.Commander)
        suppliers = scope.resolve(subject, _kinds(value))
        fields = suppliers[0].transferred(event)
        if exile_route:
            fields.update(actor='you', token=False)
            if event == 'card-moved-from-exile':
                fields['destination'] = 'hand'
        if isinstance(value, ev.ObjectResult) and any(s.kind == 'spell' for s in suppliers):
            # A prior cast or a generic object receipt is not a selected stack occurrence.
            if (
                isinstance(subject, p.Ref)
                and subject.origin == 'trigger'
                and suppliers[0].event == 'spell-cast'
                and not suppliers[0].receipt
            ):
                fields['origin'] = 'stack'
            elif not all(s.kind == 'spell' and s.selection and s.fields.get('origin') == 'stack' for s in suppliers):
                raise ValueError('Spell movement requires a selection on the stack')
            guards.append(Guard.equals('kind', 'spell'))
        if isinstance(value, ev.StatChangeResult) and isinstance(subject, p.Ref) and subject.via:
            # An attachment cannot modify itself through its recipient (CR 301.5c, 303.4d).
            guards.append(
                Guard(
                    fragment='t:creature' if subject.via == 'equipped' else '', condition='event.object != event.source'
                )
            )
        origins = tuple(s.receipt for s in suppliers if s.receipt)
        if isinstance(value, ev.SpellResult) and any(s.kind == 'object' for s in suppliers):
            _cast_card(value, scope, text, kind)
            fields['actor'] = 'you'
        if any(
            s.event == 'spell-cast' and s.receipt and s.fields.get('origin') in ('graveyard', 'exile')
            for s in suppliers
        ):
            # The cast supplies the spell on the stack. It cannot establish
            # a later zone change, replacement or permanent on the battlefield.
            if (
                not isinstance(value, ev.GrantResult)
                or not isinstance(subject, p.Ref)
                or not isinstance(subject.origin, str)
                or subject.origin not in scope.spell_inputs
                or suppliers[0].fields['actor'] == 'either'
                or not value.granted_keyword
            ):
                raise ValueError('Only a grant on the same cast spell has a verified participant')
            keyword = value.granted_keyword.replace('-', ' ')
            if f'that spell has {keyword}' not in _commands(text, kind).split('. '):
                raise ValueError('Missing grant on the named spell')
            fields.update(origin='stack', actor=suppliers[0].fields['actor'])
        if (
            value.result_id
            and len(suppliers) == 1
            and event in ('card-exiled', 'recursion-from-graveyard', 'spell-cast')
        ):
            scope.spell_inputs[value.result_id] = suppliers[0]
        # One selection can have alternative predicates. A counter can also
        # select from two stack domains. Keep each restriction inside its arm.
        stack = isinstance(value, ev.CounterEither)
        single_selection = (
            len(suppliers) > 1
            and isinstance(subject, p.Ref)
            and isinstance(subject.origin, str)
            and not subject.via
            and all(s.selection and not s.receipt and (stack or s.kind == suppliers[0].kind) for s in suppliers)
        )
        # Keep the first mismatch without evaluating later suppliers after a rejection.
        other = None
        if single_selection:
            options = [s.transferred(event) for s in suppliers]
            if stack:
                for supply, option in zip(suppliers, options, strict=True):
                    if option.get('origin') not in (None, 'stack'):
                        raise ValueError('A counter must select a stack object')
                    option['origin'] = 'stack'
                    predicates = [Guard.equals('kind', supply.kind), *option.get('guards', [])]
                    if option['actor'] != 'either':
                        predicates.append(Guard.equals('object_controller', option['actor']))
                        option['actor'] = 'either'
                    option['guards'] = predicates
                fields = options[0]
            if CANONICAL and isinstance(value, (ev.EntryResult, ev.ReturnToPlay)):
                # The selection can span zones. A result applies only to the
                # members from its required zone, without splitting the count.
                origin = ev.entry_origin(value)
                if origin:
                    # Keep the required zone on the compiled port even when
                    # only a local CEL guard names it in the declaration.
                    options = [dict(o, origin=origin) for o in options if o.get('origin') in (None, origin)]
                    if not options:
                        raise ValueError('No selected alternative supplies the required origin')
                    fields = options[0]
            common = _occurrence(fields)
            if any(_occurrence(option) != common for option in options):
                raise ValueError('Homogeneous alternatives need compatible roles and occurrence qualifiers')
            fields = {**common, 'fragment': '', 'guards': [_alternative_guard(options)]}
        elif len(suppliers) > 1 and (
            len(origins) != len(suppliers) or any((other := s.transferred(event)) != fields for s in suppliers)
        ):
            detail = 'missing receipt' if other is None else f'first={fields}, conflicting={other}'
            raise RuleViolation(
                'Alternatives need compatible output roles and a receipt each',
                code='alternative-outputs',
                expected='Each alternative needs a receipt and identical output fields for this event.',
                observed=(
                    f'event={event!r}, from={getattr(subject, "origin", None)!r}, '
                    f'receipts={[s.receipt for s in suppliers]}, {detail}'
                ),
            )
        if isinstance(subject, p.Ref) and subject.origin == 'trigger' and suppliers[0].event:
            extra['relation'] = 'modify' if event == 'counter-modified' else 'same'
        if isinstance(value, (ev.ReturnToPlay, ev.ReturnToZone)):
            # The selection describes the object. Only this action moves it.
            if fields.get('origin') not in (None, 'graveyard') or fields.get('destination') not in (
                None,
                value.destination,
            ):
                raise ValueError('Graveyard return conflicts with the selected route')
            fields.update(origin='graveyard', destination=value.destination)
            if isinstance(value, ev.ControlledReturnToPlay):
                # A graveyard card has no controller. The entry has its own declared actor.
                fields['actor'] = value.entry_controller
            extra['tapped'] = value.tapped
        elif CANONICAL and event == 'card-exiled' and fields.get('origin') == 'graveyard':
            # A known graveyard exit supplies both observations on one edge.
            # Supply.transferred has checked the implicit exile destination.
            event = 'recursion-from-graveyard'
            fields['destination'] = 'exile'
        if event == 'recursion-from-graveyard' and fields.get('destination') == 'exile':
            from pipeline.transforms.strategy.fragments import _tokens, matches_type_union
            from pipeline.transforms.strategy.result_table import mode_line

            # A price, quoted ability or unrelated exile cannot change
            # the destination of a printed graveyard return.
            # A separate mode has no activation cost or trigger prefix.
            prefix = 'mode' if CANONICAL and value.mode and mode_line(text) else kind
            body = _commands(text, prefix)
            # Protect only the commas within the declared Scryfall type union.
            fragment = fields.get('fragment') or ''
            types = [t.partition(':')[2] for t in _tokens(fragment) if t.startswith(('t:', 'type:'))]
            if CANONICAL and len(types) >= 3 and matches_type_union(fragment, {'t:' + t for t in types}):
                selection = ', '.join(types[:-1]) + ', or ' + types[-1]
                body = body.replace(selection, selection.replace(',', ''))
            commands = body.replace(', ', '. ').split('. ')
            if any('return ' in c and 'graveyard' in c for c in commands) or not any(
                {'exile', 'exiles'}.intersection(c.split())
                and ('graveyard' in c or 'exile that card' in c or 'exile it' in c)
                for c in commands
            ):
                raise ValueError('An exit into exile needs a printed exile instruction')
        if isinstance(value, ev.AttackingEntryResult):
            scope.attack_destination(value.attacking, 'creature-attacks')
            if not isinstance(subject, p.Ref) or not all(s.selection for s in suppliers):
                raise ValueError('Attacking entry needs a selected object')
        if isinstance(value, ev.EntryResult):
            # A conditional state needs the population at entry, never just a deck.
            extra['tapped'] = value.tapped if isinstance(value.tapped, bool) else None
            if CANONICAL and fields.get('origin') == 'graveyard':
                fields['destination'] = 'battlefield'
                event = 'recursion-from-graveyard'
            if isinstance(subject, p.Ref) and subject.role == 'found':
                fields['actor'] = _found_controller(fields['actor'], guards, text)
        if event == 'discover':
            extra['quantity'] = discover_limit(text)
        if isinstance(value, ev.DamageResult):
            if ev.is_power(value.amount):
                if value.amount.origin != value.source:
                    raise ValueError('Power reference requires a separate source assignment')
                scope.single(value.amount.origin, {'object'})
            elif value.x_factor is not None:
                # The action binds X to its actual price. The multiplier is
                # printed evidence, never a value inferred from the hit.
                if kind not in ('spell', 'activated') and not (
                    isinstance(value.source, p.Ref)
                    and value.source.origin == 'self'
                    and isinstance(value.recipient, p.Ref)
                    and isinstance(value.recipient.origin, str)
                    and value.recipient.origin in entry_targets
                ):
                    raise ValueError('A resolving amount needs a cast or activation')
            elif not incoming:
                fields['amount'] = value.amount
        if isinstance(value, ev.GrantResult):
            if (
                sum(bool(t) for t in (value.granted_keyword, value.inherit, value.granted_ability)) != 1
                or value.inherit
            ):
                raise ValueError('Grant needs one supported definition and holder')
            if value.granted_ability:
                if value.granted_ability not in grants:
                    operand = 'grant.ability' if CANONICAL else 'granted_ability'
                    raise RuleViolation(
                        'Unverified granted activation',
                        code='grant-reference',
                        suffix='/grant/ability' if CANONICAL else '',
                        expected=f'{operand} must identify a unique verified grant definition.',
                        observed=f'{operand}={value.granted_ability!r}, available ids={sorted(grants)}',
                    )
                definition = grants[value.granted_ability]
                if isinstance(definition, (ac.StaticAbility, ac.ActivatedAbility)):
                    extra['granted_definition'] = definition.id
                else:
                    extra['mana'] = definition
            fields.update(granted_keyword=value.granted_keyword, grant_amount=value.grant_amount)
        if isinstance(value, ev.TypeGrantResult):
            fields['granted_type'] = value.granted_type
        if isinstance(value, ev.PlacementResult):
            # The action already supplies its controller. A distinct, qualified
            # or unknown placer needs an additional assignment on the graph.
            if value.placer and value.placer not in (
                p.Player(kind='player', player='you', guards=[]),
                p.Ref.model_validate({'from': 'you', 'role': None, 'via': None}),
            ):
                raise ValueError('Separate counter placer needs its own assignment')
            if value.counter_kind and (event == 'counter-placed' or (CANONICAL and event == 'counter-removed')):
                guards.append(Guard.equals('counter_kind', value.counter_kind))
            if incoming:
                if event != 'counter-placed':
                    raise ValueError('Only a placement can use a trigger quantity')
            elif ev.is_power(value.quantity):
                if event != 'counter-placed' or isinstance(value, ev.EntryCounters):
                    raise ValueError('A resolution power needs a counter placement on resolution')
                _holder_power(value.quantity, scope)
            elif event in ('counter-placed', 'counter-modified'):
                extra['quantity'] = value.quantity
        if isinstance(value, ev.ManaResult):
            symbol = value.produced_symbol
            if CANONICAL:
                cited = IDENTITY in _commands(text, kind).partition('. ')[0]
                if cited != (symbol == 'commander-color') or (
                    cited and any(quote not in _printed(text) for quote in value.conditions)
                ):
                    raise ValueError('The mana unit must preserve its cited commander color selector')
            extra.update(symbol=symbol, spell_filter=value.spell_filter or '')
            if isinstance(value.quantity, int):
                extra['quantity'] = value.quantity
        if isinstance(value, (ev.CountedResult, ev.DiscardResult)) and not incoming:
            from pipeline.transforms.strategy.contingent_payments import cites_quantity

            if ev.is_selected_value(value.quantity):
                source = p.DirectRef.model_validate({'from': value.quantity.origin, 'role': None, 'via': None})
                selected = scope.single(source, {'object'})
                if not selected.selection or not selected.at_most_one:
                    raise ValueError('A quantity needs one selected object on this route')
            elif isinstance(value.quantity, p.BoundedCount):
                from pipeline.transforms.strategy.counted_choices import uses_life_x

                # Keep the bound on the declaration until the action supplies its value.
                if uses_life_x(value):
                    if kind not in ('spell', 'activated'):
                        raise ValueError('A resolving amount needs a cast or activation')
                elif not isinstance(value, ev.CountedResult) or not cites_quantity(value, _printed(text).casefold()):
                    raise ValueError('Unverified draw bound')
            elif player_link and isinstance(value, ev.CountedResult):
                if not cites_quantity(value, _printed(text).casefold(), third_person=True):
                    raise ValueError('Missing evidence for the linked quantity')
                if isinstance(value.quantity, int) and event != 'scry':
                    extra['quantity'] = value.quantity
            elif ev.is_power(value.quantity):
                _holder_power(value.quantity, scope)
            elif event not in ('discard', 'scry') and not ev.is_population(value.quantity):
                extra['quantity'] = value.quantity
        if isinstance(value, (ev.PlayResult, ev.RevealResult)):
            citation = _reveal_citation(value, kind, text) if isinstance(value, ev.RevealResult) else value
            library = all(s.receipt and s.fields.get('origin') == 'library' for s in suppliers)
            # A named ordered library selection carries its own position and
            # owner. An imperative revealing that selection grants no permission.
            if isinstance(value, ev.RevealResult) and len(suppliers) == 1 and suppliers[0].ordered_library:
                if not value.from_top or kind == 'static':
                    raise ValueError('An ordered library reveal requires a top position and a resolving action')
            elif permission := printed_permission(citation, text, kind, from_library=library):
                return PermissionEffect(output=None, permission=permission, **extra), ()
            if (
                isinstance(value, ev.RevealResult)
                and not guards
                and len(suppliers) == 1
                and suppliers[0].role == 'found'
                and _searcher_reveals(suppliers[0].fields['actor'], text, scope, kind)
            ):
                fields['actor'] = suppliers[0].fields['actor']
            if isinstance(value, ev.PlayResult) and value.actor:
                if fields['actor'] not in ('either', value.actor):
                    raise ValueError('Conflicting play controller')
                fields['actor'] = value.actor
        if isinstance(value, ev.VoteResult) and value.choice is not None:
            raise ValueError('Vote choice needs a separate assignment')
        if isinstance(value, ev.CounterResult):
            if any(s.fields.get('origin') not in (None, 'stack') for s in suppliers):
                raise ValueError('A counter must select a stack object')
            fields['origin'] = 'stack'
    if isinstance(value, ev.LifeTotalResult):
        extra['quantity'] = value.quantity
    fields['guards'] = [*fields.get('guards', []), *guards]
    output = DealerEndpoint(event=event, dealer_from=dealer, **fields) if dealer else Endpoint(event=event, **fields)
    return Effect(output=output, **extra), origins
