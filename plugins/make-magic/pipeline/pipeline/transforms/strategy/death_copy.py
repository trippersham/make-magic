"""Bind a modified copy to the damage history of the permanent that died."""

from __future__ import annotations

import json
from dataclasses import replace

from pydantic import Field, InstanceOf

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy import ability_participants as p
from pipeline.transforms.strategy.bindings import Guard
from pipeline.transforms.strategy.card_rules import Endpoint, RequiredEvent
from pipeline.transforms.strategy.compiler_diagnostics import RuleViolation
from pipeline.transforms.strategy.corpus_rules import _printed
from pipeline.transforms.strategy.event_evidence import Ability, Observation
from pipeline.transforms.strategy.token_rules import TokenSpec, definitions


class DeathCopy(Endpoint):
    """Keep the verified added ability separate from the victim's unknown copiable values."""

    activation_rule: str
    activation: InstanceOf[TokenSpec] = Field(exclude=True)


def _damage_history(guard: Guard) -> bool:
    """Only this complete conjunction can be projected onto a prior hit."""
    facts = guard.requirements
    return (
        guard.slot == 'dealer'
        and guard.snapshot == 'objects'
        and not guard.any_of
        and guard.program is not None
        and guard.program.exact
        and len(guard.program.mandatory) == 3
        and guard.links('damaged', 'object')
        and facts.get('this_turn') is True
        and facts.get('dealer_controller') == 'you'
    )


def damage_clause(trigger: Endpoint, required: RequiredEvent, source: str) -> bool:
    """Corroborate all three comparisons on the same dealer guard and the exact death header."""
    if (
        trigger.event != 'permanent-dies'
        or trigger.subject != 'other'
        or trigger.actor != 'either'
        or trigger.fragment != 't:creature'
        or trigger.snapshot != 'objects'
        or trigger.origin not in (None, 'battlefield')
        or trigger.token is not None
        or trigger.ordinal is not None
        or len(trigger.guards) != 1
        or required.window != 'this-turn'
        or required.endpoint != Endpoint(event='damage-dealt', subject='other', actor='either', fragment='')
    ):
        return False
    guard = trigger.guards[0]
    noun = guard.fragment.removeprefix('t:')
    clause = required.clause.casefold()
    return (
        noun.isalpha()
        and guard.fragment == f't:{noun}'
        and _damage_history(guard)
        and clause.startswith('another creature dealt damage this turn by ')
        and clause.partition(' by ')[2] in (f'a {noun} you controlled', f'an {noun} you controlled')
        and source.partition(',')[0].removeprefix('whenever ').removeprefix('when ') == f'{clause} dies'
    )


def _ref(value: object, name: str) -> bool:
    return isinstance(value, p.Ref) and value.origin == name and value.role in (None, 'subject') and not value.via


def _activation(fields: dict, spec: TokenSpec, text: str) -> str:
    """Compare the submitted local action with one complete artifact rule, including its price."""
    from pipeline.transforms.strategy.direct_tokens import DirectSpec

    if (
        not isinstance(spec, DirectSpec)
        or not spec.edges
        or len(spec.lines) != 1
        or spec.name
        or spec.keywords
        or any(fields.get(k) is not None for k in ('token_colors', 'token_power', 'token_toughness'))
    ):
        raise ValueError('Require a single verified addition and leave other copiable values open')
    matches = [
        key
        for key, rule in definitions().items()
        if rule.type_line == fields['token_type']
        and not rule.partial
        and not (rule.name or rule.keywords or rule.colors or rule.power is not None or rule.toughness is not None)
        and isinstance(expected := rule.token_card, DirectSpec)
        and spec.rows == expected.rows
    ]
    if len(matches) != 1:
        raise ValueError('Missing unique catalog evidence for the declared type and activation')
    kind, _, subtype = fields['token_type'].partition(' — ')
    parts = text.split('"')
    if kind != 'Artifact' or not subtype or len(parts) != 3 or parts[1].rstrip(',.') != spec.lines[0].rstrip('.'):
        raise ValueError('Require the complete activation quoted on this creation')
    prefix, quote, tail = (part.casefold() for part in parts)
    # Only veto unsupported exceptions. The named results, never the quotation,
    # establish which object is copied and which token receives the activation.
    command, except_word, exception = prefix.partition(', ')[2].partition('except ')
    if (
        not except_word
        or not command.startswith('create a token ')
        or not command.endswith(' a copy of that creature, ')
        or not exception.endswith(f' {subtype.casefold()} artifact with ')
        or 'loses all other card types' not in tail
    ):
        raise ValueError('The printed copy exception must corroborate the type change')
    # The catalog separates the price and command with a period. The direct
    # compiler verifies the quoted price. Compare the entire benefit as well.
    canonical = definitions()[matches[0]].text
    command = quote.partition(': ')[2].removeprefix('you ').rstrip('.,')
    if not canonical or not command or command != canonical.casefold().partition('. ')[2].rstrip('.'):
        raise ValueError('Quoted activation differs from its catalog command')
    return matches[0]


def verify_copy(action: ac.TriggeredAbility, text: str, tokens: dict[str, tuple[dict, TokenSpec]]) -> str | None:
    """A creation and its copy annotation describe one holder. Never admit half of that pair."""
    body = _printed(text)
    if not any(isinstance(t, ac.Trigger) and t.match.event == 'permanent-dies' for t in action.triggers):
        return None
    if 'copy of that creature' not in body.casefold() and not any(
        isinstance(e, ev.CreatureCopy) for e in action.effects
    ):
        return None
    if (
        len(action.triggers) != 1
        or not isinstance(action.triggers[0], ac.Trigger)
        or action.triggers[0].match.event != 'permanent-dies'
        or len(action.requires) != 1
        or not isinstance(action.requires[0], ev.RequiredEvent)
        or not damage_clause(action.triggers[0].match.as_endpoint(), action.requires[0].as_required(), body.casefold())
        or len(action.effects) != 2
        or action.targets
        or action.payments
        or action.choices
        or action.created_by
        or action.source_clause
    ):
        guards = [
            g.model_dump(by_alias=True, exclude_none=True)
            for t in action.triggers
            if isinstance(t, ac.Trigger)
            for g in t.match.guards
        ]
        raise RuleViolation(
            'Death copy needs a single guarded death and its creation',
            code='death-copy-scope',
            expected='One other-creature death trigger with a dealer guard binding damage to the dying object. '
            'One prior damage requirement this turn, two results for creation and copy. '
            'No separate targets, payments, modes, creator or nested clause.',
            observed=f'{len(action.triggers)} triggers, {len(action.requires)} requirements, '
            f'{len(action.effects)} results, {len(action.targets)} targets, {len(action.payments)} payments, '
            f'guards={guards}',
        )
    make, copy = action.effects
    if (
        not isinstance(make, ev.TokenResult)
        or not make.definition
        or not make.result_id
        or make.quantity != 1
        or make.tapped is not None
        or not isinstance(make.subject, p.Object)
        or make.subject.controller != 'you'
        or make.subject.token is not True
        or make.subject.fragment
        or make.subject.guards
        or not isinstance(copy, ev.CreatureCopy)
        or not _ref(copy.original, 'trigger')
        or not _ref(copy.copy_result, make.result_id)
        or copy.result_id
        or not copy.conditions
        or any(clause not in body for clause in copy.conditions)
        or any(
            e.payment
            or e.mode
            or e.line not in (None, action.line)
            or e.guards
            or e.check
            or e.requires
            or e.after
            or e.optional is not False
            for e in (make, copy)
        )
    ):
        raise ValueError('Copy the triggering creature onto the named creation on this route')
    if make.definition not in tokens:
        raise ValueError('Missing custom definition for the copy')
    fields, spec = tokens[make.definition]
    return _activation(fields, spec, body)


def bind_copy(maker: Ability, rule: str) -> Ability:
    """Bind the original through the shared copy rule. Keep the verified activation on this holder."""
    assert maker.output and maker.trigger and maker.token_card
    (dealer,) = maker.trigger.guards
    guard = dealer.model_copy(update={'fragment': f't:creature {dealer.fragment}'})
    trigger = maker.trigger.model_copy(update={'guards': [guard]})
    output = DeathCopy(**maker.output.model_dump(), activation=maker.token_card, activation_rule=rule)
    # The legacy added_ability field projects only catalog life payments.
    # The typed activation remains executable for every admitted exception.
    added = rule if definitions()[rule].life else None
    return replace(maker, output=output, trigger=trigger, rule='copy', added_ability=added, token_card=None)


def copy_event(maker: Ability) -> Ability:
    """Only a surviving creation can supply its own copy occurrence."""
    assert maker.output
    return replace(
        maker,
        branch=maker.branch + '-copied',
        result_index=1,
        created_by=maker.key,
        after=(maker.branch,),
        output=Endpoint.model_validate(
            {**maker.output.model_dump(exclude={'activation_rule'}), 'event': 'creature-copied'}
        ),
        rule=None,
        added_ability=None,
        quantity=None,
    )


def damage_listener(target: Ability, prior: RequiredEvent, death: Observation | None) -> Endpoint | None:
    """Narrow potential earlier hits to this dealer and victim without inventing an occurrence."""
    port = prior.endpoint
    if not (
        target.trigger
        and target.trigger.event == 'permanent-dies'
        and port.event == 'damage-dealt'
        and target.declaration
        and any(guard.slot == 'dealer' for guard in target.trigger.guards)
    ):
        return port
    if target.output is None:
        # The observed death contradicted the trigger during token expansion.
        return None
    if len(target.trigger.guards) != 1 or not _damage_history(target.trigger.guards[0]):
        return None
    (dealer,) = target.trigger.guards
    # The prior Event supplies the time window. Its object is the victim.
    # Keep deck identities as quoted literals, even if they look like CEL.
    condition = 'event.dealer_controller == "you"'
    if death:
        victim = death.facts.get('object')
        if not isinstance(victim, str) or not victim.strip():
            return None
        condition += f' && event.object == {json.dumps(victim, ensure_ascii=False)}'
        if 'dealer' in death.facts:
            identity = death.facts['dealer']
            if not isinstance(identity, str) or not identity.strip():
                return None
            condition += f' && event.dealer == {json.dumps(identity, ensure_ascii=False)}'
    guard = Guard(slot='dealer', fragment=dealer.fragment, condition=condition)
    guards = [*port.guards, guard]
    if port.fragment and port.fragment != target.trigger.fragment:
        guards.append(Guard(fragment=port.fragment, snapshot=port.snapshot))
    return port.model_copy(update={'fragment': target.trigger.fragment, 'guards': guards})


def cover_activations(edges: list[Ability], lines: list[str]) -> None:
    """A validated quotation belongs to the holder. Review every other word on the maker."""
    for edge in edges:
        if isinstance(edge.output, DeathCopy):
            quote = _printed(edge.evidence).split('"')[1]
            lines[edge.line - 1] = lines[edge.line - 1].replace(f'"{quote}"', '', 1)
