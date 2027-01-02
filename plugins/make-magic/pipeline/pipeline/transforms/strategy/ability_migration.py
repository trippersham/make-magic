"""Upgrade already decoded, archived declarations for offline replay only."""

from copy import deepcopy

from pipeline.transforms.strategy.ability_contract import Cost, Extraction, Selecting
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.guard_migration import upgrade_guard, upgrade_restriction
from pipeline.transforms.strategy.participant_assignments import named_participant
from pipeline.transforms.strategy.token_rules import Cost as Price

# A partial dictionary must never pick up defaults and become a new price.
_V26_COST = {
    'mana',
    'tap',
    'tap_permanent',
    'remove_counter',
    'exile_self_from_hand',
    'exile_self_from_graveyard',
    'exile_from_graveyard',
    'exile_from_hand',
    'unattach',
    'return_permanent',
    'sacrifice_count',
    'exile_count',
    'loyalty',
    'crew_power',
    'sacrifice_self',
    'discard',
    'sacrifice_token',
    'sacrifice',
    'life',
    'additional',
}


def _archived_shape(data: dict) -> bool:
    native = Price.model_fields.keys()
    return data.keys() in (_V26_COST, native, native - {'remove_from'})


def cost_declaration(data: dict) -> dict:
    """Recover operations from a complete v26 declaration or native Python price.

    A flat archive cannot establish the written order. Use the native projection
    order consistently and leave every absent amount unspecified.
    """
    if not _archived_shape(data):
        raise ValueError('Expected a complete archived payment')
    cost = Price.model_validate(data)
    events: list[dict] = []
    holder = {'from': 'self', 'role': None, 'via': None}

    def selected(fragment: str, zone: str = 'battlefield', token: bool | None = None) -> dict:
        return {
            'kind': 'object',
            'fragment': fragment,
            'guards': [],
            'zone': zone,
            'destination': None,
            'token': token,
            'snapshot': 'objects',
            'controller': 'you',
        }

    if cost.tap:
        events.append({'event': 'became-tapped', 'subject': holder, 'symbol': '{T}'})
    if cost.tap_permanent is not None:
        events.append(
            {
                'event': 'became-tapped',
                'subject': selected(cost.tap_permanent),
                'symbol': None,
                'quantity': cost.tap_count,
            }
        )
    if cost.exile_self_from_graveyard:
        events.append({'event': 'card-exiled', 'origin': 'graveyard', 'subject': holder})
    for zone, fragment in [('hand', cost.exile_from_hand), ('graveyard', cost.exile_from_graveyard)]:
        if fragment is not None:
            events.append({'event': 'card-exiled', 'subject': selected(fragment, zone), 'quantity': cost.exile_count})
    if cost.unattach is not None:
        events.append({'event': 'equipment-unattached', 'subject': selected(cost.unattach)})
    if cost.remove_counter is not None:
        events.append(
            {
                'event': 'counter-removed',
                'subject': {**holder, 'from': data.get('remove_from', 'self')},
                'counter_kind': cost.remove_counter,
                'quantity': cost.remove_count,
            }
        )
    if cost.put_counter is not None:
        events.append(
            {'event': 'counter-placed', 'subject': holder, 'counter_kind': cost.put_counter, 'quantity': cost.put_count}
        )
    if cost.return_permanent is not None:
        events.append(
            {'event': 'permanent-returned', 'subject': selected(cost.return_permanent), 'quantity': cost.return_count}
        )
    if cost.exile_self_from_hand:
        events.append({'event': 'card-exiled', 'origin': 'hand', 'subject': holder})
    if cost.discard:
        events.append(
            {
                'event': 'discard',
                'subject': selected('', 'hand'),
                'quantity': None if cost.discard is True else cost.discard,
            }
        )
    if cost.life:
        events.append(
            {'event': 'life-loss-drain', 'subject': {'from': 'you', 'role': None, 'via': None}, 'quantity': cost.life}
        )
    if cost.sacrifice_self:
        events.append({'event': 'permanent-sacrificed', 'subject': holder})
    if cost.sacrifice is not None:
        events.append(
            {
                'event': 'permanent-sacrificed',
                'subject': selected(cost.sacrifice, token=cost.sacrifice_token),
                'quantity': cost.sacrifice_count,
            }
        )
    if CANONICAL and cost.crew_power is not None:
        raise ValueError('A crew payment needs its numbered keyword citation')
    return {
        'mana': cost.mana,
        'events': events,
        'loyalty': cost.loyalty,
        **({} if CANONICAL else {'crew_power': cost.crew_power}),
        'additional': cost.additional,
    }


def _retire_crew(action: dict) -> None:
    """Only an unused historical slot is redundant. Never drop an actual threshold."""
    for slot in (
        action,
        *action.get('payments', ()),
        action.get('additional'),
        *((action.get('choices') or {}).get('options', ())),
    ):
        price = slot.get('cost') if isinstance(slot, dict) else None
        if isinstance(price, dict) and 'events' in price and price.pop('crew_power', None) is not None:
            raise ValueError('A crew payment needs its numbered keyword citation')


def migrate_costs(payload: dict) -> dict:
    """Upgrade only price slots in a verified decoded archive, including token actions.

    Keep other declarations and unknowns intact for independent migrations.
    A current price must pass validation in full. Never infer it from prose.
    """
    copy = deepcopy(payload)
    for actions in (copy['abilities'], *(item['token']['abilities'] for item in copy['tokens'])):
        for action in actions:
            if CANONICAL:
                _retire_crew(action)
            slots = [action, *action['payments']]
            if action.get('additional') is not None:
                slots.append(action['additional'])
            if action['choices'] is not None:
                slots.extend(action['choices']['options'])
            for slot in slots:
                if slot.get('cost') is not None:
                    value = slot['cost']
                    if isinstance(value, dict) and _archived_shape(value):
                        value = cost_declaration(value)
                    slot['cost'] = Cost.model_validate(value).model_dump(mode='json')
    return copy


def migrate_outcomes(payload: dict) -> dict:
    """Preserve unknown elections on verified pre-v25 packets, including tokens.

    Call only for an archive whose original schema and source are verified.
    Neither an absent flag nor prose proves that a result was mandatory.
    """
    copy = deepcopy(payload)
    for actions in (copy['abilities'], *(item['token']['abilities'] for item in copy['tokens'])):
        for action in actions:
            for effect in action['effects']:
                if effect.get('optional') is not None:
                    raise ValueError('Cannot migrate a declared choice as a historical result')
                effect['optional'] = None
    return copy


def migrate_targets(payload: dict) -> dict:
    """Keep exact historical bounds, even when fresh evidence could improve them.

    Archive owners must verify their original request and reply before calling this.
    New inference always passes through the current author schema without migration.
    """
    document = Extraction.model_validate(migrate_guards(payload))
    for actions in (document.abilities, *(item.token.abilities for item in document.tokens)):
        for action in actions:
            # Static selections accept only named participants, never historical slots.
            if isinstance(action, Selecting) and action.kind != 'static':
                action.targets[:] = [named_participant(slot) for slot in action.targets]
    return document.model_dump(mode='json', by_alias=True)


def migrate_restrictions(document: Extraction, lines: list[str]) -> Extraction:
    """Upgrade authenticated pre-v26 declarations from the original cited lines.

    This is an offline migration only. Share the compiler's source checks, skip
    missing citations, never guess from prose, and never repair an authored guard.
    """
    from pipeline.transforms.strategy.ability_restrictions import printed_duration, printed_limits

    packet = document.model_copy(deep=True)
    for abilities, text in [(packet.abilities, lines), *((t.token.abilities, t.token.lines) for t in packet.tokens)]:
        for action in abilities:
            if action.restrictions or any(effect.restrictions for effect in action.effects):
                raise ValueError('Cannot migrate an authored restriction')
            if not 1 <= action.line <= len(text):
                continue
            action.requires.extend(printed_limits(action, text))
            for effect in action.effects:
                if 1 <= (effect.line or action.line) <= len(text):
                    effect.requires.extend(printed_duration(action, effect, text))
    return packet


def _upgrade_action_values(node: dict, *, announced: bool) -> None:
    """Migrate only reviewed uses of X, including selections on nested token abilities."""

    def rebind(parent: dict, field: str, chosen: bool) -> None:
        ref = parent.get(field)
        if (
            isinstance(ref, dict)
            and ref.get('from') == 'announcement'
            and ref.get('property') == 'X'
            and ref.keys() <= {'from', 'property', 'plus'}
        ):
            parent[field] = {**ref, 'from': 'action', 'property': 'chosen_x' if chosen else 'effective_x'}

    kind = node.get('kind')
    if kind in ('activation-sacrifice-count', 'signed-stat-value', 'event-quantity'):
        rebind(node, 'amount', kind == 'activation-sacrifice-count')
    count = node.get('count')
    if isinstance(count, dict) and type(node.get('targeting')) is bool:
        for field in ('amount', 'maximum'):
            # A trigger may refer to a derived amount without any choice of X.
            # Its value remains unresolved until the action has a supplier.
            rebind(count, field, announced and node['targeting'])
    condition = node.get('condition')
    if isinstance(condition, str) and 'announcement' in condition and 'slot' in node:
        from pipeline.transforms.strategy.action_values import migrate_condition
        from pipeline.transforms.strategy.cel_program import compile_condition

        if 'announcement.X' not in compile_condition(condition, replay=True).names:
            return
        # Only the old resolution snapshot has reviewed semantics for this CEL field.
        # Never guess for a guard with an unspecified window.
        if node.get('snapshot') != 'resolution':
            raise ValueError('Review the evidence window before migrating this X reference')
        node['condition'] = migrate_condition(condition, property='effective_x')


def migrate_counter_reads(payload: dict) -> dict:
    """Rebind a verified charge band or resolving self check for offline replay.

    Other Event counts have no inherent bearer. Leave those declarations to
    fail validation or receive independent review. Never infer a payment.
    """
    from pipeline.transforms.strategy.cel_program import compile_condition

    def visit(node: object) -> None:
        if isinstance(node, list):
            for item in node:
                visit(item)
        if not isinstance(node, dict):
            return
        participant = node.get('participant')
        guard = node.get('guard')
        if node.get('kind') == 'charge-counters':
            test = node
        elif (
            isinstance(participant, dict)
            and participant.get('from') == 'self'
            and participant.get('role') in (None, 'subject')
            and participant.get('via') is None
            and isinstance(guard, dict)
            and guard.get('slot') == 'object'
            and guard.get('snapshot') == 'resolution'
        ):
            test = guard
        else:
            for item in node.values():
                visit(item)
            return
        source = test.get('condition')
        if isinstance(source, str) and 'charge_counters' in source:
            program = compile_condition(source, replay=True)
            if 'event.charge_counters' in program.names:
                test['condition'] = program.rebind(source, {'event.charge_counters': 'holder.counters["charge"]'})

    result = deepcopy(payload)
    visit(result)
    return result


def migrate_guards(payload: dict, *, pre_v25: bool = False) -> dict:
    """Upgrade guards and restrictions on verified v28 declarations, including tokens and payments.

    A guard may be a single test or a member of a conjunction. Preserve the
    enclosing evidence and any already migrated guards without regrouping.
    """

    def visit(node: object, announced: bool = True) -> None:
        if isinstance(node, list):
            for child in node:
                visit(child, announced)
        elif isinstance(node, dict):
            if node.get('kind') in ('triggered', 'static', 'spell', 'activated'):
                announced = node['kind'] in ('spell', 'activated')
            _upgrade_action_values(node, announced=announced)
            current = (
                upgrade_guard(node, replay=pre_v25)
                if 'bind' in node or 'mv_above' in node
                else upgrade_restriction(node)
            )
            if current is not None:
                node.clear()
                node.update(current)
            else:
                for child in node.values():
                    visit(child, announced)

    copy = deepcopy(payload)
    visit(copy)
    return copy


def migrate_values(payload: dict) -> dict:
    """Translate a verified archive into explicit property reads, leaving the live schema strict.

    Walk embedded token definitions as well as top-level declarations. Only
    exact value shapes can migrate. Never discard a participant's role, an
    alternative supplier or a relationship in order to admit an old answer.
    """

    def visit(node: object) -> None:
        if isinstance(node, list):
            for child in node:
                visit(child)
        if not isinstance(node, dict):
            return
        for key, value in node.items():
            if not isinstance(value, dict) or key not in ('per', 'quantity', 'amount', 'maximum'):
                visit(value)
                continue
            if value.keys() == {'power_of'}:
                node[key] = {'from': value['power_of'], 'property': 'power'}
            elif value.keys() == {'members', 'property'} and value['property'] == 'count':
                ref = value['members']
                if (
                    not isinstance(ref, dict)
                    or not isinstance(ref.get('from'), str)
                    or ref != {'from': ref['from'], 'role': None, 'via': None}
                ):
                    raise ValueError('A population needs one unqualified selection')
                node[key] = {'from': ref['from'], 'property': 'count'}
            elif value.keys() in ({'from', 'at'}, {'from', 'at', 'plus'}):
                node[key] = {'from': value['at'], 'property': value['from']}
                if 'plus' in value:
                    node[key]['plus'] = value['plus']
            else:
                visit(value)

    # Older replay entry points parse the result as a current declaration.
    copy = deepcopy(payload)
    visit(copy)
    return migrate_guards(copy, pre_v25=True)


def migrate_requirements(payload: dict) -> dict:
    """Move decoded v34 action and result evidence into the canonical contract for offline replay.

    First authenticate the source and validate the complete archived response
    under its own contract. Never change the author profile to accept old replies.
    A participant projection cannot become a claim that an operation succeeded.
    """

    def upgrade(result: dict) -> None:
        if 'after' in result or 'check' in result:
            if not {'after', 'check', 'requires'} <= result.keys():
                raise ValueError('Cannot migrate incomplete result dependencies')
            # A Python fixture can reuse an empty list across unrelated siblings.
            result['requires'] = list(result['requires'])
            for ref in result.pop('after'):
                if (
                    ref.keys() != {'from', 'role', 'via'}
                    or ref['role'] not in (None, 'action')
                    or ref['via'] is not None
                ):
                    raise ValueError('Expected an unqualified operation success')
                result['requires'].append({'succeeded': ref['from']})
            result['requires'].extend(result.pop('check'))
        # A pending replacement may carry an ordinary result of its own.
        pending = result.get('replace')
        if isinstance(pending, dict) and pending.get('kind') == 'pending':
            nested = pending['disposition'].get('result')
            if isinstance(nested, dict):
                upgrade(nested)

    copy = deepcopy(payload)
    for actions in (copy['abilities'], *(item['token']['abilities'] for item in copy['tokens'])):
        for action in actions:
            if 'targets' in action:
                if 'participants' in action:
                    raise ValueError('Cannot merge targets and participants')
                action['participants'] = action.pop('targets')
            for effect in action['effects']:
                upgrade(effect)
    return copy


def _grant(effect: dict) -> None:
    keys = {'granted_keyword', 'grant_amount', 'granted_ability', 'inherit'}
    if keys.isdisjoint(effect):
        return
    if not keys <= effect.keys() or 'grant' in effect:
        raise ValueError('Ambiguous grant fields')
    name, amount = effect.pop('granted_keyword'), effect.pop('grant_amount')
    ability, inherit = effect.pop('granted_ability'), effect.pop('inherit')
    if sum(item is not None for item in (name, ability, inherit)) != 1 or (amount is not None and name is None):
        raise ValueError('Only one evidenced grant can be migrated')
    if name is not None:
        effect['grant'] = {'keyword': name} if amount is None else {'keyword': name, 'amount': amount}
    else:
        effect['grant'] = {'ability': ability} if ability is not None else {'inherit': inherit}


def _response(effect: dict) -> None:
    if 'action' not in effect and 'replacement' not in effect:
        return
    terms = dict(effect['response'])
    if not {'action', 'replacement'} <= effect.keys() or not {'action', 'destination'}.isdisjoint(terms):
        raise ValueError('Ambiguous response participants')
    terms['action'] = effect.pop('action')
    destination = effect.pop('replacement')
    if terms['operation'] == 'change':
        if terms.pop('controlled') is not None or terms.pop('protects_you') is not False:
            raise ValueError('A target change cannot claim counterspell restrictions')
        if destination is not None:
            terms.update(operation='redirect', destination=destination)
    elif terms['operation'] == 'counter':
        if destination is not None or terms.pop('single_only') is not False:
            raise ValueError('A counter cannot redirect a selected spell')
        # The empty Scryfall fragment selects any controlled permanent.
        if terms['controlled'] is None:
            del terms['controlled']
    else:
        raise ValueError('Unknown archived response')
    effect['response'] = terms


def _grant_filter(match: dict) -> None:
    if match.get('event') != 'ability-granted' or not {'granted_keyword', 'grant_amount'}.intersection(match):
        return
    if 'grant' in match or not {'granted_keyword', 'grant_amount'} <= match.keys():
        raise ValueError('Ambiguous grant filter')
    name, amount = match.pop('granted_keyword'), match.pop('grant_amount')
    if amount is not None and name is None:
        raise ValueError('An amount needs a keyword filter')
    if name is None:
        match['grant'] = None
    else:
        match['grant'] = {'keyword': name} if amount is None else {'keyword': name, 'amount': amount}


def migrate_operations(payload: dict) -> dict:
    """Upgrade verified v34 keyword, grant and response evidence offline.

    Explicitly validate the returned packet with the destination contract.
    Retain every supplied parameter, including one the new author forbids.
    A contradictory historical assertion must fail instead of turning into
    a weaker, valid declaration. A cycling land type is genuinely nullable.
    """
    copy = deepcopy(payload)
    for declaration in copy['keywords']:
        keyword = declaration['keyword']
        for key in ('mana', 'value', 'clause', 'land_type'):
            if key == 'land_type' and keyword['name'] == 'cycling':
                continue
            if key in keyword and keyword[key] is None:
                del keyword[key]
    for actions in (copy['abilities'], *(item['token']['abilities'] for item in copy['tokens'])):
        for action in actions:
            for trigger in action.get('triggers', []):
                _grant_filter(trigger.get('match', {}))
            for effect in action['effects']:
                _grant_filter(effect.get('replace', {}).get('match', {}))
                if effect.get('event') == 'ability-granted':
                    _grant(effect)
                if 'response' in effect:
                    _response(effect)
    return copy


type MovementEvidence = tuple[str, bool | None, bool | None]


def _price_guards(price: dict, path: str) -> None:
    guards = price.pop('sacrifice_guards', None)
    if not isinstance(guards, list):
        raise ValueError(f'Missing historical sacrifice guards at {path}')
    candidates = [
        event['subject']
        for event in price['cost']['events']
        if event['event'] == 'permanent-sacrificed' and event['subject'].get('kind') == 'object'
    ]
    if len(candidates) > 1 or (guards and not candidates):
        raise ValueError(f'No unique selected sacrifice at {path}')
    if candidates:
        (participant,) = candidates
        if participant.get('guards') != []:
            raise ValueError(f'Conflicting sacrifice evidence at {path}')
        participant['guards'] = guards


def _entry_terms(action: dict, path: str) -> None:
    """Move a proved qualifier to the exact entry it changes. A different selector requires review."""
    from pipeline.transforms.strategy import ability_events as ev

    missing_selector = 'modifies' in action and action['modifies'] is None
    incoming = action.pop('modifies', None)
    for effect in action.get('effects', []):
        entry = effect.get('replace', {})
        if entry.get('kind') == 'copy-entry' and 'added_ability' in entry:
            if entry.pop('added_ability') is not None or any(
                k in entry for k in ('changes', 'creature_changes', 'entry')
            ):
                raise ValueError(f'Unbound or conflicting copy exception at {path}')
            entry.update(changes=None, creature_changes=None, entry=[])
        rule = effect.get('provision', {})
        match rule.get('kind'):
            case 'pregame-option':
                if 'setup' in effect or 'required_result' in rule:
                    raise ValueError(f'Duplicate setup at {path}')
                rule['required_result'] = rule.pop('consequence')
                effect['setup'] = effect.pop('provision')
            case 'entry-with-counters':
                if 'enters_with' in effect:
                    raise ValueError(f'Duplicate counter relationship at {path}')
                effect['enters_with'] = effect.pop('provision')
            case 'copy-values':
                if (
                    'replace' in effect
                    or 'match' in rule
                    or not incoming
                    or incoming['same_as'] is not None
                    or incoming['role'] not in (None, 'subject')
                ):
                    raise ValueError(f'Unbound copy at {path}/modifies')
                effect['replace'] = effect.pop('provision') | {'match': incoming['match']}
                incoming = None
    results = action['effects']
    # Do not reconstruct a missing historical selector from a sibling's tapped state.
    # Canonical documents omit the key altogether and need no migration.
    if (
        missing_selector
        and action.get('kind') == 'static'
        and any(e.get('event') == 'counter-placed' for e in results)
        and any(e.get('tapped') is True and ev.own_tapped_entry(ev.EntryResult.model_validate(e)) for e in results)
    ):
        raise ValueError(f'Missing incoming selector at {path}/modifies')
    if incoming is None:
        return
    for result in results:
        if (
            result.get('tapped') is True
            and incoming == ev.entry_supplier(result['event'])
            and ev.own_tapped_entry(ev.EntryResult.model_validate(result))
        ):
            return
    if (
        len(results) == 1
        and 'replace' not in results[0]
        and incoming['same_as'] is None
        and incoming['role'] in (None, 'subject')
    ):
        result = results[0]
        shape = ev.EntryCounters if result.get('event') == 'counter-placed' else ev.EntryState
        try:
            shape.model_validate({**result, 'replace': {'match': incoming['match']}})
        except ValueError as exc:
            raise ValueError(f'Unresolved incoming selector at {path}/modifies') from exc
        result['replace'] = {'match': incoming['match']}
        return
    raise ValueError(f'Unresolved incoming selector at {path}/modifies')


def _action_values(action: dict, path: str) -> None:
    """Fold only unambiguous historical annotations into their original suppliers.

    Resolve indices against the complete old list. An annotation with independent
    evidence cannot disappear into a less restricted payment or result.
    """
    from pipeline.transforms.strategy import provision_values as values
    from pipeline.transforms.strategy import provision_x

    effects = action['effects']
    sacrifices = [
        op
        for op in action.get('cost', {}).get('events', [])
        if op['event'] == 'permanent-sacrificed' and op['subject'].get('kind') == 'object'
    ]
    kept = []
    priced = False
    for index, effect in enumerate(effects):
        old = effect.get('provision', {})
        kind = old.get('kind')
        pointer = f'{path}/effects/{index}'
        if kind == 'multiply-x':
            if 'modify' in effect or 'target' in effect:
                raise ValueError(f'Conflicting X modifier at {pointer}')
            provision_x.Rule.model_validate(old)
            effect['modify'] = effect.pop('provision')
            effect['target'] = {'from': 'trigger', 'property': 'effective_x'}
        if kind not in ('activation-sacrifice-count', 'signed-stat-value', 'event-quantity'):
            kept.append(effect)
            continue

        if kind == 'activation-sacrifice-count':
            value = values.SacrificeValue.model_validate(old)
            if action['kind'] != 'activated' or len(sacrifices) != 1 or sacrifices[0]['quantity'] is not None:
                raise ValueError(f'Expected one uncounted activation sacrifice at {pointer}')
            owner = sacrifices[0]
            priced = True
            fields = {'clause': value.clause, 'quantity': value.amount.model_dump()}
        else:
            rule = (values.StatValue if kind == 'signed-stat-value' else values.QuantityValue).model_validate(old)
            if rule.result_index >= index or action['kind'] not in ('spell', 'activated'):
                raise ValueError(f'Expected an earlier result of this action at {pointer}')
            owner = effects[rule.result_index]
            if isinstance(rule, values.StatValue):
                if owner.get('event') != 'power-toughness-changed' or 'delta' in owner:
                    raise ValueError(f'Expected one unscaled stat change at {pointer}')
                if sacrifices and not priced:
                    raise ValueError(f'Missing earlier sacrifice price at {pointer}')
                fields = {
                    'delta': {
                        # Preserve the raw signs for strict validation. True compares equal to 1.
                        'power': old['power'],
                        'toughness': old['toughness'],
                        'per': rule.amount.model_dump(),
                        'until': rule.until,
                        'clause': rule.clause,
                    }
                }
            else:
                if owner.get('rule') != 'investigate' or owner['quantity'] is not None:
                    raise ValueError(f'Expected one uncounted Investigate operation at {pointer}')
                fields = {'clause': rule.clause, 'quantity': rule.amount.model_dump()}

        evidence = {
            'line': effect['line'],
            'mode': owner.get('mode'),
            'payment': owner.get('payment'),
            'optional': None,
            'result_id': None,
            'conditions': [],
            'requires': [],
            'guards': [],
            'provision': old,
        }
        if (
            effect != evidence
            or (effect['line'] or action['line']) != (owner.get('line') or action['line'])
            or 'clause' in owner
        ):
            raise ValueError(f'Cannot merge independent value evidence at {pointer}')
        owner.update(fields)
    action['effects'] = kept


def _aura_terms(action: dict, path: str) -> None:
    """Move a complete source recheck to the trigger. Keep the other results in printed order."""
    from pipeline.transforms.strategy import ability_events as ev
    from pipeline.transforms.strategy import provision_auras as aura
    from pipeline.transforms.strategy.ability_contract import Trigger

    recheck = None
    for index, effect in enumerate(action.get('effects', [])):
        kind = effect.get('provision', {}).get('kind')
        if kind == 'aura-source-recheck':
            try:
                rule = aura.AuraSourceRecheck.model_validate(effect.pop('provision'))
                scope = ev.RuleResult.model_validate(effect)
                if (
                    action['kind'] != 'triggered'
                    or not aura.source_entry([Trigger.model_validate(t) for t in action['triggers']])
                    or not aura._self(rule.source)
                    or rule.boundaries != ['trigger', 'resolution']
                    or scope.line not in (None, action['line'])
                    or scope.result_id
                    or scope.mode
                    or scope.payment
                    or scope.guards
                    or scope.requirements
                    or scope.conditions
                    or any(r.get('kind') == 'source-presence' for r in action['requires'])
                ):
                    raise ValueError('Expected one unconditional recheck of this entering source at both windows')
            except (KeyError, ValueError) as error:
                raise ValueError(f'{path}/effects/{index}: {error}') from error
            presence = {'kind': 'source-presence', 'clause': rule.clause, 'condition': 'source_zone == "battlefield"'}
            action['requires'] = [*action['requires'], presence]
            recheck = index
    if recheck is not None:
        del action['effects'][recheck]


def _action_rule(effect: dict, path: str) -> None:
    """Only translate unambiguous historical terms on an offline copy."""
    rule = effect.get('provision')
    if not rule:
        return
    kind = rule['kind']
    if owner := {
        'aura-linked-enchant': 'link_enchant',
        'aura-enchant-loss': 'lose_enchant',
        'aura-subtype-setting': 'set_enchantment_subtypes',
        'aura-off-timing-cleanup': 'off_timing_cleanup',
        'shared-name': 'shared_name',
        'copy-targets': 'copy_targets',
        'return-original': 'return_original',
        'characteristics': 'change',
        'exchange-control': 'operation',
        'meld': 'operation',
        'emblem': 'operation',
        'next-turn-skip': 'operation',
        'paid-spell-resolution-exile': 'replace',
    }.get(kind):
        if owner in effect:
            raise ValueError(f'Duplicate {owner} at {path}')
        effect[owner] = effect.pop('provision')
        return
    if kind == 'regulate':
        if 'disposition' in rule or 'consequence' not in rule:
            raise ValueError(f'Conflicting regulation terms at {path}')
        del rule['kind']
        rule['disposition'] = rule.pop('consequence')
    elif kind == 'activation-prohibition':
        from pipeline.transforms.strategy.provision_permissions import ActivationProhibition

        ban = ActivationProhibition.model_validate(rule)
        categories = ' || '.join(f'"{t}" in source_types' for t in sorted(ban.source_types))
        rule = {
            'operation': 'activate',
            'clause': ban.clause,
            'eligibility': f'opponent && source_zone == "battlefield" && ({categories})',
            'timing': 'controller == turn_player',
            'duration': 'while-source-applies',
            'limit': None,
            'disposition': {'kind': 'prohibit'},
        }
    elif kind == 'casting-as-flash':
        from pipeline.transforms.strategy.provision_permissions import CastingAsFlash

        flash = CastingAsFlash.model_validate(rule)
        own = flash.scope == 'self'
        if own != (flash.until == 'while-source-applies'):
            raise ValueError(f'Conflicting timing scope at {path}')
        rule = {
            'operation': 'cast',
            'clause': flash.clause,
            'eligibility': 'actor == controller && subject == holder' if own else 'actor == controller',
            'timing': None,
            'duration': flash.until,
            'limit': None,
            'disposition': {'kind': 'allow-timing'},
        }
    elif kind in ('cast-prohibition', 'cast-mana-value-prohibition'):
        from pipeline.transforms.strategy.provision_permissions import CastManaValueProhibition, CastProhibition

        if kind == 'cast-prohibition':
            CastProhibition.model_validate(rule)
            guard = 'opponent'
            timing = 'controller == turn_player'
        else:
            ban = CastManaValueProhibition.model_validate(rule)
            guard = f'opponent && mana_value <= {ban.maximum}'
            timing = None
        rule = {
            'operation': 'cast',
            'clause': rule['clause'],
            'disposition': {'kind': 'prohibit'},
            'duration': 'while-source-applies',
            'eligibility': guard,
            'timing': timing,
            'limit': None,
        }
    elif kind == 'generic-price-reduction':
        per = rule['per']['kind']
        expected = {'controlled-objects': 'activation', 'commander-casts': 'blitz'}.get(per)
        if expected is None or rule.pop('scope') != expected:
            raise ValueError(f'Incompatible reduction at {path}')
        rule = {'operation': 'activate' if expected == 'activation' else 'cast', 'disposition': rule}
    elif operation := {
        'cast-from-exile': 'cast',
        'linked-paid-exile-offer': 'cast',
        'alternative-mana-payment': 'cast',
        'granted-keyword-price': 'cast',
        'activation-mana-any-color': 'activate',
        'attack-alone': 'attack',
        'blocking-prohibition': 'block',
        'combat-assignment-prohibition': 'assign-combat-damage',
    }.get(kind):
        rule = {'operation': operation, 'disposition': rule}
    else:
        return
    if 'regulate' in effect:
        raise ValueError(f'Duplicate regulation at {path}')
    del effect['provision']
    effect['regulate'] = rule


def migrate_evidence(payload: dict, *, lines: list[str] | None = None) -> tuple[dict, tuple[MovementEvidence, ...]]:
    """Reconcile authenticated archive prices and movement after migrate_operations.

    Return a new document and (source pointer, supplied, derived) comparisons.
    Keep the source and review unknowns separately. A known contradiction never
    disappears into a migrated declaration. The live author cannot call this
    to repair a rejected delivery.
    """
    from pipeline.transforms.strategy.graph_builder import CANONICAL

    if not CANONICAL:
        raise ValueError('Evidence migration requires a fresh canonical process')
    copy = migrate_counter_reads(migrate_replacements(payload, lines or []))
    supplied: dict[str, bool | None] = {}
    groups = [
        ('', copy['abilities']),
        *((f'/tokens/{i}/token', t['token']['abilities']) for i, t in enumerate(copy['tokens'])),
    ]
    for owner, rows in groups:
        for i, row in enumerate(rows):
            path = f'{owner}/abilities/{i}'
            _retire_crew(row)
            _entry_terms(row, path)
            # Old magnitude indices refer to the original list, including any Aura recheck.
            _action_values(row, path)
            _aura_terms(row, path)
            for j, effect in enumerate(row.get('effects', [])):
                _action_rule(effect, f'{path}/effects/{j}')
            if 'moves_library' not in row:
                continue
            pointer = f'{path}/moves_library'
            old = row.pop('moves_library')
            if not isinstance(old, bool) and (old is not None or row['kind'] == 'activated'):
                raise ValueError(f'Invalid historical assertion at {pointer}')
            supplied[pointer] = old
            if row['kind'] == 'activated':
                _price_guards(row, path)
            if row.get('additional') is not None:
                _price_guards(row['additional'], f'{path}/additional')
            for j, price in enumerate(row['payments']):
                _price_guards(price, f'{path}/payments/{j}')
    document = Extraction.model_validate(copy)
    actions = [*document.abilities, *(a for t in document.tokens for a in t.token.abilities)]
    if supplied and len(supplied) != len(actions):
        raise ValueError('Mixed movement contract versions')
    review: list[MovementEvidence] = []
    if supplied:
        for (pointer, old), action in zip(supplied.items(), actions, strict=True):
            derived = action.moves_library
            if old is not None and derived is not None and old is not derived:
                raise ValueError(f'Conflicting library movement at {pointer}')
            review.append((pointer, old, derived))
    return copy, tuple(review)


_PLAY_FIELDS = {'attribute', 'additional_plays', 'until', 'from_top'}


def _land_result(action: dict, effect: dict, lines: list[str]) -> None:
    """Translate only complete historical selections. Never obtain a missing operand from the citation."""
    from pipeline.transforms.strategy.ability_participants import Object
    from pipeline.transforms.strategy.bindings import Guard
    from pipeline.transforms.strategy.corpus_rules import _printed
    from pipeline.transforms.strategy.provision_land import AdditionalPlays, DisplayRule, LandOrigin, LandRule

    play = effect.get('event') == 'card-played'
    static = action['kind'] == 'static'
    if play:
        if _PLAY_FIELDS.isdisjoint(effect):
            if static:
                raise ValueError('Missing static permission terms')
            return
        if not effect.keys() >= _PLAY_FIELDS:
            raise ValueError('Incomplete archive play')
        if not static and all(effect[k] is None for k in _PLAY_FIELDS):
            for k in _PLAY_FIELDS:
                del effect[k]
            return
    elif not static or effect.get('event') != 'card-revealed':
        return

    # An allowance offers a choice to play. It cannot require an actual play
    # or share the election of another outcome.
    if play and effect['optional'] is True:
        effect['optional'] = None
    if (
        'regulate' in effect
        or 'display' in effect
        or any(effect.get(k) is not None for k in ('optional', 'result_id', 'mode', 'payment'))
        or effect['guards']
        or effect['requires']
    ):
        raise ValueError('Unverified grant scope or election')
    line = effect['line'] or action['line']
    if not 1 <= line <= len(lines) or (static and line != action['line']):
        raise ValueError('Unbound permission citation')
    clause = action['source_clause'] or _printed(lines[line - 1])
    if not clause or clause not in lines[line - 1]:
        raise ValueError('Unverified permission citation')
    subject = effect['subject']
    if isinstance(subject, dict) and 'from' in subject:
        term = 'land grant' if play else 'continuous display'
        raise ValueError(f'A reference cannot establish a {term}')
    obj = Object.model_validate(subject)
    if obj.destination or obj.snapshot != 'objects' or obj.token is True:
        raise ValueError('Unverified land or library selection')
    if not play:
        if (
            effect['from_top'] is not True
            or obj.zone != 'library'
            or obj.fragment
            or obj.controller
            or obj.guards
            or obj.token is not None
        ):
            raise ValueError('Unverified continuous library display')
        display = DisplayRule(clause=clause, position='library-top', player='you')
        effect['display'] = display.model_dump()
        del effect['from_top']
    else:
        actor = effect['actor']
        duration = effect['until']
        if duration != ('while-source-applies' if static else 'end-of-turn'):
            raise ValueError('Missing or conflicting grant duration')
        if effect['attribute'] == 'play-additional-land':
            if (
                obj.zone
                or obj.guards
                or obj.controller not in (None, 'either', actor)
                or effect['from_top'] is not None
            ):
                raise ValueError('An allowance cannot select a zone or a different player')
            disposition = AdditionalPlays(kind='additional-plays', count=effect['additional_plays'])
        else:
            if effect['attribute'] or effect['additional_plays'] is not None or actor != 'you' or not static:
                raise ValueError('Ambiguous land grant')
            if effect['from_top'] is True and obj.zone == 'library' and not obj.controller and not obj.guards:
                # The verified v34 top permission selects only the actor's library.
                disposition = LandOrigin(kind='allow-origin', origin='library-top', owner='actor')
            elif (
                effect['from_top'] is None
                and obj.zone == 'graveyard'
                and obj.token is False
                and obj.controller in (None, 'either')
                and len(obj.guards) == 1
                and obj.guards[0].as_guard().same_constraints(Guard(condition='event.object_owner == event.actor'))
            ):
                disposition = LandOrigin(kind='allow-origin', origin='graveyard', owner='actor')
            else:
                raise ValueError('Missing exact origin or owner evidence')
        grant = LandRule(
            operation='play-land',
            clause=clause,
            actor=actor,
            duration=duration,
            fragment=obj.fragment,
            disposition=disposition,
        )
        grant.check_selector()
        effect['regulate'] = grant.model_dump()
        for k in _PLAY_FIELDS:
            del effect[k]
        del effect['actor']
    del effect['event'], effect['subject']


def migrate_land(payload: dict, lines: list[str]) -> dict:
    """Run on verified copies after migrate_operations and before migrate_evidence.

    Pass the original numbered lines for citations. A missing distinction needs review.
    Token rules use the token's own lines. Keep all unrelated facts and payments intact.
    """
    from pipeline.transforms.strategy.graph_builder import CANONICAL

    if not CANONICAL:
        raise ValueError('Land migration requires a fresh canonical process')
    copy = deepcopy(payload)
    for owner, actions, source in [
        ('', copy['abilities'], lines),
        *((f'/tokens/{i}/token', t['token']['abilities'], t['token']['lines']) for i, t in enumerate(copy['tokens'])),
    ]:
        for i, action in enumerate(actions):
            for j, effect in enumerate(action['effects']):
                try:
                    _land_result(action, effect, source)
                except (KeyError, ValueError) as error:
                    raise ValueError(f'{owner}/abilities/{i}/effects/{j}: {error}') from error
    return copy


def _damage_selector(action: dict, path: str) -> dict:
    """Keep the role of the archived selector. An actor on the source is the dealer's controller."""
    from pipeline.transforms.strategy.ability_contract import Trigger

    incoming = action.get('modifies')
    if not incoming:
        raise ValueError(f'Missing damage selector at {path}')
    try:
        trigger = Trigger.model_validate(incoming)
    except ValueError as error:
        raise ValueError(f'Invalid damage selector at {path}') from error
    port = trigger.match
    if trigger.same_as or port.event not in ('damage-dealt', 'combat-damage-dealt'):
        raise ValueError(f'Expected an independent damage selector at {path}')
    match = port.model_dump(mode='json', by_alias=True)
    if trigger.role in (None, 'subject', 'recipient'):
        return match
    if (
        trigger.role != 'source'
        or match['subject'] != 'any'
        or match['origin'] is not None
        or match['token'] is not None
        or match['ordinal'] is not None
        or match['guards']
    ):
        raise ValueError(f'Cannot move this dealer restriction onto the recipient at {path}')
    side = match['actor']
    if side != 'either' or match['fragment']:
        match['guards'] = [
            {
                'slot': 'source',
                'fragment': match['fragment'],
                'snapshot': match['snapshot'],
                'condition': None if side == 'either' else f'event.source_controller == "{side}"',
            }
        ]
    return dict(match, actor='either', fragment='')


def migrate_replacements(payload: dict, lines: list[str]) -> dict:
    """Translate verified archive copies before migrate_evidence, never during live admission.

    Only the owner's line supplies a missing property citation. A declaration
    without a typed match cannot recover eligibility from that text.
    """
    from pipeline.transforms.strategy.corpus_rules import _printed

    copy = deepcopy(payload)
    groups = [
        ('', copy['abilities'], lines),
        *(
            (f'/tokens/{i}/token', item['token']['abilities'], item['token']['lines'])
            for i, item in enumerate(copy['tokens'])
        ),
    ]
    for prefix, actions, source in groups:
        for i, action in enumerate(actions):
            for j, effect in enumerate(action.get('effects', [])):
                path = f'{prefix}/abilities/{i}/effects/{j}'
                claim = effect.get('replace', {})
                if claim.get('kind') == 'local' and 'consequence' in claim:
                    if 'displaced' in claim:
                        raise ValueError(f'Ambiguous displaced result at {path}')
                    claim['displaced'] = claim.pop('consequence')
                elif claim.get('kind') == 'multiply-tokens':
                    if (
                        claim.keys() != {'kind', 'factor', 'match', 'clause'}
                        or not isinstance(claim['match'], dict)
                        or claim['match'].get('event') != 'token-created'
                    ):
                        raise ValueError(f'Expected one token multiplier at {path}')
                    claim['kind'] = 'pending'
                    claim['disposition'] = {'kind': 'multiply', 'factor': claim.pop('factor')}
                if 'property' not in effect:
                    continue
                factor = {'double-damage': 2, 'triple-damage': 3}.get(effect['property'])
                number = action['line']
                if (
                    not factor
                    or 'replace' in effect
                    or action['kind'] != 'static'
                    or len(action['effects']) != 1
                    or effect['guards']
                    or effect['line'] not in (None, number)
                    or not 1 <= number <= len(source)
                    or not (clause := _printed(source[number - 1]))
                    or '. ' in clause
                ):
                    raise ValueError(f'Expected one cited damage property at {path}')
                effect['replace'] = {
                    'kind': 'pending',
                    'match': _damage_selector(action, path),
                    'clause': clause,
                    'disposition': {'kind': 'multiply', 'factor': factor},
                }
                del effect['property']
                action['modifies'] = None
    return copy
