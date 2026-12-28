"""Upgrade already decoded, archived declarations for offline replay only."""

from copy import deepcopy

from pipeline.transforms.strategy.ability_contract import Cost, Extraction, Selecting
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


def cost_declaration(data: dict) -> dict:
    """Recover operations from a complete v26 declaration or native Python price.

    A flat archive cannot establish the written order. Use the native projection
    order consistently and leave every absent amount unspecified.
    """
    if data.keys() != _V26_COST and data.keys() != Price.model_fields.keys():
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
                'subject': holder,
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
    return {
        'mana': cost.mana,
        'events': events,
        'loyalty': cost.loyalty,
        'crew_power': cost.crew_power,
        'additional': cost.additional,
    }


def migrate_costs(payload: dict) -> dict:
    """Upgrade only price slots in a verified decoded archive, including token actions.

    Keep other declarations and unknowns intact for independent migrations.
    A current price must pass validation in full. Never infer it from prose.
    """
    copy = deepcopy(payload)
    for actions in (copy['abilities'], *(item['token']['abilities'] for item in copy['tokens'])):
        for action in actions:
            slots = [action, *action['payments']]
            if action.get('additional') is not None:
                slots.append(action['additional'])
            if action['choices'] is not None:
                slots.extend(action['choices']['options'])
            for slot in slots:
                if slot.get('cost') is not None:
                    slot['cost'] = Cost.model_validate(slot['cost']).model_dump(mode='json')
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
