"""Exercise raw author JSON at both boundaries. These fixtures contain no deck or graph facts."""

import json

import pytest
from jsonschema import Draft202012Validator
from pydantic import ValidationError

from pipeline.transforms.strategy import ability_contract as contract
from pipeline.transforms.strategy import ability_events as events
from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.card_extraction import EXTRA_EVENTS

SCHEMA = contract.Extraction.model_json_schema()
CHECK = Draft202012Validator(SCHEMA)
EMPTY = {'abilities': [], 'keywords': [], 'tokens': [], 'unsupported': [], 'ignored': []}
CITATION = {'line': 1, 'source_clause': None, 'occurrence': 1, 'id': None, 'conditions': [], 'requires': []}
ACTION = dict(**CITATION, payments=[], choices=None, moves_library=None)
OUTCOME = {
    'line': None,
    'conditions': [],
    'requires': [],
    'result_id': None,
    'mode': None,
    'payment': None,
    'guards': [],
    'after': [],
    'optional': None,
    'check': [],
}
SELECT = {
    'id': 'target_1',
    'count': {'kind': 'exact', 'amount': 1},
    'mode': None,
    'distinct_from': [],
    'targeting': True,
    'group_by': None,
}
FILTER = {'controller': None, 'fragment': '', 'guards': []}
REF = {'from': 'target_1', 'role': None, 'via': None}
SPELL = dict(**ACTION, kind='spell', targets=[], additional=None)
TAP_SYMBOL = {'event': 'became-tapped', 'subject': {'from': 'self', 'role': None, 'via': None}, 'symbol': '{T}'}
MATCH = {
    'subject': 'any',
    'actor': 'you',
    'fragment': '',
    'origin': None,
    'token': None,
    'guards': [],
    'snapshot': 'objects',
    'ordinal': None,
}
PRIOR = {
    'event': 'permanent-leaves-battlefield',
    'subject': 'any',
    'actor': 'you',
    'fragment': '',
    'origin': 'battlefield',
    'token': None,
}


def accepted(doc: dict) -> contract.Extraction:
    CHECK.validate(doc)
    parsed = contract.Extraction.model_validate_json(json.dumps(doc))
    assert parsed.model_dump(mode='json', by_alias=True) == doc
    return parsed


def rejected(doc: dict) -> None:
    assert not CHECK.is_valid(doc)
    with pytest.raises(ValidationError):
        contract.Extraction.model_validate_json(json.dumps(doc))


def test_complete_closed_schema():
    Draft202012Validator.check_schema(SCHEMA)
    accepted(EMPTY)
    rejected(dict(EMPTY, branch='extra'))
    for name in EMPTY:
        rejected({key: value for key, value in EMPTY.items() if key != name})

    def visit(node):
        if isinstance(node, list):
            for child in node:
                visit(child)
        if isinstance(node, dict):
            assert not node.keys() & {
                'if',
                'then',
                'else',
                'allOf',
                'oneOf',
                'not',
                'discriminator',
                'default',
                'patternProperties',
            }
            if node.get('type') == 'object':
                assert node['additionalProperties'] is False
                assert set(node['properties']) == set(node['required'])
            for child in node.values():
                visit(child)

    visit(SCHEMA)


def test_damage_fields_do_not_leak_into_inputs_or_results():
    prior = {'endpoint': PRIOR, 'window': 'this-turn', 'clause': 'if a permanent left the battlefield this turn'}
    trigger: dict = {'match': dict(MATCH, event='land-enters-battlefield'), 'role': None, 'same_as': None}
    result = dict(OUTCOME, event='land-enters-battlefield', subject=REF, tapped=None)
    action = dict(
        ACTION,
        kind='triggered',
        targets=[],
        requires=[prior],
        effects=[result],
        triggers=[trigger],
        missing_trigger=None,
        created_by=None,
    )
    doc = dict(EMPTY, abilities=[action])
    accepted(doc)
    # Use well-typed values, so only a misplaced field can explain rejection.
    unrelated = {
        'amount': 1,
        'grant_amount': 1,
        'granted_keyword': 'haste',
        'granted_type': 'Elf',
        'quantity': 1,
        'symbol': 'G',
        'recipient': REF,
    }
    for key, value in unrelated.items():
        extra = {key: value}
        broken_match = dict(trigger, match={**trigger['match'], **extra})
        broken_prior = dict(prior, endpoint={**PRIOR, **extra})
        rejected(dict(EMPTY, abilities=[dict(action, effects=[{**result, **extra}])]))
        rejected(dict(EMPTY, abilities=[dict(action, triggers=[broken_match])]))
        rejected(dict(EMPTY, abilities=[dict(action, requires=[broken_prior])]))
    trigger['match'] = dict(MATCH, event='damage-dealt', amount=2)
    accepted(doc)
    rejected(dict(EMPTY, abilities=[dict(action, triggers=[])]))
    trigger['match']['amount'] = 0
    rejected(doc)


def test_rebuff_requires_qualified_counter_even_with_a_valid_sibling():
    # Rebuff the Wicked, the same command as test_target_verification.
    target = dict(SELECT, eligible=dict(FILTER, kind='spell', zone='stack'))
    rule = {
        'operation': 'counter',
        'kind': 'spell',
        'controlled': '',
        'protects_you': False,
        'single_only': False,
        'clause': 'Counter target spell that targets a permanent you control.',
    }
    qualified = dict(OUTCOME, response=rule, action=REF, replacement=None)
    plain = dict(OUTCOME, event='spell-countered', subject=REF)

    def response(*results):
        return dict(EMPTY, abilities=[dict(SPELL, targets=[target], effects=list(results))])

    accepted(response(qualified))
    rejected(response(plain))
    rejected(response(qualified, plain))
    rejected(response(dict(qualified, response=dict(rule, controlled=None))))
    rejected(response(dict(qualified, response=dict(rule, operation='change'))))
    accepted(response(dict(plain, unrestricted=True)))


# These Events require a combat witness or successful prevention.
DERIVED_OBSERVATIONS = {'player-is-attacked', 'player-takes-combat-damage', 'creature-unblocked', 'damage-prevented'}


def catalog_results():
    """One explicit role layout per installed operation, shared with the executable tests."""
    inventory = set(load_assets().events) | set(EXTRA_EVENTS)
    shapes = {
        ('source', 'recipient'): 'damage-dealt combat-damage-dealt permanent-attached equipment-unattached',
        ('original', 'copy'): 'creature-copied spell-copied',
        ('first', 'second'): 'creature-fought',
        ('exploiter', 'sacrificed'): 'creature-exploited',
        ('action', 'target'): 'became-target',
    }
    extra = {
        'damage-dealt combat-damage-dealt': {'amount': 1},
        'token-created': {'rule': 'clue', 'definition': None, 'quantity': 1, 'tapped': False},
        'search-library': {'library_owner': REF, 'found': None, 'maximum': 2},
        'mana-produced': {'symbol': 'G', 'spell_filter': None, 'quantity': 1},
        'ability-granted': {
            'granted_keyword': 'haste',
            'granted_ability': None,
            'inherit': None,
            'grant_amount': None,
            'until': None,
        },
        'type-granted': {'granted_type': 'Elf'},
        'counter-modified counter-removed counter-placed counters-doubled': {
            'counter_kind': 'charge',
            'quantity': 1,
            'placer': REF,
        },
        'spell-countered ability-countered spell-or-ability-countered': {'unrestricted': True},
        'lifegain life-loss-drain life-total-set draw-a-card discard mill scry': {'quantity': 1},
        'card-played': {
            'actor': 'you',
            'attribute': 'play-additional-land',
            'additional_plays': 1,
            'until': None,
            'from_top': None,
        },
        'vote': {'choice': 'blue'},
        'card-revealed': {'from_top': True},
        'permanent-enters-battlefield creature-enters-battlefield land-enters-battlefield artifact-enters': {
            'tapped': True,
        },
        'recursion-from-graveyard': {'tapped': True, 'destination': 'battlefield'},
    }
    for event in sorted(inventory - DERIVED_OBSERVATIONS):
        roles = next((keys for keys, names in shapes.items() if event in names.split()), ('subject',))
        details = next((data for names, data in extra.items() if event in names.split()), {})
        result: dict = dict(OUTCOME, event=event, **dict.fromkeys(roles, REF), **details)
        yield event, roles, result


def test_catalog_coverage_and_role_layouts():
    """Every installed name has an input and one role layout. Selection supplies targeting."""
    inventory = set(load_assets().events) | set(EXTRA_EVENTS)
    for event, roles, result in catalog_results():
        doc = dict(EMPTY, abilities=[dict(SPELL, effects=[result])])
        if event == 'became-target':
            assert events.TargetObservation.model_validate(result).target == events.Ref.model_validate(REF)
            rejected(doc)
            continue
        accepted(doc)
        for role in roles:
            broken = {k: v for k, v in result.items() if k != role}
            rejected(dict(EMPTY, abilities=[dict(SPELL, effects=[broken])]))
        if 'amount' not in result:
            rejected(dict(EMPTY, abilities=[dict(SPELL, effects=[dict(result, amount=2)])]))

    def labels(node):
        if '$ref' in node:
            return labels(SCHEMA['$defs'][node['$ref'].split('/')[-1]])
        if 'items' in node:
            return labels(node['items'])
        if 'anyOf' in node:
            return set().union(*(labels(branch) for branch in node['anyOf']))
        if 'properties' in node:
            return labels(node['properties']['event']) if 'event' in node['properties'] else set()
        return set(node['enum']) if 'enum' in node else {node['const']}

    defs = SCHEMA['$defs']
    for event in DERIVED_OBSERVATIONS:
        rejected(dict(EMPTY, abilities=[dict(SPELL, effects=[dict(OUTCOME, event=event, subject=REF)])]))
    assert labels(defs['SpellAbility']['properties']['effects']) == inventory - {'became-target'} - DERIVED_OBSERVATIONS
    inputs = [defs[option['$ref'].split('/')[-1]] for option in defs['Trigger']['anyOf']]
    assert set().union(*(labels(item['properties']['match']) for item in inputs)) == inventory
    assert labels(defs['RequiredEvent']['properties']['endpoint']) == inventory


def test_rebuke_preserves_distinct_targets_and_power_reference():
    creature = {
        'kind': 'object',
        'fragment': 't:creature',
        'controller': 'you',
        'zone': 'battlefield',
        'destination': None,
        'snapshot': 'objects',
        'token': None,
        'guards': [],
    }
    target = dict(SELECT, eligible=creature)
    other = dict(target, id='target_2', eligible=dict(creature, controller='opponent'), distinct_from=['target_1'])
    recipient = dict(REF, **{'from': 'target_2'})
    hit = dict(
        OUTCOME, event='damage-dealt', source=REF, recipient=recipient, amount={'from': REF, 'property': 'power'}
    )
    doc = dict(EMPTY, abilities=[dict(SPELL, effects=[hit], targets=[target, other])])
    accepted(doc)
    for bad in ({'kind': 'player', 'player': 'you', 'guards': []}, {'from': 'target_1'}, dict(REF, role='wrong')):
        rejected(dict(EMPTY, abilities=[dict(SPELL, effects=[dict(hit, source=bad)])]))
    hit['source'] = dict(REF, **{'from': ['one', 'two']})
    accepted(doc)
    hit['source']['from'] = ['one']
    rejected(doc)


def test_paid_modes_abilities_and_nested_token_scopes():
    from pipeline.transforms.strategy.keyword_rules import KeywordUse
    from pipeline.transforms.strategy.token_rules import Cost

    price = {'mana': '{1}', 'events': [], 'loyalty': None, 'crew_power': None, 'additional': None}
    mode = {'line': 2, 'id': 'search', 'cost': price}
    choices = {'options': [mode], 'minimum': 1, 'maximum': 1, 'repeatable': False}
    payment = {
        'id': 'land',
        'line': 1,
        'cost': dict(
            price,
            mana=None,
            events=[
                {
                    'event': 'permanent-sacrificed',
                    'subject': dict(
                        FILTER,
                        kind='object',
                        fragment='t:land',
                        zone='battlefield',
                        token=None,
                        controller='you',
                        destination=None,
                        snapshot='objects',
                    ),
                    'quantity': 1,
                }
            ],
        ),
        'sacrifice_guards': [],
        'optional': False,
    }
    found = dict(
        OUTCOME,
        event='search-library',
        subject=REF,
        mode='search',
        payment='land',
        maximum=2,
        found=None,
        library_owner=REF,
        result_id='found',
    )
    spell = dict(SPELL, choices=choices, additional=payment, effects=[found])
    mana = dict(OUTCOME, event='mana-produced', subject=REF, symbol='any-color', quantity=None, spell_filter=None)
    activation = dict(
        ACTION,
        kind='activated',
        moves_library=False,
        cost=dict(price, mana=None, events=[TAP_SYMBOL]),
        targets=[],
        effects=[mana],
        sacrifice_guards=[],
    )
    token = {
        'type_line': 'Artifact',
        'name': None,
        'colors': [],
        'power': None,
        'toughness': None,
        'keywords': [],
        'lines': ['{T}: Add {G}.'],
        'abilities': [activation],
        'captures': [{'id': 'source', 'binding': REF}],
    }
    keyword = dict(CITATION, keyword=KeywordUse(name='equip', clause='Equip {1}').model_dump())
    gap = {'line': 3, 'reason': 'Unknown size'}
    doc = dict(
        EMPTY, abilities=[spell], keywords=[keyword], tokens=[{'definition': 'rock', 'token': token}], unsupported=[gap]
    )
    parsed = accepted(doc)
    assert parsed.keywords[0].keyword.as_keyword() == KeywordUse.model_validate(keyword['keyword'])
    selected = parsed.abilities[0].choices
    assert selected and selected.options[0].cost
    assert selected.options[0].cost.as_cost() == Cost(mana='{1}')
    activation['cost'] = {}
    rejected(doc)
    activation['cost'] = dict(price, mana=None)
    with pytest.raises(ValidationError):
        contract.Extraction.model_validate(doc)


def test_static_grant_and_structured_guard():
    from pipeline.transforms.strategy.ability_participants import Guard

    guard: dict[str, object] = {
        'slot': 'object',
        'snapshot': 'objects',
        'fragment': '',
        'condition': 'event.counter_kind == "charge" && event.counters >= 1',
    }
    holder = {
        'kind': 'object',
        'fragment': 't:creature',
        'zone': 'exile',
        'destination': None,
        'snapshot': 'objects',
        'token': None,
        'guards': [guard],
        'controller': None,
    }
    inherit = {'source': REF, 'eligible': holder, 'kind': 'activated'}
    grant = dict(
        OUTCOME,
        event='ability-granted',
        subject=REF,
        until=None,
        granted_keyword=None,
        grant_amount=None,
        granted_ability=None,
        inherit=inherit,
    )
    static = dict(ACTION, kind='static', effects=[grant], modifies=None)
    doc = dict(EMPTY, abilities=[static])
    accepted(doc)
    rule = Guard.model_validate(guard).as_guard()
    assert rule.condition == guard['condition']
    assert rule.check({'counter_kind': 'charge', 'counters': 1}, {}) is True
    assert rule.check({'counter_kind': 'charge', 'counters': 0}, {}) is False
    assert rule.check({'counter_kind': 'charge'}, {}) is None
    assert rule.check({'counter_kind': 'oil'}, {}) is False
    rejected(dict(EMPTY, abilities=[dict(static, targets=[])]))
    guard['condition'] = True
    rejected(doc)
    guard['condition'] = 'event.counter_kind == "charge" && event.counters >= true'
    with pytest.raises(ValidationError):
        contract.Extraction.model_validate_json(json.dumps(doc))


def test_trigger_and_prior_events_are_read_before_legacy_conversion():
    """Every name can be cited. Inexpressible prerequisites must fail closed during lowering."""
    from pipeline.transforms.strategy.corpus_rules import event_kinds

    players = {'draw-a-card', 'lifegain', 'life-loss-drain', 'proliferate', 'extra-turn', 'scry', 'extra-combat'}
    players.update(name for name, kind in event_kinds().items() if kind == 'player')
    triggers = Draft202012Validator(contract.Trigger.model_json_schema())
    priors = Draft202012Validator(events.RequiredEvent.model_json_schema())
    for name in sorted(set(load_assets().events) | set(EXTRA_EVENTS)):
        subject = 'player' if name in players else 'any'
        origin = 'exile' if name == 'card-moved-from-exile' else None
        endpoint = dict(PRIOR, event=name, subject=subject, origin=origin)
        raw = {'endpoint': endpoint, 'window': 'this-turn', 'clause': 'if this happened this turn'}
        priors.validate(raw)
        requirement = events.RequiredEvent.model_validate(raw)
        assert requirement.model_dump() == raw
        if name in {'type-granted', 'card-moved-from-exile'}:
            # The graph reader needs more fields than its earlier-Event format admits.
            with pytest.raises(ValidationError):
                requirement.as_required()
        else:
            assert requirement.as_required().endpoint.event == name

        match = {**MATCH, **endpoint}
        if name in {'search-library', 'permanent-returned', 'recursion-from-graveyard', 'card-moved-from-exile'}:
            match['destination'] = 'hand' if name == 'card-moved-from-exile' else None
        elif name in ('damage-dealt', 'damage-prevented'):
            match['amount'] = 2
        elif name == 'type-granted':
            match.update(subject='self', granted_type='Elf')
        elif name == 'ability-granted':
            match.update(granted_keyword='haste', grant_amount=None)
        trigger = {'match': match, 'role': None, 'same_as': None}
        triggers.validate(trigger)
        assert contract.Trigger.model_validate(trigger).match.as_endpoint().event == name
        if name not in ('damage-dealt', 'damage-prevented'):
            assert not triggers.is_valid(dict(trigger, match=dict(match, amount=1)))


def test_alternatives_and_explicit_gaps_survive_missing_results():
    spell = dict(FILTER, kind='spell', zone='stack')
    ability = dict(FILTER, kind='ability')
    slot = dict(SELECT, eligible={'one_of': [spell, ability]})
    unavailable = dict(OUTCOME, unavailable='The selected action has an unsupported replacement.')
    action = dict(SPELL, targets=[slot], effects=[unavailable])
    accepted(dict(EMPTY, abilities=[action]))
    rejected(dict(EMPTY, abilities=[dict(action, targets=[dict(slot, eligible={'one_of': [spell]})])]))
    rejected(dict(EMPTY, abilities=[dict(action, effects=[])]))
    with pytest.raises(ValidationError, match='distinct supplier'):
        events.Ref.model_validate({**REF, 'from': ['one', 'one']})


def test_draw_prerequisite_names_a_player_on_the_wire():
    for subject in ('self', 'other', 'any'):
        invalid = dict(PRIOR, event='draw-a-card', subject=subject, origin=None)
        prior = {'endpoint': invalid, 'clause': 'if you drew a card this turn', 'window': 'this-turn'}
        payload = dict(
            EMPTY,
            abilities=[
                dict(
                    SPELL,
                    requires=[prior],
                    effects=[
                        dict(
                            OUTCOME,
                            event='draw-a-card',
                            subject={'kind': 'player', 'player': 'you', 'guards': []},
                            quantity=1,
                        )
                    ],
                )
            ],
        )
        rejected(payload)
        invalid['subject'] = 'player'
        CHECK.validate(payload)
        contract.Extraction.model_validate(payload)


def test_generation_can_choose_the_event_before_variant_specific_details():
    """Check the provider's emission order. It cannot revise an emitted field."""
    schema = contract.Extraction.model_json_schema()['$defs']
    for name in ('DamageResult', 'CombatDamageResult'):
        fields = list(schema[name]['properties'])
        assert fields.index('event') < fields.index('recipient')
    for name, field in [('TriggeredAbility', 'triggers'), ('ActivatedAbility', 'cost'), ('SpellAbility', 'targets')]:
        fields = list(schema[name]['properties'])
        assert fields.index(field) < fields.index('effects')


@pytest.mark.parametrize('event', ['permanent-dies', 'land-enters-battlefield', 'spell-cast', 'token-created'])
def test_player_cannot_be_a_physical_object_in_a_requirement_or_trigger(event):
    prior = {
        'endpoint': dict(PRIOR, event=event, subject='player', origin=None),
        'window': 'this-turn',
        'clause': 'if it happened this turn',
    }
    trigger = {'match': dict(MATCH, event=event, subject='player'), 'role': None, 'same_as': None}
    for cls, value in [(events.RequiredEvent, prior), (contract.Trigger, trigger)]:
        assert not Draft202012Validator(cls.model_json_schema()).is_valid(value)
        with pytest.raises(ValidationError):
            cls.model_validate(value)


def test_generation_cannot_omit_mana_classification_evidence():
    price = {'mana': None, 'events': [TAP_SYMBOL], 'loyalty': None, 'crew_power': None, 'additional': None}
    mana = dict(
        OUTCOME, event='mana-produced', subject=dict(REF, **{'from': 'self'}), symbol='G', quantity=1, spell_filter=None
    )
    tap = dict(
        ACTION, kind='activated', moves_library=False, cost=price, targets=[], effects=[mana], sacrifice_guards=[]
    )
    accepted(dict(EMPTY, abilities=[tap]))
    rejected(dict(EMPTY, abilities=[dict(tap, moves_library=None)]))
    rejected(dict(EMPTY, abilities=[dict(tap, effects=[dict(mana, symbol=None)])]))


def test_shared_rule_requires_one_authoritative_source_of_parameters():
    def emitted(**fields):
        use = dict.fromkeys(['clause', 'land_type', 'value', 'mana'])
        use.update(fields)
        return dict(EMPTY, keywords=[dict(CITATION, keyword=use)])

    accepted(emitted(name='equip', clause='Equip {2}'))
    accepted(emitted(name='crew', value=2))
    accepted(emitted(name='cycling', mana='{1}', land_type='forest'))
    accepted(emitted(name='populate'))
    rejected(emitted(name='crew', value=2, clause='Crew 3'))
    rejected(emitted(name='equip', clause='Equip {1}', mana='{1}'))
    rejected(emitted(name='landwalk', clause='Islandwalk', land_type='Island'))
    rejected(emitted(name='sunburst'))
    rejected(emitted(name='cycling'))


def test_mixed_targets_need_a_player_and_a_permanent():
    player = {'kind': 'player', 'player': 'either', 'guards': []}
    obj = dict(FILTER, kind='object', zone='battlefield', snapshot='objects', token=None, destination=None)
    result = dict(OUTCOME, event='damage-dealt', source=dict(REF, **{'from': 'self'}), recipient=REF, amount=2)

    def doc(alternatives):
        slot = dict(SELECT, eligible={'one_of': alternatives})
        return dict(EMPTY, abilities=[dict(SPELL, targets=[slot], effects=[result])])

    accepted(doc({'player': player, 'permanent': obj}))
    rejected(doc([player, player]))
    rejected(doc({'player': player, 'permanent': player}))
