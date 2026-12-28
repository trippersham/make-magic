"""Typed sources must keep their identity through the real guard consumer."""

from copy import deepcopy

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy.ability_participants import Guard
from pipeline.transforms.strategy.card_rules import Endpoint
from pipeline.transforms.strategy.event_evidence import Observation, SourceAbilityId


def guard(source=None):
    return Guard.model_validate(
        {'fragment': '', 'slot': 'object', 'snapshot': 'objects', 'condition': source}
    ).as_guard()


def test_typed_numeric_sources_use_the_selected_object_and_snapshot():
    rule = 'candidate.resolution.mana_value < source.objects.power'
    check = guard(rule)
    facts = {'object': 'body', 'source': 'holder'}
    objects = {'body': {'cmc': 200}, 'holder': {'power': '3', 'cmc': 0}, 'decoy': {'cmc': 1}}
    assert check.check(facts, objects, {'body': {'cmc': 2}}) is True
    assert check.check(facts, objects, {'body': {'cmc': 3}}) is False
    assert check.check(facts, objects) is None
    assert check.check(facts, objects, {'decoy': {'cmc': 2}}) is None
    assert check.check({'object': 'body'}, objects, {'body': {'cmc': 2}}) is None


def test_owner_controller_and_controller_before_move_are_distinct():
    rules = [f'candidate.{prop} == actor.identity' for prop in ('owner', 'controller', 'controller_before_move')]
    facts = {
        'object': 'a',
        'actor': 'you',
        'object_owner': 'you',
        'object_controller': 'opponent',
        'object_controller_before_move': 'opponent',
    }
    assert [guard(rule).check(facts, {}) for rule in rules] == [True, False, False]
    assert guard(rules[2]).check({k: v for k, v in facts.items() if k != 'object_controller_before_move'}, {}) is None
    facts['object_controller_before_move'] = 'you'
    assert guard(rules[2]).check(facts, {}) is True


def test_cause_compares_the_actual_ability_not_the_same_card_or_line():
    rule = 'event.source_ability != action.source_ability'
    port = Endpoint(event='permanent-enters-battlefield', subject='any', actor='you', fragment='', guards=[guard(rule)])
    current = SourceAbilityId(0, None, None, 2, None)
    facts = {'object': 'entrant', 'actor': 'you', 'source': '0'}

    def check(cause):
        return Observation(port.event, facts, {}, cause=cause, action=current).check(port, holder='0')

    assert check(current) is False
    assert check(SourceAbilityId(1, None, None, 2, None)) is True
    assert check(SourceAbilityId(0, None, None, 3, None)) is True
    assert check(SourceAbilityId(0, None, None, 2, 'other')) is True
    assert check(SourceAbilityId(0, None, (9, 1, 'grant'), 2, None)) is True
    assert check(None) is None
    assert check('not-a-source-id') is None


def test_trigger_operand_needs_the_bound_incoming_event():
    rule = 'candidate.resolution.mana_value <= trigger.resolution.mana_value'
    port = Endpoint(
        event='permanent-enters-battlefield', subject='deck', actor='you', fragment='', guards=[guard(rule)]
    )
    facts = {'object': 'offered', 'source': '0', 'actor': 'you'}
    objects = {'offered': {'cmc': 99}, 'incoming': {'cmc': 99}}
    trigger = Observation(port.event, {'object': 'incoming'}, objects, {'incoming': {'cmc': 2}})
    resolution = {'offered': {'cmc': 1}}
    observed = Observation(port.event, facts, objects, resolution, trigger=trigger)
    assert observed.check(port, holder='0', producer=True) is True
    resolution['offered']['cmc'] = 3
    assert observed.check(port, holder='0', producer=True) is False
    resolution['offered']['cmc'] = 1
    observed.trigger = None
    assert observed.check(port, holder='0', producer=True) is None
    observed.trigger = Observation(port.event, {'object': 'incoming'}, objects)
    assert observed.check(port, holder='0', producer=True) is None


@pytest.mark.parametrize(
    'rule',
    [
        'candidate.objects.mana_value == candidate.identity',
        'candidate.controller == source.identity',
        'event.source_ability < action.source_ability',
        'candidate.objects.mana_value eval source.objects.power',
        'other_action.source_ability == action.source_ability',
        'candidate.mana_value == source.objects.power',
    ],
)
def test_malformed_or_mixed_domain_predicates_are_rejected(rule):
    with pytest.raises(ValidationError):
        guard(rule)


def test_provider_schema_has_no_optional_keys_and_old_guard_bytes_round_trip():
    old = {
        'fragment': '',
        'bind': [{'fact': 'object', 'op': 'ne', 'value': '$listener'}],
        'slot': 'object',
        'snapshot': 'objects',
        'mv_above': None,
    }
    from pipeline.transforms.strategy.guard_migration import upgrade_guard

    original = deepcopy(old)
    current = upgrade_guard(old)
    assert original == old
    assert Guard.model_validate_json(Guard.model_validate(current).model_dump_json()).model_dump() == current
    with pytest.raises(ValidationError):
        Guard.model_validate(old)
    assert guard(*[]).check({}, {}) is True
    schema = Guard.model_json_schema()
    for item in [schema, *schema.get('$defs', {}).values()]:
        if item.get('type') == 'object':
            assert item['additionalProperties'] is False
            assert set(item.get('required', [])) == set(item.get('properties', {}))
    rule = 'candidate.objects.mana_value <= source.objects.power'
    raw = current | {'condition': rule}
    assert Guard.model_validate_json(Guard.model_validate(raw).model_dump_json()).model_dump() == raw


def test_listener_source_is_the_checked_ability_holder_not_the_event_producer():
    rule = 'candidate.objects.mana_value < source.objects.power'
    port = Endpoint(event='spell-cast', subject='any', actor='you', fragment='', guards=[guard(rule)])
    facts = {'object': 'spell', 'source': 'spell', 'actor': 'you'}
    objects = {'spell': {'cmc': 2, 'power': '99'}, 'watcher': {'power': '1'}}
    observed = Observation(port.event, facts, objects)
    assert observed.check(port, holder='watcher') is False
    objects['watcher']['power'] = '3'
    objects['spell']['power'] = '0'
    assert observed.check(port, holder='watcher') is True
    objects.pop('watcher')
    assert observed.check(port, holder='watcher') is None
