"""The new author must have one way to cite X. Old evidence migrates by use."""

from copy import deepcopy

import pytest
from jsonschema import Draft202012Validator
from pydantic import ValidationError

from pipeline.transforms.strategy import ability_participants as p
from pipeline.transforms.strategy import provision_values as v
from pipeline.transforms.strategy import typed_guards
from pipeline.transforms.strategy.ability_migration import migrate_guards

OLD = {'from': 'announcement', 'property': 'X'}
CHOICE = {'from': 'action', 'property': 'chosen_x'}
RESULT = {'from': 'action', 'property': 'effective_x'}


@pytest.mark.parametrize('extra', [{}, {'plus': 1}])
def test_a_selection_bound_requires_an_action_supplier(extra):
    valid = Draft202012Validator(p.BoundedCount.model_json_schema())
    for operand in (CHOICE, RESULT):
        count = {'kind': 'exact', 'amount': operand | extra}
        assert valid.is_valid(count)
        assert p.BoundedCount.model_validate(count).model_dump() == count
    old = {'kind': 'exact', 'amount': OLD | extra}
    assert not valid.is_valid(old)
    with pytest.raises(ValidationError):
        p.BoundedCount.model_validate(old)


def test_legacy_x_is_replay_only_even_in_an_unreachable_arm():
    assert 'announcement.X' not in typed_guards.types()
    assert 'announcement.X' not in typed_guards.guidance()
    with pytest.raises(ValidationError):
        p.Guard.model_validate(
            {'condition': 'true || announcement.X == 0', 'slot': 'object', 'snapshot': 'objects', 'fragment': ''}
        )
    with pytest.raises(ValidationError):
        v.SacrificeValue.model_validate(
            {'kind': 'activation-sacrifice-count', 'clause': 'Sacrifice X tokens', 'amount': OLD}
        )


def test_nested_migration_rebinds_only_the_value_and_leaves_the_original_sealed():
    guard = {
        'slot': 'object',
        'snapshot': 'resolution',
        'fragment': '',
        'condition': 'event.choice == "announcement.X" && candidate.resolution.mana_value <= announcement.X',
    }
    action = {
        'targets': [
            {'targeting': True, 'count': {'kind': 'exact', 'amount': OLD | {'plus': 1}}},
            {'targeting': False, 'count': {'kind': 'total-mana-value', 'maximum': OLD}},
            {'targeting': False, 'count': {'kind': 'up-to', 'amount': {'from': 'announcement', 'property': 'limit'}}},
        ],
        'effects': [
            {'provision': {'kind': 'activation-sacrifice-count', 'amount': OLD}},
            {'provision': {'kind': 'signed-stat-value', 'amount': OLD}},
            {'provision': {'kind': 'event-quantity', 'amount': OLD}},
            {'found': {'guards': [guard]}},
        ],
    }
    raw = {'tokens': [{'token': {'abilities': [action]}}]}
    saved = deepcopy(raw)
    migrated = migrate_guards(raw)
    assert raw == saved and migrate_guards(migrated) == migrated
    checked = migrated['tokens'][0]['token']['abilities'][0]
    a, b, c = checked['targets']
    assert a['count']['amount'] == CHOICE | {'plus': 1}
    assert b['count']['maximum'] == RESULT
    assert c == action['targets'][2]
    assert [x['provision']['amount'] for x in checked['effects'][:3]] == [CHOICE, RESULT, RESULT]
    condition = checked['effects'][3]['found']['guards'][0]['condition']
    assert condition == 'event.choice == "announcement.X" && candidate.resolution.mana_value <= action.effective_x'


@pytest.mark.parametrize('kind', ['triggered', 'static', 'activated', 'spell'])
@pytest.mark.parametrize('ancient', [False, True])
def test_only_an_announced_action_can_supply_a_chosen_x(kind, ancient):
    from pipeline.transforms.strategy.ability_migration import migrate_values

    ref = {'from': 'X', 'at': 'announcement'} if ancient else OLD
    target = {'targeting': True, 'count': {'kind': 'up-to', 'amount': ref}}
    source = {'abilities': [{'kind': kind, 'targets': [target]}]}
    saved = deepcopy(source)
    updated = migrate_values(source) if ancient else migrate_guards(source)
    amount = updated['abilities'][0]['targets'][0]['count']['amount']
    assert amount == (CHOICE if kind in ('spell', 'activated') else RESULT)
    assert source == saved and migrate_values(updated) == updated
