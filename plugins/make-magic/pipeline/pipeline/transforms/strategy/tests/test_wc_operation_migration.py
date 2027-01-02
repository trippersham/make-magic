"""Offline declaration migrations preserve receipts and fail on conflicting terms."""

from copy import deepcopy

import pytest

from pipeline.transforms.strategy import ability_migration
from pipeline.transforms.strategy.tests.test_ability_author import REPLY, SPELL

SELF = {'from': 'self', 'role': None, 'via': None}
ACTION = {**SELF, 'from': 'selected'}
GRANT = {
    'event': 'ability-granted',
    'granted_keyword': None,
    'grant_amount': None,
    'granted_ability': None,
    'inherit': None,
}
RESPONSE = {
    'kind': 'spell',
    'operation': 'change',
    'clause': 'Choose new targets for target spell.',
    'controlled': None,
    'protects_you': False,
    'single_only': False,
}
KEYWORD = {'clause': None, 'mana': None, 'land_type': None, 'value': None}


def migrated(*effects, keywords=()):
    old = dict(REPLY, abilities=[dict(SPELL, effects=list(effects))], keywords=[{'keyword': x} for x in keywords])
    copy = deepcopy(old)
    current = ability_migration.migrate_operations(old)
    assert current == ability_migration.migrate_operations(current)
    assert old == copy
    return current


def test_quoted_grants_and_alternative_targets_cannot_lose_their_owner():
    selections = [
        dict(GRANT, granted_keyword='ward', grant_amount=2),
        dict(GRANT, granted_ability='own'),
        dict(GRANT, inherit={'source': SELF}),
    ]
    card = dict(REPLY, tokens=[{'token': {'abilities': [dict(SPELL, effects=selections)]}}])
    issued = ability_migration.migrate_operations(card)
    effects = issued['tokens'][0]['token']['abilities'][0]['effects']
    assert [e['grant'] for e in effects] == [
        {'keyword': 'ward', 'amount': 2},
        {'ability': 'own'},
        {'inherit': {'source': SELF}},
    ]
    assert all(e.keys() == {'event', 'grant'} for e in effects)
    row = {'response': RESPONSE, 'action': ACTION, 'replacement': None}
    redirect = dict(row, replacement=SELF)
    protected = dict(row, response=dict(RESPONSE, operation='counter', controlled=''))
    results = migrated(row, redirect, protected)['abilities'][0]['effects']
    change, directed, counter = (result['response'] for result in results)
    assert all(result.keys() == {'response'} for result in results)
    assert all(result['response']['action'] == ACTION for result in results)
    assert change['operation'] == 'change' and 'destination' not in change
    assert directed['operation'] == 'redirect' and directed['destination'] == SELF
    assert counter['controlled'] == '' and 'single_only' not in counter and 'destination' not in counter


@pytest.mark.parametrize(
    'effect',
    [
        GRANT,
        dict(GRANT, granted_keyword='haste', granted_ability='own'),
        dict(GRANT, inherit={'source': SELF}, grant_amount=1),
        dict(GRANT, granted_keyword='flying', grant={'keyword': 'haste'}),
        {'response': dict(RESPONSE, operation='counter', protects_you=True), 'action': ACTION, 'replacement': SELF},
        {'response': dict(RESPONSE, action=SELF), 'action': ACTION, 'replacement': None},
    ],
)
def test_no_first_match_wins_on_an_ambiguous_declaration(effect):
    with pytest.raises(ValueError):
        migrated(effect)


def test_cycling_type_is_evidence_and_real_arguments_survive():
    inputs = [
        dict(KEYWORD, name='cycling', mana='{1}'),
        dict(KEYWORD, name='fabricate', value=2),
        dict(KEYWORD, name='populate'),
        dict(KEYWORD, name='unknown', clause='Unknown'),
    ]
    actual = migrated(keywords=inputs)
    assert [k['keyword'] for k in actual['keywords']] == [
        {'name': 'cycling', 'mana': '{1}', 'land_type': None},
        {'name': 'fabricate', 'value': 2},
        {'name': 'populate'},
        {'name': 'unknown', 'clause': 'Unknown'},
    ]


@pytest.mark.parametrize(
    ('name', 'amount', 'expected'),
    [(None, None, None), ('flying', None, {'keyword': 'flying'}), ('ward', 2, {'keyword': 'ward', 'amount': 2})],
)
def test_grant_observations_migrate_in_both_positions(name, amount, expected):
    match = {'event': 'ability-granted', 'granted_keyword': name, 'grant_amount': amount}
    action = dict(SPELL, triggers=[{'match': match}], effects=[{'replace': {'match': match.copy()}}])
    archive = dict(REPLY, abilities=[action])
    result = ability_migration.migrate_operations(archive)
    restored = result['abilities'][0]
    assert (
        restored['triggers'][0]['match']
        == restored['effects'][0]['replace']['match']
        == {'event': 'ability-granted', 'grant': expected}
    )
    assert result == ability_migration.migrate_operations(result)
    assert 'grant' not in match
    for conflict in ({'grant': None}, {'granted_keyword': None, 'grant_amount': 1}):
        action['triggers'][0]['match'] = match | conflict
        with pytest.raises(ValueError, match=r'(amount|filter)'):
            ability_migration.migrate_operations(archive)
