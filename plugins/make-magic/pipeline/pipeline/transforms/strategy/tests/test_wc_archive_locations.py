"""Offline structural diagnostics on portable archive shapes. No sealed inputs required."""

from copy import deepcopy

import pytest
from pydantic import TypeAdapter, ValidationError

from pipeline.transforms.strategy import ability_migration as migration
from pipeline.transforms.strategy.structured_author import GenerationError, checked_document
from tools.whole_card_locations import failure_locations
from tools.whole_card_migration import CANONICAL


def test_all_failed_guards_keep_their_owner_and_valid_siblings():
    good = {'slot': 'object', 'snapshot': 'objects', 'bind': [], 'mv_above': None, 'fragment': ''}
    bad = dict(good, bind=[{'fact': 'bogus', 'op': 'eq', 'value': 1}])
    action = {'guards': [good, bad], 'check': [{'guard': dict(good, slot='invalid')}]}
    doc = {'tokens': [{'token': {'abilities': [action]}}]}
    original = deepcopy(doc)
    with pytest.raises(ValueError) as failure:
        migration.migrate_guards(doc)
    prefix = '/tokens/0/token/abilities/0'
    got = failure_locations(doc, failure.value, version=28)
    assert got == [
        {'pointer': prefix + '/guards/1', 'code': 'guard'},
        {'pointer': prefix + '/check/0/guard', 'code': 'guard'},
    ]
    assert doc == original
    action['guards'].pop()
    assert failure_locations(doc, failure.value, version=28) == got[1:]
    action['check'].clear()
    assert failure_locations(doc, failure.value, version=28) == []
    assert migration.migrate_guards(doc)


def test_only_existing_locations_survive_and_no_error_text_escapes():
    doc = {'abilities': [{'moves_library': None, 'effects': [{}]}]}
    for error, path in [
        ('Conflicting library movement at /abilities/0/moves_library', '/abilities/0/moves_library'),
        ('/abilities/0/effects/0: missing evidence', '/abilities/0/effects/0'),
    ]:
        assert failure_locations(doc, ValueError(error), version=34) == [{'pointer': path, 'code': 'migration'}]
    for error in ('unbound', 'at /abilities/2', '/abilities/0/absent: bogus', 'bad at /abilities/0 more'):
        assert failure_locations(doc, ValueError(error), version=34) == []
    assert failure_locations(doc, GenerationError('malformed'), version=34) == []


def test_typed_errors_retain_distinct_escaped_locations():
    doc = {'a~/b': ['wrong', 2, 'wrong']}
    with pytest.raises(ValidationError) as failure:
        TypeAdapter(dict[str, list[int]]).validate_python(doc)
    assert failure_locations(doc, failure.value, version=34) == [
        {'pointer': '/a~0~1b/0', 'code': 'int_parsing'},
        {'pointer': '/a~0~1b/2', 'code': 'int_parsing'},
    ]


def test_schema_rejection_keeps_array_index():
    with pytest.raises(GenerationError) as failure:
        checked_document(b'{"a":[0,null]}', {'properties': {'a': {'items': {'type': 'integer'}}}})
    assert failure_locations({'a': [0, None]}, failure.value, version=34) == [{'pointer': '/a/1', 'code': 'type'}]


@pytest.mark.skipif(not hasattr(migration, 'migrate_requirements'), reason='Wheel has no canonical upgrade')
def test_all_rejected_after_references_keep_original_indices():
    ref = {'from': 'earlier', 'role': 'action', 'via': None}
    refs = [dict(ref, role='object'), ref, dict(ref, via='other')]
    effect = {'after': refs, 'requires': [], 'check': []}
    doc = {'abilities': [{'effects': [effect]}], 'tokens': []}
    with pytest.raises(ValueError) as failure:
        migration.migrate_requirements(doc)
    assert failure_locations(doc, failure.value, version=34) == [
        {'pointer': f'/abilities/0/effects/0/after/{i}', 'code': 'after'} for i in (0, 2)
    ]
    effect['after'] = [ref]
    assert failure_locations(doc, failure.value, version=34) == []
    assert migration.migrate_requirements(doc)


@pytest.mark.skipif(not CANONICAL, reason='Requires canonical and direct at startup')
def test_rejected_grant_retains_both_original_fields_without_union_noise():
    from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, EMPTY, HASTE, SPELL
    from tools.whole_card_migration import _upgrade

    bad = dict(HASTE, grant_amount=2)
    doc = dict(EMPTY, abilities=[dict(SPELL, effects=[DRAW, bad])])
    original = deepcopy(doc)
    with pytest.raises(ValidationError) as failure:
        _upgrade(doc, [])
    path = '/abilities/0/effects/1'
    assert failure_locations(doc, failure.value, version=34) == [
        {'pointer': path, 'code': 'invalid-union'},
        {'pointer': path + '/grant_amount', 'code': 'extra_forbidden'},
        {'pointer': path + '/granted_keyword', 'code': 'literal_error'},
    ]
    assert doc == original
    assert failure_locations(EMPTY, failure.value, version=34) == []
    bad['grant_amount'] = None
    assert _upgrade(doc, [])[0]['abilities'][0]['effects'][1]['grant'] == {'keyword': 'haste'}


def test_missing_after_reference_or_converter_cannot_create_proof():
    doc = {'abilities': [{'effects': [{'after': [None]}]}]}
    error = ValueError('Expected an unqualified operation success')
    assert failure_locations(doc, error, version=34) == []


def test_incomplete_dependency_names_only_present_fields():
    effect = {'after': [], 'requires': []}
    doc = {'abilities': [{'effects': [effect]}], 'tokens': []}
    if not hasattr(migration, 'migrate_requirements'):
        pytest.skip('Wheel has no canonical upgrade')
    with pytest.raises(ValueError) as failure:
        migration.migrate_requirements(doc)
    assert failure_locations(doc, failure.value, version=34) == [
        {'pointer': '/abilities/0/effects/0/after', 'code': 'incomplete-dependencies'}
    ]
