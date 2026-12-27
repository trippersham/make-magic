"""The live library selector preserves ordered ownership without card rules."""

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy import ability_participants as p
from pipeline.transforms.strategy.ability_selection import slot_bounds


def library_slot(*, owner: str | dict = 'you', top: int | dict = 5, **changes):
    """Use the shared declaration wire form for all contract checks."""
    value = {
        'id': 'selected',
        'eligible': {
            'kind': 'object',
            'zone': 'library',
            'destination': 'exile',
            'controller': None,
            'token': False,
            'fragment': '',
            'guards': [],
            'snapshot': 'objects',
        },
        'count': {'kind': 'library', 'owner': owner, 'top': top},
        'targeting': False,
        'mode': None,
        'distinct_from': [],
        'group_by': None,
    }
    value.update(changes)
    return value


@pytest.mark.parametrize(
    'owner', ['you', 'each-player', {'from': 'target_1', 'role': None, 'via': 'controller-before-move'}]
)
@pytest.mark.parametrize('top', [1, 5, {'through': '-t:land'}])
def test_library_count_round_trip(owner, top):
    value = library_slot(owner=owner, top=top)
    slot = p.LibraryParticipant.model_validate(value)
    assert isinstance(slot.count, p.LibraryCount)
    assert slot.model_dump(by_alias=True) == value
    assert slot_bounds(slot) == (0, top if isinstance(top, int) and owner != 'each-player' else None)


@pytest.mark.parametrize('top', [0, -1, True, 1.0, '1', {'through': ''}, {'through': '-t:land', 'extra': 1}])
def test_library_count_rejects_invalid_top(top):
    with pytest.raises(ValidationError):
        p.LibraryParticipant.model_validate(library_slot(top=top))


@pytest.mark.parametrize(
    'owner',
    [
        'opponent',
        {'from': ['a', 'b'], 'role': None, 'via': 'controller-before-move'},
        {'from': 'target_1', 'role': 'subject', 'via': 'controller-before-move'},
        {'from': 'target_1', 'role': None, 'via': 'owner'},
    ],
)
def test_library_count_rejects_invalid_owner(owner):
    with pytest.raises(ValidationError):
        p.LibraryParticipant.model_validate(library_slot(owner=owner))


@pytest.mark.parametrize('changes', [{'targeting': True}, {'group_by': 'owner'}, {'distinct_from': ['other']}])
def test_library_declaration_rejects_conflicting_selection(changes):
    with pytest.raises(ValidationError):
        p.LibraryParticipant.model_validate(library_slot(**changes))


@pytest.mark.parametrize(
    'field,value',
    [('zone', 'hand'), ('controller', 'you'), ('token', None), ('fragment', 't:creature'), ('snapshot', 'resolution')],
)
def test_library_declaration_rejects_conflicting_eligibility(field, value):
    wire = library_slot()
    wire['eligible'][field] = value
    with pytest.raises(ValidationError):
        p.LibraryParticipant.model_validate(wire)


def compiler_document(owner, *prior):
    """Compile the declaration through the same path as live author intake."""
    from pipeline.transforms.strategy.tests.test_ability_compiler import RESULT, SPELL, packet, ref

    slot = library_slot(owner=owner)
    effect = dict(RESULT, event='card-exiled', subject=ref('selected'), result_id='gone')
    return packet(dict(SPELL, targets=[*prior, slot], effects=[effect]))


def test_library_owner_requires_an_earlier_single_battlefield_object():
    from pipeline.transforms.strategy.ability_compiler import compile_abilities
    from pipeline.transforms.strategy.tests.test_ability_compiler import CREATURE

    owner = {'from': 'body', 'role': None, 'via': 'controller-before-move'}
    prior = dict(CREATURE)
    lines = ["Exile target creature. Exile the top five cards of its controller's library."]
    accepted = compile_abilities(compiler_document(owner, prior), lines, source_name='Library control')
    assert not accepted.diagnostics
    assert accepted.compile().branches
    rejected = compile_abilities(compiler_document(owner), lines, source_name='Library control')
    assert rejected.diagnostics
    assert not rejected.compile().branches


@pytest.mark.parametrize(
    'patch', [{'minimum': 0}, {'maximum': 2}, {'zone': 'hand'}, {'kind': 'spell', 'zone': 'stack'}]
)
def test_library_owner_rejects_non_single_or_non_battlefield_supplier(patch):
    from pipeline.transforms.strategy.ability_compiler import compile_abilities
    from pipeline.transforms.strategy.tests.test_ability_compiler import CREATURE

    prior = dict(CREATURE, **patch)
    if prior['kind'] == 'spell':
        prior = {key: value for key, value in prior.items() if key not in ('destination', 'token', 'snapshot')}
    owner = {'from': 'body', 'role': None, 'via': 'controller-before-move'}
    raw = compile_abilities(
        compiler_document(owner, prior), ['Select a card. Exile the top five cards.'], source_name='Library control'
    )
    assert raw.diagnostics
    assert not any(branch.output and branch.output.event == 'card-exiled' for branch in raw.compile().branches)


def test_library_owner_cannot_cross_modes():
    from pipeline.transforms.strategy.ability_resolution import Scope, Supply
    from pipeline.transforms.strategy.ability_selection import selection_slots

    slot = p.LibraryParticipant.model_validate(
        library_slot(owner={'from': 'body', 'role': None, 'via': 'controller-before-move'})
    )
    earlier = Supply('object', {'origin': 'battlefield'}, mode='other', selection=True, single_selection=True)
    scope = Scope(names={'body': [earlier]})
    with pytest.raises(ValueError):
        selection_slots(slot, [], scope, 1, lambda *_: None)


def test_live_schema_exposes_library_count_and_keeps_archived_slots():
    from jsonschema import Draft202012Validator

    from pipeline.transforms.strategy.ability_contract import Extraction
    from pipeline.transforms.strategy.tests.test_ability_compiler import CREATURE, RESULT, SPELL, packet, ref

    validator = Draft202012Validator(Extraction.model_json_schema())
    live = compiler_document('you').model_dump(mode='json', by_alias=True)
    assert validator.is_valid(live)
    wire = live['abilities'][0]['targets'][0]['count']
    for key in ('kind', 'owner', 'top'):
        removed = wire.pop(key)
        assert not validator.is_valid(live)
        wire[key] = removed
    wire['top'] = True
    assert not validator.is_valid(live)
    wire['top'] = {'through': '-t:land'}
    assert validator.is_valid(live)
    old = packet(dict(SPELL, targets=[CREATURE], effects=[dict(RESULT, event='untap', subject=ref('body'))]))
    assert Extraction.model_validate_json(old.model_dump_json()) == old
    assert not validator.is_valid(old.model_dump(mode='json', by_alias=True))


@pytest.mark.parametrize(
    'changes', [{'selection': False}, {'single_selection': False}, {'kind': 'player'}, {'row': 2}, {'role': 'found'}]
)
def test_library_owner_rejects_unknown_identity_or_scope(changes):
    from dataclasses import replace

    from pipeline.transforms.strategy.ability_resolution import Scope, Supply
    from pipeline.transforms.strategy.ability_selection import selection_slots

    slot = p.LibraryParticipant.model_validate(
        library_slot(owner={'from': 'body', 'role': None, 'via': 'controller-before-move'})
    )
    earlier = replace(Supply('object', {'origin': 'battlefield'}, selection=True, single_selection=True), **changes)
    scope = Scope(names={'body': [earlier]}, row=1)
    with pytest.raises(ValueError):
        selection_slots(slot, [], scope, 1, lambda *_: None)


def test_library_slot_cannot_supply_its_own_prior_owner():
    from pipeline.transforms.strategy.ability_compiler import compile_abilities

    owner = {'from': 'selected', 'role': None, 'via': 'controller-before-move'}
    raw = compile_abilities(compiler_document(owner), ['Exile the top five cards.'], source_name='Library control')
    assert raw.diagnostics
    assert not raw.compile().branches


def test_library_eligibility_rejects_guards_and_alternatives():
    wire = library_slot()
    obj = dict(wire['eligible'])
    obj['guards'] = [{'fragment': '', 'bind': [], 'slot': 'object', 'snapshot': 'objects', 'mv_above': None}]
    with pytest.raises(ValidationError):
        p.LibraryParticipant.model_validate(wire | {'eligible': obj})
    with pytest.raises(ValidationError):
        p.LibraryParticipant.model_validate(wire | {'eligible': {'one_of': [wire['eligible'], wire['eligible']]}})


def test_library_prior_owner_uses_live_target_declaration():
    from jsonschema import Draft202012Validator

    from pipeline.transforms.strategy.ability_compiler import compile_abilities
    from pipeline.transforms.strategy.ability_contract import Extraction
    from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named

    owner = {'from': 'body', 'role': None, 'via': 'controller-before-move'}
    document = compiler_document(owner, named('body', targeting=True))
    wire = document.model_dump(mode='json', by_alias=True)
    assert Draft202012Validator(Extraction.model_json_schema()).is_valid(wire)
    raw = compile_abilities(
        document,
        ["Exile target creature. Exile the top five cards of its controller's library."],
        source_name='Library control',
    )
    assert not raw.diagnostics
    assert any(branch.output and branch.output.event == 'card-exiled' for branch in raw.compile().branches)


def test_provider_and_runtime_reject_mixed_library_and_ordinary_choices():
    from jsonschema import Draft202012Validator

    from pipeline.transforms.strategy.ability_contract import Extraction

    validator = Draft202012Validator(Extraction.model_json_schema())
    for field, bad in (
        ('targeting', True),
        ('targeting', 0),
        ('group_by', 'owner'),
        ('distinct_from', ['other']),
        ('zone', 'hand'),
        ('controller', 'you'),
        ('fragment', 't:land'),
        ('token', True),
        ('token', 0),
        ('snapshot', 'resolution'),
    ):
        wire = compiler_document('you').model_dump(mode='json', by_alias=True)
        slot = wire['abilities'][0]['targets'][0]
        (slot if field in slot else slot['eligible'])[field] = bad
        assert not validator.is_valid(wire), field
        with pytest.raises(ValidationError):
            Extraction.model_validate(wire)
