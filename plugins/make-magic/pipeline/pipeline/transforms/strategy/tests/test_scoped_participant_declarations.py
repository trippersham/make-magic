"""Named choices preserve one binding independently of targeting and count syntax."""

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy.ability_compiler import compile_abilities
from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ, RESULT, SPELL, packet, ref


def named(name='chosen', *, count=None, targeting=False, eligible=None, group_by=None, mode=None):
    return {
        'id': name,
        'eligible': eligible or dict(OBJ, zone='battlefield', fragment='t:creature'),
        'count': count or {'kind': 'exact', 'amount': 1},
        'targeting': targeting,
        'mode': mode,
        'distinct_from': [],
        'group_by': group_by,
    }


def document(slot):
    return packet(
        dict(SPELL, targets=[slot], effects=[dict(RESULT, event='untap', subject=ref(slot.get('id', 'chosen')))])
    )


@pytest.mark.parametrize('targeting', [False, True])
def test_named_choice_controls_targeting_at_real_compiler(targeting):
    doc = document(named(targeting=targeting))
    raw = compile_abilities(
        doc, ['Untap target creature.' if targeting else 'Choose a creature. Untap it.'], source_name='Choice'
    )
    assert not raw.diagnostics
    branches = raw.compile().branches
    assert sum(b.output is not None and b.output.event == 'became-target' for b in branches) == int(targeting)
    untap = next(b for b in branches if b.output and b.output.event == 'untap')
    assert untap.targets is targeting
    assert doc == type(doc).model_validate_json(doc.model_dump_json())


@pytest.mark.parametrize(
    'patch',
    [
        {'targeting': 'false'},
        {'count': {'kind': 'exact', 'amount': -1}},
        {'count': {'kind': 'any', 'maximum': 999}},
        {'count': {'kind': 'range', 'minimum': 2, 'maximum': 1}},
        {'eligible': dict(OBJ, kind='selection')},
        {'group_by': 'name'},
        {'unexpected': None},
    ],
)
def test_named_provider_output_is_closed(patch):
    with pytest.raises(ValidationError):
        document(named() | patch)


def test_all_named_wire_fields_are_required():
    for key in named():
        missing = named()
        del missing[key]
        with pytest.raises(ValidationError):
            document(missing)


def test_player_array_cannot_bypass_mixed_domain_contract():
    player = {'kind': 'player', 'player': 'either', 'guards': []}
    with pytest.raises(ValidationError):
        document(named(eligible={'one_of': [player, player]}))
    with pytest.raises(ValidationError):
        document(named(eligible={'one_of': [player, dict(OBJ)]}))
    assert document(named(eligible={'one_of': {'player': player, 'permanent': dict(OBJ)}}))


def test_provider_schema_hides_old_slots_but_replay_accepts_them():
    from jsonschema import Draft202012Validator

    from pipeline.transforms.strategy.ability_contract import Extraction, Selecting
    from pipeline.transforms.strategy.tests.test_ability_compiler import CREATURE

    raw = dict(SPELL, targets=[CREATURE], effects=[dict(RESULT, event='untap', subject=ref('body'))])
    old = packet(raw)
    ability = old.abilities[0]
    assert isinstance(ability, Selecting)
    assert ability.targets[0].model_dump() == CREATURE
    provider = Draft202012Validator(Extraction.model_json_schema())
    assert provider.is_valid(document(named()).model_dump(mode='json'))
    assert not provider.is_valid(old.model_dump(mode='json'))


def test_controller_references_belong_only_to_eligible_declarations():
    from pipeline.transforms.strategy import ability_participants as p

    controlled = dict(OBJ, controller=ref('trigger', 'destination'))
    with pytest.raises(ValidationError):
        p.Object.model_validate(controlled)
    linked = p.LinkedToken.model_validate(controlled)
    assert isinstance(linked.controller, p.Ref)
    assert document(named(eligible=controlled))


@pytest.mark.parametrize(
    'count',
    [
        {'kind': 'exact', 'amount': {'from': 'X'}},
        {'kind': 'up-to', 'amount': {'from': 'announcement'}},
        {'kind': 'exact', 'amount': {'from': 'payment', 'property': 'action', 'plus': -1}},
        {'kind': 'exact', 'amount': {'from': 'payment', 'property': 'action', 'plus': True}},
        {'kind': 'total-mana-value', 'maximum': 3},
        {'kind': 'total-mana-value', 'maximum': -1, 'snapshot': 'objects'},
        {'kind': 'if-possible', 'amount': 0},
        {'kind': 'range', 'minimum': 0},
        {'kind': 'each', 'maximum': 100},
    ],
)
def test_missing_and_malformed_count_forms_fail_closed(count):
    with pytest.raises(ValidationError):
        document(named(count=count))
