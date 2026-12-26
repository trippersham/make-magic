"""Permanent selectors are card-type unions. Costs and spell eligibility have their own proof."""

import pytest

from pipeline.transforms.strategy.ability_contract import Trigger
from pipeline.transforms.strategy.ability_participants import ObjectSelection
from pipeline.transforms.strategy.ability_resolution import participant
from pipeline.transforms.strategy.fragments import compile_fragment
from pipeline.transforms.strategy.tests.test_ability_compiler import CREATURE, trigger


@pytest.mark.parametrize('alias', ['t:permanent', 'is:permanent'])
def test_object_selector_retains_source_and_restricts_the_type_union(alias):
    printed = f'{alias} -t:land mv<=3'
    obj = ObjectSelection.model_validate(dict(CREATURE, fragment=printed))
    match = compile_fragment(participant(obj).fields['fragment'])
    assert obj.fragment == printed
    assert match({'type_line': 'Artifact Creature — Golem', 'cmc': 3}) is True
    assert match({'type_line': 'Battle — Siege', 'cmc': 4}) is False
    assert match({'type_line': 'Artifact Land', 'cmc': 0}) is False
    assert match({'type_line': 'Kindred Instant — Goblin', 'cmc': 1}) is False
    assert match({}) is None
    with pytest.raises(ValueError):
        compile_fragment(printed)


def test_entry_condition_retains_parentheses_and_does_not_change_a_quoted_name():
    clause = '(t:permanent -t:creature) or !"First t:permanent"'
    source = trigger('permanent-enters-battlefield', fragment=clause)
    declaration = Trigger.model_validate(source)
    endpoint = declaration.match.as_endpoint()
    assert declaration.match.fragment == clause
    match = compile_fragment(endpoint.fragment)
    assert match({'type_line': 'Creature — Elf', 'name': 'Second'}) is False
    assert match({'type_line': 'Creature — Elf', 'name': 'First t:permanent'}) is True
    assert match({'type_line': 'Enchantment', 'name': 'Second'}) is True


@pytest.mark.parametrize('invalid', ['t:permanentish', '-t:permanent', 't:permanent or t:typo', 'x(t:permanent)'])
def test_ambiguous_spelling_and_invalid_neighbors_stay_unsupported(invalid):
    obj = ObjectSelection.model_validate(dict(CREATURE, fragment=invalid))
    with pytest.raises(ValueError):
        participant(obj)


def test_permanent_spell_observation_keeps_type_and_color_filters_together():
    observation = Trigger.model_validate(trigger('spell-cast', fragment='c:r is:permanent'))
    veto = compile_fragment(observation.match.as_endpoint().fragment)
    assert veto({'colors': ['R'], 'type_line': 'Artifact Creature'}) is True
    assert veto({'colors': ['R'], 'type_line': 'Instant'}) is False
    assert veto({'colors': ['G'], 'type_line': 'Enchantment'}) is False
