"""Static predicates read one Event subject. Participant bindings belong to the Event."""

from types import MappingProxyType

import pytest

from pipeline.transforms.strategy.fragments import compile_fragment


def test_cached_fragment_evaluates_each_subject_independently() -> None:
    assert compile_fragment('')({}) is True
    assert compile_fragment('  \t')({}) is True
    matches = compile_fragment('t:artifact mv>=4')
    assert compile_fragment('t:artifact mv>=4') is matches
    assert matches(MappingProxyType({'type_line': 'Artifact', 'cmc': 4.0})) is True
    assert matches({'type_line': 'Artifact', 'cmc': 3, 'mv': 5}) is False
    assert matches({'type_line': 'Artifact', 'mv': 5}) is None


def test_type_terms_match_whole_words_on_the_effective_object() -> None:
    matches = compile_fragment('TYPE:land (t:island OR (t:desert -t:basic))')
    assert matches({'type_line': 'Basic Land — Island'}) is True
    assert matches({'type_line': 'Land — Plains Desert'}) is True
    assert matches({'type_line': 'Basic Land — Desert'}) is False
    assert matches({'type_line': 'Creature — Island Fish'}) is False
    assert compile_fragment('t:elf')({'type_line': 'Creature — Half-Elf'}) is False
    assert compile_fragment('t:warrior')({'type_line': 'Token Creature — Elf Warrior'}) is True
    assert compile_fragment('t:goblin')({'type_line': 'Kindred Instant — Goblin'}) is True


def test_implicit_and_binds_more_tightly_than_or() -> None:
    matches = compile_fragment('t:basic t:land or t:artifact mv<=3')
    assert matches({'type_line': 'Basic Land'}) is True
    assert matches({'type_line': 'Land', 'cmc': 0}) is False
    assert matches({'type_line': 'Artifact', 'cmc': 3}) is True
    assert matches({'type_line': 'Artifact', 'cmc': 4}) is False


def test_color_is_inclusion_in_colors_even_for_a_multicolor_subject() -> None:
    matches = compile_fragment('color:g c:U -c:b')
    assert matches({'colors': ['G', 'R', 'U']}) is True
    assert matches({'colors': 'Gu'}) is True
    assert matches({'colors': ['G', 'U', 'B']}) is False
    assert compile_fragment('-c:u')({'colors': []}) is True
    assert compile_fragment('-c:u')({'color_identity': ['G']}) is None


def test_numeric_comparisons_use_effective_stats_and_preserve_fractional_mana_value() -> None:
    card = {'power': '-1', 'toughness': '2', 'cmc': 2.5}
    assert compile_fragment('pow=-1 tou!=3 mv>2 mv<3')(card) is True
    assert compile_fragment('-pow<0')(card) is False
    assert compile_fragment('pow>=2 tou<=3')({'power': 2, 'toughness': 3}) is True
    assert compile_fragment('mv=0')({'cmc': 0}) is True
    assert compile_fragment('pow>1')({'power': '1.5'}) is True


def test_unrepresentable_stat_is_unknown_even_under_negation() -> None:
    assert compile_fragment('-pow=0')({'power': '9' * 5000}) is None


@pytest.mark.parametrize(
    ('field', 'atom', 'values'),
    [
        ('type_line', 't:creature', [None, [], '', ' ', '?', 'cretaure', 'Legendary', 'Land — ?']),
        ('colors', 'c:g', [None, True, '', ['G', '?'], ['UG'], [1], 'green', 'X']),
        ('cmc', 'mv>=4', [None, False, -1, '4', float('nan'), float('inf')]),
        ('power', 'pow>2', [None, True, '*', '1+*', '', 'NaN', '1e3']),
        ('toughness', 'tou=4', [None, '4-*', '?', [], float('-inf')]),
    ],
)
def test_missing_or_invalid_characteristics_stay_unknown_under_negation(
    field: str, atom: str, values: list[object]
) -> None:
    for query in (atom, '-' + atom):
        matches = compile_fragment(query)
        assert matches({}) is None
        for value in values:
            assert matches({field: value}) is None, (query, value)


def test_only_decisive_terms_override_an_unknown() -> None:
    card = {'type_line': 'Creature', 'power': '*', 'toughness': '3'}
    assert compile_fragment('pow>=3 t:artifact')(card) is False
    assert compile_fragment('t:artifact pow>=3')(card) is False
    assert compile_fragment('t:creature -pow<3')(card) is None
    assert compile_fragment('(pow>=3 or tou>=3) t:creature')(card) is True
    assert compile_fragment('tou>=3 or pow>=3')(card) is True
    assert compile_fragment('pow>=3 or tou>3')(card) is None


def test_merged_faces_need_one_selected_subject_before_any_characteristic_is_known() -> None:
    front = {'type_line': 'Artifact', 'cmc': 4, 'colors': ['U']}
    back = {'type_line': 'Creature', 'power': '3', 'colors': ['R']}
    merged = {**front, **back, 'type_line': 'Artifact // Creature', 'colors': ['U', 'R']}
    assert compile_fragment('t:artifact t:creature')(merged) is None
    assert compile_fragment('-t:land')(merged) is None
    assert compile_fragment('mv>=4 c:r')(merged) is None
    assert compile_fragment('pow>=3')({**front, **back, 'card_faces': [front, back]}) is None
    assert compile_fragment('mv>=4 c:r')(front) is False
    assert compile_fragment('mv>=4 c:r')(back) is None
    assert compile_fragment('')(merged) is True


@pytest.mark.parametrize(
    'text',
    [
        'controller:you',
        't:land or -caster:opponent',
        'is:token',
        'origin:library',
        'otag:draw',
        'o:draw',
        'type:/land/',
        '-t:cretaure',
        't:desret',
        't:land or -type:warriorr',
        't:',
        'c:x',
        'color:green',
        'mv>>4',
        'cmc=2',
        'pow=*',
        'tou>nan',
        'mv>=4garbage',
        '-(t:land)',
        '--t:land',
        't:land and t:basic',
        't:land or',
        'or t:land',
        't:land or or t:basic',
        '()',
        '(t:land',
        't:land)',
        't:land ()',
        't:land(t:basic)',
        '(t:land)or(t:basic)',
        '(' * 1000 + 't:land' + ')' * 1000,
    ],
)
def test_invalid_syntax_fails_at_compile_time_even_in_an_alternative(text: str) -> None:
    with pytest.raises(ValueError):
        compile_fragment(text)


def test_enchantment_token_subtypes_from_official_list() -> None:
    assert compile_fragment('t:role -t:shard')({'type_line': 'Enchantment — Aura Role'}) is True
    assert compile_fragment('t:shard -t:aura')({'type_line': 'Enchantment — Shard'}) is True
