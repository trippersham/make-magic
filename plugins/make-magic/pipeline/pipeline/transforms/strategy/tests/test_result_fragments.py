"""Check static restrictions on the selected object of an Event."""

import pytest

from pipeline.transforms.strategy.card_rules import Endpoint
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.fragments import compile_fragment


@pytest.mark.parametrize(
    ('fragment', 'swan', 'devourer'),
    [
        ('t:creature -kw:flying', False, True),
        ('t:creature keyword:shadow', False, True),
        ('t:creature keyword:flying', True, False),
        ('t:creature -keyword:flying', False, True),
    ],
)
def test_target_keywords_belong_to_the_selected_creature(fragment: str, swan: bool, devourer: bool) -> None:
    """Salvation Swan, Faceless Devourer and the two modes of Branching Bolt select different targets."""
    port = Endpoint(event='became-target', subject='deck', actor='either', fragment=fragment)
    objects = {
        'Salvation Swan': {'type_line': 'Creature — Bird Cleric', 'keywords': ['Flying', 'Flash']},
        'Faceless Devourer': {'type_line': 'Creature — Nightmare Horror', 'keywords': ['Shadow']},
    }
    for source, target, expected in (
        ('Faceless Devourer', 'Salvation Swan', swan),
        ('Salvation Swan', 'Faceless Devourer', devourer),
    ):
        hit = Observation('became-target', {'source': source, 'object': target}, objects)
        assert hit.check(port, holder=source, producer=True) is expected


def test_absent_keyword_requires_a_known_list_even_under_negation() -> None:
    matches = compile_fragment('-KW:Flying')
    assert matches({'keywords': [], 'oracle_text': 'Creatures you control gain flying.'}) is True
    assert matches({'keywords': ['FLYING']}) is False
    assert matches({'keywords': ['Flying'], 'type_line': 'Creature // Land'}) is None
    assert matches({'oracle_text': 'Flying'}) is None
    for invalid in (None, 'Flying', [''], [' '], [None], ['Shadow', 3]):
        assert matches({'keywords': invalid}) is None


def test_detention_sphere_excludes_the_exact_name_across_printings() -> None:
    matches = compile_fragment('-t:land -!"Detention Sphere"')
    assert matches({'type_line': 'Enchantment', 'name': 'Detention Sphere|RTR|155'}) is False
    assert matches({'type_line': 'Enchantment', 'name': 'DETENTION SPHERE'}) is False
    assert matches({'type_line': 'Enchantment', 'name': 'Sphere of Safety'}) is True
    assert matches({'type_line': 'Land', 'name': 'Plains'}) is False
    assert matches({'type_line': 'Enchantment'}) is None
    for invalid in (None, '', ' ', [], 'Front // Back'):
        assert matches({'type_line': 'Enchantment', 'name': invalid}) is None


def test_quoted_name_stays_one_term_inside_a_group() -> None:
    matches = compile_fragment('(!"Fact or Fiction" or !"B.F.M. (Big Furry Monster)") -t:land')
    assert matches({'type_line': 'Instant', 'name': 'Fact or Fiction'}) is True
    assert matches({'type_line': 'Creature', 'name': 'B.F.M. (Big Furry Monster)'}) is True
    assert matches({'type_line': 'Instant', 'name': 'Fact'}) is False
    assert matches({'type_line': 'Instant', 'name': 'Fact or Fiction II'}) is False


def test_lowercasing_a_name_cannot_shift_the_next_term() -> None:
    # The lowercase form of dotted capital I takes two code points.
    assert compile_fragment('!"İ" or t:land')({'type_line': 'Land'}) is True


def test_desecrate_reality_exiles_even_and_returns_odd_permanents() -> None:
    exile = compile_fragment('mv:even')
    returning = compile_fragment(
        '(t:land or t:creature or t:artifact or t:enchantment or t:battle or t:planeswalker) mv:odd'
    )
    land = {'type_line': 'Land', 'cmc': 0}
    sphere = {'type_line': 'Enchantment', 'cmc': 3.0}
    swan = {'type_line': 'Creature — Bird Cleric', 'cmc': 4.0}
    assert exile(land) is True and returning(land) is False
    assert exile(sphere) is False and returning(sphere) is True
    assert exile(swan) is True and returning(swan) is False
    assert returning({'type_line': 'Instant', 'cmc': 7}) is False
    for fragment in ('mv:even', 'mv:odd', '-mv:even', '-mv:odd'):
        matches = compile_fragment(fragment)
        assert matches({}) is None
        for invalid in (False, -1, 2.5, '2', float('nan'), float('inf')):
            assert matches({'cmc': invalid}) is None


def test_cave_search_checks_the_land_type() -> None:
    search = compile_fragment('(t:mountain or t:cave)')
    assert search({'type_line': 'Land — Cave'}) is True
    assert search({'type_line': 'Basic Land — Mountain'}) is True
    assert search({'type_line': 'Enchantment — Saga', 'name': 'The Cave of Two Lovers'}) is False


def test_lesson_bonus_checks_the_spell_type() -> None:
    lesson = compile_fragment('t:lesson')
    assert lesson({'type_line': 'Sorcery — Lesson', 'name': 'Earthbending Lesson'}) is True
    assert lesson({'type_line': 'Instant — Lesson', 'name': "Waterbender's Restoration"}) is True
    assert lesson({'type_line': 'Sorcery', 'name': 'Lesson Learned'}) is False


@pytest.mark.parametrize(
    'term',
    [
        '-kw:flyinng',
        'keyword:',
        '-keyword:shdaow',
        'kw:/fly/',
        'mv:oddd',
        'mv>=even',
        '-t:caev',
        '-type:leson',
        '!"',
        '-!""',
        '-!" "',
        '-!" A"',
        '-!"Front // Back"',
        '-!"Detention Sphere|RTR|155"',
        r'-!"Detention Sphere\"',
        '-!"A\x00B"',
        '!"Detention Sphere',
        '!"Detention Sphere"t:artifact',
        '!"A"!"B"',
        '!"A"(t:land)',
        '!"A" or --!"B"',
        '!"A" or "B"',
    ],
)
def test_unsupported_alternatives_still_reject_the_whole_fragment(term: str) -> None:
    with pytest.raises(ValueError):
        compile_fragment(f't:land or {term}')


@pytest.mark.parametrize('name', ['First strike', 'Double strike', 'Split second'])
def test_keyword_fragments_share_the_printed_property_spelling(name: str) -> None:
    """A multiword CR heading and its graph property identify the same keyword."""
    property_name = name.lower().replace(' ', '-')
    positive = compile_fragment(f'kw:{property_name}')
    negative = compile_fragment(f'-keyword:{property_name}')
    for spelling in (name, property_name):
        assert positive({'keywords': [spelling]}) is True
        assert negative({'keywords': [spelling]}) is False
    assert positive({'keywords': ['Flying']}) is False
    assert negative({'keywords': []}) is True
    assert negative({}) is None
    with pytest.raises(ValueError):
        compile_fragment(f'-kw:{property_name}x')
