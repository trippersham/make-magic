"""Select one face without changing the source used to validate the extraction."""

from copy import deepcopy

import pytest

from pipeline.transforms.strategy.card_extraction import card_input
from pipeline.transforms.strategy.fragments import compile_fragment
from pipeline.transforms.strategy.selected_face import select_face


def structured() -> dict:
    return {
        'oracle_id': 'card-id',
        'name': 'Dawn // Dusk',
        'type_line': 'Creature // Land',
        'cmc': 4,
        'colors': ['W'],
        'power': '3',
        'card_faces': [
            {'name': 'Dawn', 'type_line': 'Creature', 'oracle_text': 'Flying', 'colors': ['W'], 'power': '3'},
            {'name': 'Dusk', 'type_line': 'Land', 'oracle_text': 'This land enters tapped.\n\n{T}: Add {B}.'},
        ],
        'selected_face': 'Dusk',
    }


def flat() -> dict:
    return {
        'oracle_id': 'adventure-id',
        'name': 'Promise of Aclazotz // Foul Rebirth',
        'type_line': 'Enchantment // Sorcery — Adventure',
        'oracle_text': 'Populate.\n//\nSacrifice a non-Demon creature.\nCreate a token.',
        'cmc': 2,
        'mana_cost': '{1}{B} // {2}{B}',
        'selected_face': 'Foul Rebirth',
    }


def test_structured_face_keeps_record_positions_and_only_its_own_characteristics() -> None:
    card = structured()
    original = deepcopy(card)
    lines = card_input(card)['lines']
    result = select_face(card, lines)
    assert result is not None
    face, indices = result
    assert indices == {2, 3}
    assert face['name'] == 'Dusk' and face['oracle_id'] == 'card-id'
    assert face['oracle_text'] == 'This land enters tapped.\n\n{T}: Add {B}.'
    assert 'card_faces' not in face
    assert compile_fragment('t:land -t:creature')(face) is True
    for query in ('mv=4', 'pow=3', 'c:w'):
        assert compile_fragment(query)(face) is None
    assert card == original and lines == card_input(original)['lines']


def test_structured_face_can_have_characteristics_without_abilities() -> None:
    card = structured()
    card['selected_face'] = 'Dawn'
    card['card_faces'][0]['oracle_text'] = ''
    result = select_face(card, card_input(card)['lines'])
    assert result is not None
    face, indices = result
    assert indices == set()
    assert compile_fragment('t:creature c:w pow=3')(face) is True
    assert compile_fragment('mv=4')(face) is None


@pytest.mark.parametrize(
    ('name', 'type_line', 'text', 'indices'),
    [
        ('Promise of Aclazotz', 'Enchantment', 'Populate.', {1}),
        ('Foul Rebirth', 'Sorcery — Adventure', 'Sacrifice a non-Demon creature.\nCreate a token.', {3, 4}),
    ],
)
def test_flat_separator_belongs_to_neither_face(name: str, type_line: str, text: str, indices: set[int]) -> None:
    card = {**flat(), 'name': flat()['name'] + '|LCI|1', 'selected_face': name}
    result = select_face(card, card_input(card)['lines'])
    assert result is not None
    face, selected = result
    assert selected == indices
    assert face['oracle_id'] == 'adventure-id'
    assert face['name'] == name and face['type_line'] == type_line
    assert face['oracle_text'] == text
    assert 'card_faces' not in face
    assert face.get('cmc') is None and face.get('mana_cost') is None


@pytest.mark.parametrize('card', [structured(), flat()])
def test_selection_requires_an_explicit_exact_name_and_current_lines(card: dict) -> None:
    lines = card_input(card)['lines']
    assert select_face(card, [*lines[:-1], 'Stale line']) is None
    name = card.pop('selected_face')
    assert select_face(card, lines) is None
    for choice in (None, 1, '', name.lower(), name + ' ', card['name']):
        assert select_face({**card, 'selected_face': choice}, lines) is None


@pytest.mark.parametrize(
    'changes',
    [
        {'name': 'Foul Rebirth // Foul Rebirth'},
        {'name': 'Foul Rebirth'},
        {'type_line': 'Enchantment // '},
        {'type_line': 'Enchantment // Sorcery // Land'},
        {'oracle_text': 'Populate. // Create a token.'},
        {'oracle_text': 'Populate.\n//\nCreate a token.\n//\nFlying'},
        {'oracle_id': None},
        {'card_faces': [{}]},
    ],
)
def test_flat_selection_rejects_missing_or_ambiguous_evidence(changes: dict) -> None:
    card = {**flat(), **changes}
    assert select_face(card, card_input(card)['lines']) is None


def test_structured_selection_rejects_contradictions_and_duplicate_names() -> None:
    card = structured()
    lines = card_input(card)['lines']
    assert select_face({**card, 'name': 'Dusk // Dawn'}, lines) is None
    assert select_face({**card, 'type_line': 'Land // Creature'}, lines) is None
    card['card_faces'][0]['name'] = 'Dusk'
    card['name'] = 'Dusk // Dusk'
    assert select_face(card, card_input(card)['lines']) is None


@pytest.mark.parametrize('field', ['type_line', 'oracle_text'])
def test_missing_structured_evidence_cannot_use_the_combined_card(field: str) -> None:
    card = structured()
    del card['card_faces'][1][field]
    assert select_face(card, card_input(card)['lines']) is None


def test_only_explicit_face_mana_value_can_support_a_comparison() -> None:
    card = structured()
    card['card_faces'][1].update(oracle_id='face-id', card_faces=[], cmc=0)
    result = select_face(card, card_input(card)['lines'])
    assert result is not None
    face, _ = result
    assert compile_fragment('mv=0')(face) is True
    assert face['oracle_id'] == 'card-id'
    assert 'card_faces' not in face


@pytest.mark.parametrize('empty', [0, 1])
def test_bulk_projection_keeps_a_known_empty_face_separate_from_a_missing_one(empty):
    """A blank face owns zero lines. A missing text field cannot prove that."""
    from pipeline.sources.scryfall_bulk import _project

    source = structured()
    faces = source['card_faces']
    faces[empty]['oracle_text'] = ''
    flat = _project(source)
    lines = card_input(flat)['lines']
    assert lines.count('//') == 1
    for i, face in enumerate(faces):
        selected = select_face(dict(flat, selected_face=face['name']), lines)
        assert selected
        owner, positions = selected
        assert owner['name'] == face['name']
        assert bool(positions) is (i != empty)
        assert [lines[n - 1] for n in sorted(positions)] == [s for s in face['oracle_text'].splitlines() if s]

    del faces[empty]['oracle_text']
    missing = _project(source)
    assert not select_face(dict(missing, selected_face=faces[0]['name']), card_input(missing)['lines'])
