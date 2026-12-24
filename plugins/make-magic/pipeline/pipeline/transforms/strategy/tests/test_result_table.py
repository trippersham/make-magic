"""CR 706.3. The source row supplies the result guard on each effect of one action."""

import pytest

from pipeline.transforms.strategy.instructions import Instructions
from pipeline.transforms.strategy.result_table import roll_ranges
from pipeline.transforms.strategy.tests.test_instructions import Author, action, card, end, read

DRAW = end('draw-a-card', 'player')
GAIN = end('lifegain', 'player')


def test_one_activation_keeps_one_payment_and_each_printed_result_on_replay(tmp_path):
    text = (
        '{4}, Sacrifice this artifact: Roll a d20.\n'
        '1 | You lose 1 life.\n'
        '2—9 | Create two Treasure tokens.\n'
        '10—19 | You gain 2 life and draw a card.\n'
        '20 | Scry 3.'
    )
    cards = [
        card('Source', 'Artifact', text),
        card('Listener', 'Enchantment', 'Whenever you draw a card, you gain 1 life.'),
    ]
    pay = {'mana': '{4}', 'sacrifice_self': True}
    effects = [
        {'line': 2, 'output': end('life-loss-drain', 'player')},
        {
            'line': 3,
            'rule': 'treasure',
            'quantity': 2,
            'output': end('token-created', 'created', token_type='Artifact — Treasure'),
        },
        {'line': 4, 'output': GAIN},
        {'line': 4, 'output': DRAW},
        {'line': 5, 'output': end('scry', 'player')},
    ]
    author = Author(
        Source=[{'line': 1, 'kind': 'activated', 'cost': pay, 'effects': effects}],
        Listener=[action(GAIN, trigger=DRAW)],
    )
    graph = read(tmp_path, cards, author)
    assert not graph.incomplete
    printed = [a for a in graph.abilities if a.position == 0 and not a.holder]
    assert [(a.line, a.ability_line, a.roll_range, a.output.event) for a in printed if a.output] == [
        (1, None, None, 'permanent-sacrificed'),
        (2, 1, (1, 1), 'life-loss-drain'),
        (3, 1, (2, 9), 'token-created'),
        (4, 1, (10, 19), 'lifegain'),
        (4, 1, (10, 19), 'draw-a-card'),
        (5, 1, (20, 20), 'scry'),
    ]
    assert all(a.mode is None and a.payment_id == (0, 1) and a.cost and a.cost.sacrifice_self for a in printed)
    assert len({a.source_id for a in printed}) == 1
    assert graph.action_branches(printed[0]) == tuple(printed)
    (path,) = [p for p in graph.paths if p.target.position == 1]
    assert path.source.roll_range == (10, 19) and path.source.evidence == text.splitlines()[3]
    assert read(tmp_path, cards, author) == graph and author.calls == 2


def test_trigger_and_header_effect_do_not_require_a_particular_result(tmp_path):
    text = (
        'Whenever this creature attacks, scry 1, then roll a d20 and add 2.\n'
        '1—14 | You gain 1 life.\n'
        '15+ | Draw a card.'
    )
    effects = [{'output': end('scry', 'player')}, {'line': 2, 'output': GAIN}, {'line': 3, 'output': DRAW}]
    trigger = end('creature-attacks', 'self')
    author = Author(Source=[{'line': 1, 'kind': 'triggered', 'trigger': trigger, 'effects': effects}])
    graph = read(tmp_path, [card('Source', 'Creature', text)], author)
    assert not graph.incomplete
    header, gain, draw = graph.abilities
    assert graph.action_branches(header) == (header, gain, draw)
    assert header.source_id == gain.source_id == draw.source_id
    assert header.trigger and header.trigger == gain.trigger == draw.trigger
    assert (header.roll_range, gain.roll_range, draw.roll_range) == (None, (1, 14), (15, None))


def test_spell_rows_keep_their_original_numbers_on_the_selected_face(tmp_path):
    faces = [
        {'name': 'Front', 'type_line': 'Instant', 'oracle_text': 'Draw a card.'},
        {'name': 'Back', 'type_line': 'Sorcery', 'oracle_text': 'Roll a d6.\n1—5 | You gain 1 life.\n6 | Draw a card.'},
    ]
    source = card('Front // Back', 'Instant // Sorcery', card_faces=faces)
    effects = [{'line': 3, 'output': GAIN}, {'line': 4, 'output': DRAW}]
    back = {'line': 2, 'kind': 'spell', 'effects': effects}
    author = Author(**{source['name']: [action(DRAW, kind='spell'), back]})
    graph = read(tmp_path, [{**source, 'selected_face': 'Back'}], author)
    assert [(a.line, a.ability_line, a.roll_range) for a in graph.abilities] == [(3, 2, (1, 5)), (4, 2, (6, 6))]
    (front,) = read(tmp_path, [{**source, 'selected_face': 'Front'}], author).abilities
    assert front.line == 1 and front.roll_range is None and author.calls == 1


@pytest.mark.parametrize(
    'header,row,effect',
    [
        ('Scry 1.', 'Draw a card.', {}),
        ('Roll a d20.', 'Draw a card.', {'conditions': ['Roll 1—20']}),
        ('Roll a d20.', '1—20 | Draw a card.', {'mode': 'draw'}),
        ('Roll a d20.', '1—20 | Draw a card.', {'roll_range': [1, 20]}),
    ],
)
def test_effect_cannot_invent_a_guard_or_turn_a_roll_into_a_choice(header, row, effect):
    claim = {'line': 1, 'kind': 'spell', 'effects': [{'line': 2, 'output': DRAW, **effect}]}
    with pytest.raises(ValueError):
        Instructions.model_validate({'instructions': [claim], 'unsupported': []}).compile([header, row])


def test_fabricated_mode_cannot_link_an_unrelated_line_after_a_roll(tmp_path):
    source = card('Source', 'Sorcery', 'Roll a d6.\nDraw a card.')
    claim = {'line': 1, 'kind': 'spell', 'effects': [{'line': 2, 'mode': 'draw', 'output': DRAW}]}
    with pytest.raises(ValueError):
        read(tmp_path, [source], Author(Source=[claim]))


def test_result_row_cannot_bypass_the_tap_payment_on_its_header(tmp_path):
    source = card('Source', 'Artifact', '{T}: Roll a d6.\n1—6 | Draw a card.')
    claim = {'line': 1, 'effects': [{'line': 2, 'output': DRAW}]}
    paid = {**claim, 'kind': 'activated', 'cost': {'tap': True}}
    tap, draw = read(tmp_path / 'paid', [source], Author(Source=[paid])).abilities
    assert tap.output and tap.output.event == 'became-tapped' and tap.roll_range is None
    assert draw.roll_range == (1, 6) and draw.payment_id == tap.payment_id == (0, 1)
    with pytest.raises(ValueError):
        read(tmp_path / 'missing', [source], Author(Source=[claim]))


def test_row_cannot_supply_an_unguarded_instruction():
    claim = action(DRAW, line=2, kind='spell')
    with pytest.raises(ValueError):
        Instructions.model_validate({'instructions': [claim], 'unsupported': [1]}).compile(
            ['Roll a d6.', '1—6 | Draw a card.']
        )


def test_another_spell_cannot_claim_a_result_as_a_mode():
    lines = ['Choose one —', 'Roll a d6.', '1—6 | Draw a card.']
    claim = {'line': 1, 'kind': 'spell', 'effects': [{'line': 3, 'mode': 'draw', 'output': DRAW}]}
    with pytest.raises(ValueError):
        Instructions.model_validate({'instructions': [claim], 'unsupported': [2]}).compile(lines)


def test_an_unsupported_roll_header_withholds_its_rows():
    lines = ['Roll a d6.', '1—6 | Draw a card.']
    claim = {'line': 1, 'kind': 'spell', 'effects': [{'line': 2, 'output': DRAW}]}
    result = Instructions.model_validate({'instructions': [claim], 'unsupported': [1]}).compile(lines)
    assert result.branches[0].roll_range == (1, 6)
    assert not result.supported_branches(lines, independent_effects=True)


def test_result_after_a_modifier_can_exceed_the_natural_roll():
    lines = ['Draw a card.', 'Roll a d20 and add 2.', '1\u201314 | Scry 1.', '15+ | Draw a card.']
    assert roll_ranges(lines, 2) == {3: (1, 14), 4: (15, None)}


def test_gaps_are_possible_but_the_die_must_be_unambiguous():
    rows = ['2 | Scry 1.', '4—5 | Draw a card.']
    assert roll_ranges(['Roll a d6.', *rows], 1) == {2: (2, 2), 3: (4, 5)}
    assert roll_ranges(['Roll a d6, then roll a d20.', *rows], 1) == {}


def test_only_consecutive_rows_on_the_header_face_belong_to_the_table():
    lines = [
        'Front | Whenever this creature attacks, roll a d6.',
        'Front | 1—4 | Draw a card.',
        'Front | 5 | Scry 1.',
        'Back | 6 | You gain 1 life.',
    ]
    assert roll_ranges(lines, 1) == {2: (1, 4), 3: (5, 5)}


@pytest.mark.parametrize('boundary', ['//', 'Roll a d6.', 'Scry 1.', 'Front | 3—4 | Scry 1.'])
def test_another_ability_or_face_ends_the_table(boundary):
    lines = ['Roll a d6.', '1—2 | You gain 1 life.', boundary, '5—6 | Draw a card.']
    assert roll_ranges(lines, 1) == {2: (1, 2)}


@pytest.mark.parametrize('header', ['Scry 1.', 'Choose one —', 'A d6.', 'Roll a d0.', 'Reroll a d6.', 'Roll a d6x.'])
def test_ordinary_lines_and_invalid_dice_cannot_support_rows(header):
    assert roll_ranges([header, '1—6 | Draw a card.'], 1) == {}


@pytest.mark.parametrize('guard', ['0', '4—3', '7', '3—7', '1+', '2—3', '3—', '3—4+', '• 3', ''])
def test_bad_or_overlapping_ranges_cannot_support_a_result(guard):
    lines = ['Roll a d6.', '1—2 | Scry 1.', f'{guard} | Draw a card.']
    assert roll_ranges(lines, 1) == {}


def test_open_result_cannot_have_a_later_sibling():
    assert roll_ranges(['Roll a d20.', '15+ | Scry 1.', '20 | Draw a card.'], 1) == {}


def test_no_effect_or_no_source_cannot_establish_a_table():
    assert roll_ranges(['Roll a d6.', '3 | '], 1) == {}
    assert roll_ranges(['Roll a d6.', '3 | Scry 1.'], 0) == {}
    assert roll_ranges([], 1) == {}
