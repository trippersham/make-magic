"""Check the consequences on each supplied Oracle line, including archived author omissions."""

import pytest

from pipeline.transforms.strategy.branch_coverage import check_coverage
from pipeline.transforms.strategy.card_rules import Branch, Endpoint, Extraction

GRANT = (
    "Lands you control and land cards you own that aren't on the battlefield "
    'are Deserts in addition to their other types.'
)
RUMOR = (
    'Alliance — Whenever another creature you control enters, scry 1. '
    'If this is the second time this ability has resolved this turn, draw a card instead.'
)
ASSAULT = (
    '{3}{R}{R}: Untap all creatures you control. After this main phase, there is an additional combat phase '
    'followed by an additional main phase. Activate only as a sorcery.'
)
SNAKE = (
    'Whenever an opponent draws a card except the first one they draw in each of their draw steps, '
    'create a 1/1 green Snake creature token.'
)
SCALES = (
    'If one or more +1/+1 counters would be put on a creature you control, '
    'that many plus one +1/+1 counters are put on it instead.'
)


def event(name, subject='player', actor='you', **kwargs):
    return Endpoint.model_validate(dict(event=name, subject=subject, actor=actor, fragment='', **kwargs))


def branch(output, trigger=None, line=1, **kwargs):
    return Branch(line=line, branch=output.event if output else 'listener', trigger=trigger, output=output, **kwargs)


ENTRY = event('creature-enters-battlefield', 'other')
THEIR_DRAW = event('draw-a-card', actor='opponent')
DRAW = event('draw-a-card')
TOKEN = event('token-created', 'created', token_type='Creature — Snake')
COUNTER = event('counter-placed', 'self')


@pytest.mark.parametrize(
    ('text', 'retained', 'missing'),
    [
        (RUMOR, branch(DRAW, ENTRY), branch(event('scry'), ENTRY)),
        (RUMOR, branch(event('scry'), ENTRY), branch(DRAW, ENTRY)),
        (ASSAULT, branch(event('untap', 'deck')), branch(event('extra-combat'))),
        (SNAKE, branch(None, THEIR_DRAW), branch(TOKEN, THEIR_DRAW)),
        ('Scry 2, then draw a card.', branch(event('scry')), branch(DRAW)),
        (
            'Exile the top card of your library. You may play it this turn.',
            branch(event('spell-cast', 'deck', origin='exile')),
            branch(event('card-exiled', 'deck')),
        ),
        ('Whenever you draw a card, draw a card.', branch(None, DRAW), branch(DRAW, DRAW)),
    ],
)
def test_missing_output_keeps_supported_sibling_and_complete_replay(text, retained, missing):
    data = {'lines': [text]}
    original = Extraction(branches=[retained], unsupported=[])
    partial = check_coverage(data, original)
    assert partial == Extraction(branches=[retained], unsupported=[1])
    assert original.unsupported == []
    assert check_coverage(data, partial) == partial
    complete = Extraction(branches=[retained, missing], unsupported=[])
    assert check_coverage(data, complete) == complete


def test_ignored_grant_moves_to_partial_without_borrowing_other_lines():
    data = {'lines': ['Reach', GRANT, 'Draw a card.', 'Draw a card.']}
    draw = branch(DRAW, line=4)
    raw = Extraction(branches=[draw], unsupported=[], ignored=[1, 2, 3])
    reviewed = check_coverage(data, raw)
    assert reviewed == Extraction(branches=[draw], unsupported=[2, 3], ignored=[1])
    reviewed.validate_source(data['lines'], {'draw-a-card'})


def test_conditional_grant_covers_the_source():
    grant = Endpoint(event='type-granted', subject='deck', actor='you', fragment='t:land', granted_type='Desert')
    result = Extraction(branches=[branch(grant, conditions=['While the source is in play.'])], unsupported=[])
    assert check_coverage({'lines': [GRANT]}, result) == result


def test_replacement_requires_a_modifier_or_explicit_gap():
    data = {'lines': [SCALES]}
    raw = Extraction(branches=[branch(None, COUNTER)], unsupported=[])
    assert check_coverage(data, raw).unsupported == [1]
    modifier = branch(event('counter-modified', 'deck'), event('counter-placed', 'any'), relation='modify')
    complete = Extraction(branches=[modifier], unsupported=[])
    assert check_coverage(data, complete) == complete


def test_unexpressed_replacement_is_partial_even_if_ignored():
    text = 'If you would lose unspent mana, that mana becomes red instead.'
    raw = Extraction(branches=[], unsupported=[], ignored=[1])
    assert check_coverage({'lines': [text]}, raw) == Extraction(branches=[], unsupported=[1])


def test_swapped_consequences_cannot_feed_other_cards():
    token = 'create a tapped Vibranium token. (It is an artifact.)'
    counter = 'put two +1/+1 counters on this creature.'
    first = 'Whenever this creature enters or attacks, '
    second = 'Whenever you cast an artifact spell with mana value 4 or greater, '
    vibranium = event('token-created', 'created', token_type='Artifact — Vibranium')
    answer = Extraction(
        branches=[
            branch(COUNTER, event('creature-enters-battlefield', 'self')),
            branch(vibranium, event('spell-cast', 'any'), 2),
            branch(DRAW, line=3),
        ],
        unsupported=[],
    )
    original = {'lines': [first + token, second + counter, 'Draw a card.']}
    assert check_coverage(original, answer) == Extraction(branches=[branch(DRAW, line=3)], unsupported=[1, 2])
    reversed_text = {'lines': [first + counter, second + token, 'Draw a card.']}
    assert check_coverage(reversed_text, answer) == answer


def test_triggers_reminder_text_and_distinct_effects_do_not_create_gaps():
    lines = [
        'Whenever you draw a card, you gain 1 life.',
        'Whenever you scry, draw a card.',
        'Whenever you create a token, draw a card.',
        'Whenever a counter is put on this creature, draw a card.',
        'At the beginning of your draw step, you gain 1 life.',
        'Flying (Whenever you draw a card, create a token.)',
        'Counter target spell.',
        'Whenever you cast a spell, create a Snake token and put a +1/+1 counter on this creature.',
    ]
    branches = [
        branch(event('lifegain'), DRAW),
        branch(DRAW, event('scry'), 2),
        branch(DRAW, event('token-created', 'any'), 3),
        branch(DRAW, COUNTER, 4),
        branch(event('lifegain'), line=5),
        branch(TOKEN, line=8),
        branch(COUNTER, line=8),
    ]
    result = Extraction(branches=branches, unsupported=[], ignored=[6, 7])
    assert check_coverage({'lines': lines}, result) == result


@pytest.mark.parametrize('ignored', [[], [1]])
def test_review_cannot_repair_invalid_source_accounting(ignored):
    result = Extraction(branches=[branch(DRAW)] if ignored else [], unsupported=[], ignored=ignored)
    data = {'lines': [RUMOR]}
    with pytest.raises(ValueError, match=r'unaccounted|ignored'):
        check_coverage(data, result).validate_source(data['lines'], {'draw-a-card'})


@pytest.mark.parametrize(
    'text',
    [
        'Creatures you control are every creature type.',
        'Whenever another card is put into a graveyard from anywhere, exile that card.',
        'Whenever you discard a card, exile it.',
    ],
)
def test_ignored_effect_families_need_evidence(text):
    result = Extraction(branches=[], ignored=[1], unsupported=[])
    assert check_coverage({'lines': [text]}, result) == Extraction(branches=[], unsupported=[1])


def test_mixed_outcome_keeps_token_after_counter():
    text = 'Whenever this attacks, put a +1/+1 counter on it and create a Snake token.'
    result = Extraction(branches=[branch(COUNTER), branch(TOKEN)], unsupported=[])
    assert check_coverage({'lines': [text]}, result) == result


@pytest.mark.parametrize(
    'text',
    [
        "Put target creature with a flying counter on it on top of its owner's library.",
        'You may cast that card from exile this turn.',
        'You may look at the next card you draw each turn.',
    ],
)
def test_references_are_not_direct_instructions(text):
    result = Extraction(branches=[], ignored=[1], unsupported=[])
    assert check_coverage({'lines': [text]}, result) == result


def test_replacement_does_not_cover_a_second_instruction():
    modifier = branch(event('counter-modified', 'deck'), event('counter-placed', 'any'), relation='modify')
    raw = Extraction(branches=[modifier], unsupported=[])
    assert check_coverage({'lines': [SCALES + ' Draw a card.']}, raw).unsupported == [1]
