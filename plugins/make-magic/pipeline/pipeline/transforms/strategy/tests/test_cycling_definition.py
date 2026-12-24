"""CR 702.29 through the same store, payment expansion and conditional graph as deck reads."""

import json

import pytest

from pipeline.transforms.strategy.instructions import Instruction, Instructions
from pipeline.transforms.strategy.tests.test_conditional_edges import card, end
from pipeline.transforms.strategy.tests.test_instructions import Author, action, read

DRAW = end('draw-a-card', 'player')
ACTIVATION = end('ability-activated', 'self', origin='hand')


def keyword(mana, **fields):
    return {'line': 1, 'keyword': {'name': 'cycling', 'mana': mana, **fields}}


def old_receipt(output, **cost):
    return action(output, kind='activated', targets=False, moves_library=True, cost=cost)


@pytest.mark.parametrize('reminder', ['', ' ({X}{1}{U}, Discard this card: Draw a card.)'])
def test_cycling_pays_once_with_only_the_cited_holder(tmp_path, reminder):
    holder = card('Holder', 'Land', 'Cycling {X}{1}{U}' + reminder)
    cards = [
        holder,
        card('Other', 'Creature'),
        holder,
        card('Payment', 'Enchantment', 'Whenever you discard a card, you gain 1 life.'),
        card('Result', 'Enchantment', 'Whenever you draw a card, you gain 1 life.'),
        card('Activation', 'Enchantment', 'Whenever you activate an ability, you gain 1 life.'),
    ]
    gain = end('lifegain', 'player')
    author = Author(
        Holder=[keyword('{X}{1}{U}')],
        Payment=[action(gain, trigger=end('discard', 'any', origin='hand'))],
        Result=[action(gain, trigger=DRAW)],
        Activation=[action(gain, trigger=end('ability-activated', 'any', origin='hand'))],
    )
    graph = read(tmp_path, cards, author)
    assert not graph.incomplete
    for position in (0, 2):
        paths = [p for p in graph.paths if p.source.position == position]
        assert sorted((p.event, p.position) for p in paths) == [
            ('ability-activated', position),
            ('discard', position),
            ('draw-a-card', None),
        ]
        assert {p.source.payment_id for p in paths} == {(position, 1)}
        for path in paths:
            source = path.source
            assert source.kind == 'activated' and source.keyword_rule == 'cycling'
            assert source.cost and source.cost.mana == '{X}{1}{U}' and source.cost.discard == 1
            if path.event != 'draw-a-card':
                assert (path.producer.subject, path.producer.origin) == ('self', 'hand')
            else:
                assert source.quantity == 1
    assert read(tmp_path, cards, author) == graph


@pytest.mark.parametrize(
    'text,land_type,eligible',
    [
        ('Basic landcycling {2}', 'basic land', ['Basic']),
        ('Swampcycling {2} (Search your library.)', 'swamp', ['Dual']),
        ('Islandcycling {2}', 'island', ['Basic', 'Dual']),
        ('Landcycling {2}', 'land', ['Basic', 'Desert', 'Dual', 'Other']),
        ('Desertcycling {2}', 'desert', ['Desert']),
        ('Mountaincycling {2}', 'mountain', ['Other']),
        ('Plainscycling {2}', 'plains', ['Other']),
        ('Forestcycling {2}', 'forest', []),
    ],
)
def test_typecycling_finds_only_matching_cards_in_library(tmp_path, text, land_type, eligible):
    cards = [
        card('Holder', 'Basic Land — Island Swamp', text),
        card('Basic', 'Basic Land — Island'),
        card('Dual', 'Land — Island Swamp'),
        card('Other', 'Land — Mountain Plains'),
        card('Desert', 'Land — Desert'),
        card('Listener', 'Enchantment', 'Whenever you search your library, you gain 1 life.'),
    ]
    search = end('search-library', 'any', origin='library')
    author = Author(
        Holder=[keyword('{2}', land_type=land_type)],
        Listener=[action(end('lifegain', 'player'), trigger=search)],
    )
    graph = read(tmp_path, cards, author)
    assert not graph.incomplete
    payment, result = [a for a in graph.abilities if a.position == 0]
    assert payment.payment_id == result.payment_id == (0, 1)
    assert payment.output and (payment.output.event, payment.output.subject, payment.output.origin) == (
        'discard',
        'self',
        'hand',
    )
    assert result.output and (result.output.event, result.output.destination) == ('search-library', 'hand')
    assert sorted(p.subject for p in graph.paths if p.source.position == 0) == eligible


@pytest.mark.parametrize(
    'text,receipt',
    [
        ('Cycling {2}', keyword('{1}')),
        ('Cycling {G}{1}', keyword('{1}{G}')),
        ('Cycling {T}', keyword('{T}')),
        ('Cycling {2}', keyword('{2}', value=2)),
        ('Cycling {2}', keyword('{2}', land_type='island')),
        ('Swampcycling {2}', keyword('{2}')),
        ('Swampcycling {2}', keyword('{2}', land_type='forest')),
        ('Wizardcycling {2}', keyword('{2}', land_type='wizard')),
        ('Other creatures have cycling {2}', keyword('{2}')),
        ('Flying (Cycling {2})', keyword('{2}')),
        ('Cycling {2} (Reminder.) Draw a card.', keyword('{2}')),
        ('Crew 2', {'line': 1, 'keyword': {'name': 'crew', 'value': 2, 'mana': '{2}'}}),
    ],
)
def test_cycling_requires_one_exact_printed_receipt(text, receipt):
    with pytest.raises(ValueError):
        Instruction.model_validate(receipt).expand(1, [text])


@pytest.mark.parametrize('text', ['Cycling {0}', 'Face | Swampcycling {B}', 'Basic landcycling {1}'])
def test_omission_remains_a_gap_without_inventing_effects(text):
    result = Instructions(instructions=[], unsupported=[], ignored=[1]).compile([text])
    assert result.unsupported == [1] and not result.ignored and not result.branches


@pytest.mark.parametrize(
    'text,output,discard,result',
    [
        ('Cycling {2}', DRAW, 1, 'draw-a-card'),
        ('Cycling {2} ({2}, Discard this card: Draw a card.)', DRAW, True, 'draw-a-card'),
        ('Basic landcycling {2}', ACTIVATION, True, 'search-library'),
        ('Swampcycling {2}', ACTIVATION, 1, 'search-library'),
    ],
)
def test_compatible_partial_receipt_preserves_gap_and_exact_payment(tmp_path, text, output, discard, result):
    receipt = old_receipt(output, mana='{2}', discard=discard)

    class Partial(Author):
        def synthesize(self, prompt):
            return json.dumps({'instructions': [receipt], 'unsupported': [1]})

    graph = read(tmp_path, [card('Holder', 'Creature', text)], Partial())
    assert graph.incomplete == (0,)
    payment, outcome = graph.abilities
    assert payment.output and (payment.output.subject, payment.output.origin) == ('self', 'hand')
    assert outcome.output and outcome.output.event == result
    assert payment.keyword_rule == outcome.keyword_rule == 'cycling'


@pytest.mark.parametrize(
    'text,receipt',
    [
        ('Cycling {2}', old_receipt(DRAW, mana='{1}', discard=1)),
        ('Cycling {2}', old_receipt(DRAW, mana='{2}', discard=2)),
        ('Cycling {2}', old_receipt(DRAW, mana='{2}', discard=1, tap=True)),
        ('Cycling {2}', old_receipt(DRAW, mana='{2}')),
        ('Cycling {2}', old_receipt({**DRAW, 'actor': 'opponent'}, mana='{2}', discard=1)),
        ('Swampcycling {2}', old_receipt(DRAW, mana='{2}', discard=1)),
    ],
)
def test_contradictory_receipt_cannot_support_the_printed_action(text, receipt):
    with pytest.raises(ValueError):
        Instruction.model_validate(receipt).expand(1, [text])


def test_generic_discard_never_acquires_keyword_or_self_constraint(tmp_path):
    receipt = old_receipt(DRAW, mana='{2}', discard=1)
    cards = [card('Holder', 'Artifact', '{2}, Discard a card: Draw a card.', keywords=['Cycling'])]
    graph = read(tmp_path, cards, Author(Holder=[receipt]))
    payment, draw = graph.abilities
    assert payment.output and payment.output.subject == 'deck'
    assert not payment.keyword_rule and not draw.keyword_rule


def test_compatible_receipt_cannot_double_as_an_independent_draw():
    receipt = old_receipt(DRAW, mana='{2}', discard=True)
    packet = Instructions.model_validate({'instructions': [receipt, action(DRAW)], 'unsupported': []})
    with pytest.raises(ValueError):
        packet.compile(['Cycling {2}'])


@pytest.mark.parametrize('receipt', [keyword('{2}'), old_receipt(DRAW, mana='{2}', discard=True)])
def test_created_token_cannot_pay_a_cycling_cost_from_hand(receipt):
    from pipeline.transforms.strategy.token_rules import TokenSpec

    with pytest.raises(ValueError):
        TokenSpec(lines=['Cycling {2}'], instructions=[receipt])


def test_unambiguous_draw_quantity_can_be_replayed_but_quantity_two_cannot():
    receipt = old_receipt(DRAW, mana='{2}', discard=True)
    receipt['effects'][0]['quantity'] = 1
    payment, result = Instruction.model_validate(receipt).expand(1, ['Cycling {2}'])
    assert payment.output and payment.output.subject == 'self' and result.quantity == 1
    receipt['effects'][0]['quantity'] = 2
    with pytest.raises(ValueError):
        Instruction.model_validate(receipt).expand(1, ['Cycling {2}'])
