"""A contingent result and its payment Events require the same complete receipt."""

import pytest

from pipeline.transforms.strategy.ability_compiler import compile_abilities
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    CREATURE,
    DRAW,
    RESULT,
    SLOT,
    SPELL,
    TRIGGER,
    graph,
    packet,
    ref,
    watcher,
)
from pipeline.transforms.strategy.tests.test_conditional_edges import card
from pipeline.transforms.strategy.tests.test_response_contract import CHANGE
from pipeline.transforms.strategy.token_rules import Cost

GAIN = dict(RESULT, event='lifegain', subject=ref('you'), quantity=3)
PAID = dict(GAIN, payment='fee')
PRICE = Cost(mana='{1}{B}', sacrifice='', sacrifice_token=True)
TEXT = (
    'At the beginning of your end step, draw a card. You may pay {1}{B} and sacrifice a token. If you do, gain 3 life.'
)


def fee(cost=PRICE, **changes):
    return {'id': 'fee', 'line': 1, 'cost': cost.model_dump(), 'optional': True, 'sacrifice_guards': [], **changes}


def scheduled(*effects, payments):
    return packet(
        dict(TRIGGER, triggers=[{'step': 'end-step', 'player': 'you'}], payments=payments, effects=list(effects))
    )


def test_payment_event_and_result_share_exact_price_and_action():
    doc = scheduled(DRAW, PAID, payments=[fee()])
    result = graph((card('Host', 'Enchantment', TEXT), doc), watcher('lifegain', subject='player'))
    assert not result.incomplete
    free, payment, gain = [a for a in result.abilities if a.position == 0]
    assert free.output and free.output.event == 'draw-a-card' and not free.cost and not free.payment_id
    assert payment.output and payment.output.event == 'permanent-sacrificed' and payment.output.token is True
    assert free.action_id == payment.action_id == gain.action_id
    assert payment.payment_id and payment.payment_id == gain.payment_id
    assert payment.cost == gain.cost == PRICE
    assert [p.source for p in result.paths if p.target.position == 1] == [gain]


@pytest.mark.parametrize(
    'prices, result',
    [
        ([fee(Cost(life=3))], PAID),
        ([fee(Cost(mana='{1}{B}'))], PAID),
        ([fee(Cost(sacrifice='', sacrifice_token=True))], PAID),
        ([fee(Cost(mana='{1}', sacrifice='', sacrifice_token=True))], PAID),
        ([fee(PRICE.model_copy(update={'life': 1}))], PAID),
        ([fee(PRICE.model_copy(update={'sacrifice_token': None}))], PAID),
        ([fee(PRICE.model_copy(update={'sacrifice_token': False}))], PAID),
        ([fee(PRICE.model_copy(update={'sacrifice': 't:creature'}))], PAID),
        ([fee(PRICE.model_copy(update={'sacrifice_count': 2}))], PAID),
        ([fee(optional=False)], PAID),
        ([fee(), fee()], PAID),
        ([fee(line=2)], PAID),
        ([fee()], GAIN),
        ([], GAIN),
        ([], PAID),
    ],
)
def test_bad_payment_withholds_both_events_but_keeps_the_independent_draw(prices, result):
    raw = compile_abilities(scheduled(DRAW, result, payments=prices), [TEXT], source_name='Host')
    assert raw.diagnostics
    (draw,) = raw.compile().branches
    assert draw.output and draw.output.event == 'draw-a-card' and not draw.payment and not draw.cost


def test_an_unlinked_sibling_cannot_ride_another_results_payment():
    text = 'You may discard two cards. If you do, draw a card and gain 3 life.'
    price = fee(Cost(discard=2))
    for linked in (True, False):
        doc = packet(dict(SPELL, payments=[price], effects=[dict(DRAW, payment='fee'), PAID if linked else GAIN]))
        raw = compile_abilities(doc, [text], source_name='Study')
        assert bool(raw.diagnostics) is not linked
        effects = raw.compile().branches
        expected = ['discard', 'draw-a-card'] + (['lifegain'] if linked else [])
        assert [b.output.event for b in effects if b.output] == expected
        assert all(b.payment == 1 and b.cost == Cost(discard=2) for b in effects)


def test_swapping_the_price_onto_the_unconditional_result_is_not_a_repair():
    doc = scheduled(dict(DRAW, payment='fee'), GAIN, payments=[fee()])
    raw = compile_abilities(doc, [TEXT], source_name='Host')
    assert raw.diagnostics and not raw.compile().branches


@pytest.mark.parametrize(
    'command,cost,optional',
    [
        ('Pay 2 life', Cost(life=2), False),
        ('You may pay {X}', Cost(mana='{X}'), True),
        ('You may discard a card', Cost(discard=1), True),
        ('You may pay {G} and discard two cards', Cost(mana='{G}', discard=2), True),
        ('You may pay {U} and pay 1 life', Cost(mana='{U}', life=1), True),
        ('Sacrifice a non-Spirit creature', Cost(sacrifice='t:creature -t:spirit'), False),
        ('You may sacrifice an artifact token', Cost(sacrifice='t:artifact', sacrifice_token=True), True),
    ],
)
def test_full_optional_and_required_costs(command, cost, optional):
    text = command + '. When you do, draw a card.'
    doc = packet(dict(SPELL, payments=[fee(cost, optional=optional)], effects=[dict(DRAW, payment='fee')]))
    raw = compile_abilities(doc, [text], source_name='Study')
    assert not raw.diagnostics
    branches = raw.compile().branches
    assert branches and all(b.payment == 1 and b.cost == cost for b in branches)
    assert branches[-1].output and branches[-1].output.event == 'draw-a-card'


@pytest.mark.parametrize(
    'command,cost',
    [
        ('discard two cards', Cost(discard=1)),
        ('discard a creature card', Cost(discard=1)),
        ('pay 2 life', Cost(life=1)),
        ('sacrifice an artifact', Cost(sacrifice='t:creature')),
        ('sacrifice a non-Spirit creature', Cost(sacrifice='t:creature')),
        ('pay {G} or pay 2 life', Cost(mana='{G}')),
    ],
)
def test_resource_choice_or_restriction_cannot_be_erased(command, cost):
    text = f'You may {command}. If you do, draw a card.'
    doc = packet(dict(SPELL, payments=[fee(cost)], effects=[dict(DRAW, payment='fee')]))
    raw = compile_abilities(doc, [text], source_name='Study')
    assert raw.diagnostics and not raw.compile().branches


def test_optional_cast_does_not_turn_a_missing_reference_into_an_extra_draw():
    lines = [
        'As an additional cost to cast this spell, you may pay 2 life.',
        'Draw a card. If you paid the additional cost, draw two cards.',
    ]
    for link in ('fee', None):
        spell = dict(SPELL, line=2, additional=fee(Cost(life=2)), effects=[DRAW, dict(DRAW, quantity=2, payment=link)])
        raw = compile_abilities(packet(spell), lines, source_name='Study')
        assert bool(raw.diagnostics) == (link is None)
        draws = [(b.quantity, b.cost) for b in raw.compile().branches if b.output and b.output.event == 'draw-a-card']
        assert draws == ([(1, None), (2, Cost(life=2))] if link else [(1, None)])


@pytest.mark.parametrize(
    'minimum,maximum,text,single',
    [
        (1, 1, 'target creature', True),
        (2, 2, 'two target creatures', False),
        (0, 1, 'up to one target creature', None),
        (1, 2, 'one or two target creatures', None),
    ],
)
def test_only_a_fixed_target_count_can_answer_a_single_target_gate(minimum, maximum, text, single):
    slot = dict(CREATURE, minimum=minimum, maximum=maximum)
    hit = dict(RESULT, event='damage-dealt', source=ref('self'), recipient=ref('body'), amount=1)
    bolt = packet(dict(SPELL, targets=[slot], effects=[hit]))
    options = {'controller': 'either', 'guards': [], 'fragment': ''}
    action = dict(SLOT, id='chosen', one_of=[dict(options, kind='spell', zone='stack'), dict(options, kind='ability')])
    rule = {
        'operation': 'change',
        'kind': 'either',
        'clause': CHANGE,
        'single_only': True,
        'protects_you': False,
        'controlled': None,
    }
    change = dict(RESULT, action=ref('chosen'), replacement=None, response=rule)
    deck = graph(
        (card('Bolt', 'Instant', f'Bolt deals 1 damage to {text}.'), bolt),
        (card('Change', 'Instant', CHANGE), packet(dict(SPELL, targets=[action], effects=[change]))),
        (card('Cat', 'Creature'), packet()),
        (card('Dog', 'Creature'), packet()),
    )
    (selected,) = [a for a in deck.abilities if a.output and a.output.event == 'became-target']
    (response,) = [a for a in deck.abilities if a.response]
    verdict = deck.response(response, selected, target=2, replacement=3)
    assert selected.single_target is single and verdict.selected is single and verdict.possible is single


def test_one_printed_payment_cannot_be_duplicated_under_two_names():
    text = 'You may pay 2 life. If you do, draw a card and gain 3 life.'
    prices = [fee(Cost(life=2), id=key) for key in ('first', 'fee')]
    doc = packet(dict(SPELL, payments=prices, effects=[dict(DRAW, payment='first'), PAID]))
    raw = compile_abilities(doc, [text], source_name='Study')
    assert raw.diagnostics and not raw.compile().branches


def test_unverified_required_payment_never_defaults_to_an_independent_action():
    doc = packet(dict(SPELL, payments=[fee(Cost(life=2), optional=False)], effects=[DRAW]))
    raw = compile_abilities(doc, ['Pay 2 life, then draw a card.'], source_name='Study')
    assert raw.diagnostics and not raw.compile().branches


def test_contingent_pair_needs_two_distinct_sacrifices():
    text = 'You may sacrifice two artifacts. If you do, draw a card.'
    price = fee(Cost(sacrifice_count=2, sacrifice='t:artifact'))
    doc = packet(dict(SPELL, payments=[price], effects=[dict(DRAW, payment='fee')]))
    raw = compile_abilities(doc, [text], source_name='Study')
    assert not raw.diagnostics
    paid, draw = raw.compile().branches
    assert paid.cost == draw.cost and paid.payment == draw.payment and paid.output
    (other,) = paid.output.guards
    assert (
        other.fragment == 't:artifact'
        and other.condition == 'event.object != event.second && event.second_controller == "you"'
    )


def test_partial_optional_payment_cannot_swallow_a_separate_unconditional_command():
    text = 'You may discard a card. If you do, gain 3 life. Draw a card.'
    doc = packet(dict(SPELL, payments=[fee(Cost(discard=2))], effects=[PAID, DRAW]))
    raw = compile_abilities(doc, [text], source_name='Study')
    assert raw.diagnostics
    (draw,) = raw.compile().branches
    assert not draw.cost and draw.output and draw.output.event == 'draw-a-card'


@pytest.mark.parametrize(
    'source',
    [
        'Draw a card. (You may pay {R}. If you do, draw a card.)',
        'Target creature gains "You may pay {R}. If you do, draw a card."',
        'You may pay {R}. If you do, gain 3 life. You may pay {U}. If you do, draw a card.',
    ],
)
def test_no_borrowed_or_ambiguous_offer(source):
    doc = packet(dict(SPELL, payments=[fee(Cost(mana='{R}'))], effects=[dict(DRAW, payment='fee')]))
    raw = compile_abilities(doc, [source], source_name='Study')
    assert raw.diagnostics and not raw.compile().branches


def test_second_offer_does_not_turn_its_result_into_an_independent_command():
    text = 'You may pay {R}. If you do, gain 3 life. You may pay {U}. If you do, draw a card.'
    doc = packet(dict(SPELL, payments=[fee(Cost(mana='{R}'))], effects=[PAID, DRAW]))
    raw = compile_abilities(doc, [text], source_name='Study')
    assert raw.diagnostics and not raw.compile().branches


def test_a_contingent_result_cannot_borrow_a_payment_from_a_different_line():
    lines = ['You may pay 2 life. If you do, gain 3 life.', 'Draw a card.']
    doc = packet(dict(SPELL, payments=[fee(Cost(life=2))], effects=[dict(DRAW, payment='fee', line=2)]))
    raw = compile_abilities(doc, lines, source_name='Study')
    assert raw.diagnostics and not raw.compile().branches


def test_repeated_draw_can_be_both_independent_and_paid():
    text = 'Draw a card. You may pay {1}. If you do, draw a card.'
    for mana in ('{1}', '{2}'):
        doc = packet(dict(SPELL, payments=[fee(Cost(mana=mana))], effects=[DRAW, dict(DRAW, payment='fee')]))
        raw = compile_abilities(doc, [text], source_name='Study')
        assert bool(raw.diagnostics) == (mana == '{2}')
        draws = [b.cost for b in raw.compile().branches if b.output and b.output.event == 'draw-a-card']
        assert draws == ([None, Cost(mana='{1}')] if mana == '{1}' else [None])
