"""Read a single cast through author validation, the card store and Event expansion."""

import json

import pytest

from pipeline.transforms.strategy.card_extraction import replay_card_edges
from pipeline.transforms.strategy.tests.test_conditional_edges import card, end
from pipeline.transforms.strategy.tests.test_instructions import Author, action

SACRIFICE = 'As an additional cost to cast this spell, sacrifice a land.'
HARROW = (
    SACRIFICE + '\nSearch your library for up to two basic land cards, put them onto the battlefield, then shuffle.'
)
SCORE = (
    'As an additional cost to cast this spell, discard a card.\n'
    "Draw two cards and create two Treasure tokens. (They're artifacts with "
    '"{T}, Sacrifice this token: Add one mana of any color.")'
)
DRAW = end('draw-a-card', 'player')
LAND = end('land-enters-battlefield', 'deck', 't:basic t:land', origin='library')
TREASURE = end('token-created', 'created', token_type='Artifact — Treasure')


def read_cast(path, text, *instructions, name='Spell', base='{1}', unsupported=(), ignored=(), type_line='Instant'):
    """Get the validated branches after a warm read. The reader gets one response."""

    class Receipt(Author):
        def synthesize(self, prompt):
            packet = json.loads(super().synthesize(prompt))
            return json.dumps({**packet, 'unsupported': unsupported, 'ignored': ignored})

    source = card(name, type_line, text, mana_cost=base)
    author = Receipt(**{name: list(instructions)})

    def load():
        return replay_card_edges([source], backend=author, model_id='fixed', store_dir=path)[name].extraction

    first = load()
    result = load()
    assert result == first and author.calls == 1
    return result


def cast(cost, *effects, **fields):
    return {'line': 1, 'kind': 'spell', 'casting': 'additional', 'cost': cost, 'effects': list(effects), **fields}


def test_harrow_payment_and_resolution_keep_independent_sources(tmp_path):
    land = {'line': 2, 'output': LAND, 'conditions': ['Up to two basic lands found.']}
    result = read_cast(tmp_path, HARROW, cast({'sacrifice': 't:land'}, land), name='Harrow', base='{2}{G}')
    pay, effect = result.branches
    assert not result.unsupported
    assert pay.output and pay.output.event == 'permanent-sacrificed' and pay.output.fragment == 't:land'
    assert not pay.conditions and effect.conditions == land['conditions']
    assert (pay.line, effect.ability_line, effect.line) == (1, 1, 2)
    assert pay.mode is effect.mode is None and pay.payment == effect.payment == 1
    assert pay.casting == effect.casting and pay.casting and pay.casting.kind == 'additional'
    receipt = pay.casting.select('{2}{G}')
    assert receipt.total_mana == 3 and receipt.additional == (effect.cost,)
    with pytest.raises(ValueError):
        pay.casting.select('{2}{G}', ['bogus'])


def test_big_score_discards_once_for_both_results(tmp_path):
    draw = {'line': 2, 'output': DRAW, 'quantity': 2}
    make = {'line': 2, 'output': TREASURE, 'quantity': 2, 'rule': 'treasure'}
    result = read_cast(tmp_path, SCORE, cast({'discard': True}, draw, make), name='Big Score', base='{3}{R}')
    assert not result.unsupported
    assert [(b.line, b.output.event, b.quantity) for b in result.branches if b.output] == [
        (1, 'discard', None),
        (2, 'draw-a-card', 2),
        (2, 'token-created', 2),
    ]
    assert all(b.payment == 1 and b.cost and b.cost.discard and not b.mode for b in result.branches)
    assert all(b.casting and b.casting.line == 1 for b in result.branches)


def test_one_cost_cannot_be_split_into_apparently_complete_spells(tmp_path):
    payment = action(None, kind='spell', cost={'sacrifice': 't:land'})
    with pytest.raises(ValueError):
        read_cast(tmp_path, HARROW, payment, action(LAND, line=2, kind='spell'))


SPREE = 'Spree (Choose one or more additional costs.)'
DANCE = (
    SPREE + '\n+ {1} — Search your library for a basic land card or a Desert card, '
    'put it onto the battlefield, then shuffle.\n'
    '+ {3} — Create an X/X green Elemental creature token, where X is the number of lands you control.'
)
RAID = (
    SPREE + '\n+ {1} — Destroy target artifact.\n+ {1} — Destroy target enchantment.\n'
    '+ {1} — Put a +1/+1 counter on each creature target player controls.'
)


def spree(*rows):
    effects = [
        {'line': i, 'mode': slug, 'mode_cost': {'mana': price}, 'output': output}
        for i, (slug, price, output) in enumerate(rows, 2)
    ]
    return {'line': 1, 'kind': 'spell', 'casting': 'spree', 'effects': effects}


def dance():
    return spree(
        ('land', '{1}', {**LAND, 'fragment': '(t:basic t:land) or t:desert'}),
        ('elemental', '{3}', end('token-created', 'created', token_type='Creature — Elemental', token_colors=['G'])),
    )


def test_spree_mode_selection_uses_each_chosen_price_once(tmp_path):
    result = read_cast(tmp_path, DANCE, dance(), name='Dance of the Tumbleweeds', base='{1}{G}')
    land, token = result.branches
    assert not result.unsupported
    assert land.payment == token.payment == 1 and land.ability_line == token.ability_line == 1
    prices = land.casting
    assert prices and prices == token.casting and prices.kind == 'spree'
    assert [(m.mode, m.line, m.cost.mana) for m in prices.modes] == [('land', 2, '{1}'), ('elemental', 3, '{3}')]
    assert land.cost == prices.modes[0].cost and token.cost == prices.modes[1].cost
    assert prices.select('{1}{G}', ['land']).total_mana == 3
    assert prices.select('{1}{G}', ['elemental']).total_mana == 5
    both = prices.select('{1}{G}', ['land', 'elemental'])
    assert both.base_mana == '{1}{G}' and both.total_mana == 6
    assert both.modes == ('land', 'elemental') and both.additional == (land.cost, token.cost)
    assert prices.select('{X}{G}', ['land']).total_mana is None
    for invalid in ([], ['land', 'land'], ['other'], ['land', 'other']):
        with pytest.raises(ValueError):
            prices.select('{1}{G}', invalid)


def test_equal_spree_prices_still_add_for_every_subset(tmp_path):
    choices = spree(
        ('artifact', '{1}', end('permanent-dies', 'deck', 't:artifact', 'either', origin='battlefield')),
        ('enchantment', '{1}', end('permanent-dies', 'deck', 't:enchantment', 'either', origin='battlefield')),
        ('counters', '{1}', end('counter-placed', 'deck', 't:creature', 'either')),
    )
    result = read_cast(tmp_path, RAID, choices, name='Requisition Raid', base='{W}')
    prices = result.branches[0].casting
    assert prices and not result.unsupported and all(b.payment == 1 and b.casting == prices for b in result.branches)
    for modes, total in [
        (['artifact'], 2),
        (['enchantment'], 2),
        (['counters'], 2),
        (['artifact', 'enchantment'], 3),
        (['artifact', 'counters'], 3),
        (['enchantment', 'counters'], 3),
        (['artifact', 'enchantment', 'counters'], 4),
    ]:
        selected = prices.select('{W}', modes)
        assert selected.total_mana == total and selected.modes == tuple(modes)
        assert [c.mana for c in selected.additional] == ['{1}'] * len(modes)


def test_one_mode_with_several_outputs_keeps_one_payment(tmp_path):
    text = 'Spree\n+ {2} — Draw a card. You gain 1 life.\n+ {1} — Scry 1.'
    row = spree(('study', '{2}', DRAW), ('look', '{1}', end('scry', 'player')))
    row['effects'].append({**row['effects'][0], 'output': end('lifegain', 'player')})
    result = read_cast(tmp_path, text, row)
    prices = result.branches[0].casting
    assert prices and not result.unsupported
    assert len(result.branches) == 3 and len(prices.modes) == 2
    assert prices.select('{B}', ['study']).total_mana == 3


@pytest.mark.parametrize(
    'change',
    [
        {'mode_cost': {'mana': '{2}'}},
        {'mode_cost': {'mana': '{1}', 'life': 1}},
        {'mode_cost': None},
        {'mode': 'elemental'},
        {'line': 3},
    ],
)
def test_a_price_needs_its_own_source_and_mode(tmp_path, change):
    claim = dance()
    claim['effects'][0].update(change)
    with pytest.raises(ValueError):
        read_cast(tmp_path, DANCE, claim)


@pytest.mark.parametrize(
    'source, instruction',
    [
        (HARROW, cast({'sacrifice': 't:land'}, {'line': 2, 'output': LAND, 'mode': 'bogus'})),
        (HARROW, cast({'sacrifice': 't:land'}, {'line': 2, 'output': LAND}, kind='activated')),
        (HARROW, cast({'sacrifice': 't:land'}, {'line': 2, 'output': LAND}, trigger=end('spell-copied', 'any'))),
        (HARROW, cast({'discard': True}, {'line': 2, 'output': LAND})),
        (HARROW, cast({'sacrifice': 't:creature'}, {'line': 2, 'output': LAND})),
        (SCORE, cast({'discard': 2}, {'line': 2, 'output': DRAW})),
        (
            SACRIFICE.replace('sacrifice a land', 'pay {2}{U}') + '\nDraw a card.',
            cast({'mana': '{2}'}, {'line': 2, 'output': DRAW}),
        ),
        (HARROW, cast({'sacrifice': 't:land'}, {'line': 2, 'output': LAND}, casting='optional')),
        (HARROW.replace('a land.', 'X lands.'), cast({'sacrifice': 't:land'}, {'line': 2, 'output': LAND})),
        (HARROW.replace('this spell', 'green spells'), cast({'sacrifice': 't:land'}, {'line': 2, 'output': LAND})),
        (DANCE.replace(SPREE, SACRIFICE), dance()),
        (DANCE, cast({'mana': '{1}'}, {'line': 2, 'output': LAND})),
        ('Front | ' + SACRIFICE + '\nBack | Draw a card.', cast({'sacrifice': 't:land'}, {'line': 2, 'output': DRAW})),
        (SACRIFICE + '\n//\nDraw a card.', cast({'sacrifice': 't:land'}, {'line': 3, 'output': DRAW})),
    ],
)
def test_false_casting_claim_is_rejected(tmp_path, source, instruction):
    with pytest.raises(ValueError):
        read_cast(tmp_path, source, instruction)


def test_bad_cast_cannot_leave_a_separate_free_effect_after_recovery(tmp_path):
    text = HARROW + '\n{T}: Draw a card.'
    result = read_cast(
        tmp_path,
        text,
        cast({'sacrifice': 't:land'}, {'line': 2, 'output': LAND}),
        action(LAND, line=2),
        action(DRAW, line=3, kind='activated', cost={'tap': True}),
    )
    assert result.unsupported == [1, 2]
    assert [(b.line, b.payment, b.casting) for b in result.branches] == [(3, 3, None), (3, 3, None)]


def test_spree_is_indivisible_even_if_the_bad_author_splits_modes(tmp_path):
    claim = dance()
    text = DANCE + '\n{T}: Draw a card.'
    result = read_cast(
        tmp_path,
        text,
        claim,
        action(LAND, line=2, kind='spell'),
        action(DRAW, line=4, kind='activated', cost={'tap': True}),
    )
    assert result.unsupported == [1, 2, 3]
    assert {b.payment for b in result.branches} == {3}


def test_normal_modal_activation_keeps_its_common_payment(tmp_path):
    text = '{T}, Discard a card: Choose one —\n• Draw a card.\n• You gain 1 life.'
    first = {'line': 2, 'mode': 'draw', 'output': DRAW}
    second = {'line': 3, 'mode': 'gain', 'output': end('lifegain', 'player')}
    row = {'line': 1, 'kind': 'activated', 'cost': {'tap': True, 'discard': True}, 'effects': [first, second]}
    result = read_cast(tmp_path, text, row)
    assert [b.line for b in result.branches] == [1, 1, 2, 3]
    assert all(b.casting is None and b.payment == 1 and b.cost and b.cost.discard for b in result.branches)
    with pytest.raises(ValueError):
        read_cast(tmp_path / 'bad', text, {**row, 'effects': [dict(first, mode_cost={'mana': '{1}'}), second]})


def test_optional_cost_needs_a_decision_and_preserves_the_condition(tmp_path):
    text = 'As an additional cost to cast this spell, you may pay 2 life.\nIf you paid life this way, draw a card.'
    row = cast({'life': 2}, {'line': 2, 'output': DRAW}, casting='optional', conditions=['If you pay 2 life.'])
    payment, draw = read_cast(tmp_path, text, row).branches
    assert payment.output and payment.output.event == 'life-loss-drain' and payment.conditions == draw.conditions
    prices = draw.casting
    assert prices and prices.select('{B}', pay_optional=False).additional == ()
    assert prices.select('{B}', pay_optional=True).additional == (payment.cost,)
    with pytest.raises(ValueError):
        prices.select('{B}')
    with pytest.raises(ValueError):
        read_cast(tmp_path / 'required', text, {**row, 'casting': 'additional'})


def test_a_choice_of_costs_cannot_become_one_mandatory_payment(tmp_path):
    text = 'As an additional cost to cast this spell, pay 5 life or pay {2}.\nDraw a card.'
    with pytest.raises(ValueError):
        read_cast(tmp_path, text, cast({'mana': '{2}', 'life': 5}, {'line': 2, 'output': DRAW}))


def test_common_payment_needs_every_component(tmp_path):
    text = 'As an additional cost to cast this spell, discard a card and pay 2 life.\nDraw a card.'
    row = cast({'discard': True, 'life': 2}, {'line': 2, 'output': DRAW})
    result = read_cast(tmp_path, text, row)
    assert [(b.payment, b.output.event) for b in result.branches if b.output] == [
        (1, 'discard'),
        (1, 'life-loss-drain'),
        (1, 'draw-a-card'),
    ]
    with pytest.raises(ValueError):
        read_cast(tmp_path / 'partial', text, {**row, 'cost': {'discard': True}})


def test_a_casting_cost_is_independent_of_an_entry_trigger(tmp_path):
    text = (
        'As an additional cost to cast this spell, sacrifice a creature, discard a card, or pay 4 life.\n'
        'When this creature enters, each opponent loses 4 life.'
    )
    trigger = action(
        end('life-loss-drain', 'player', actor='opponent'), line=2, trigger=end('creature-enters-battlefield', 'self')
    )
    result = read_cast(tmp_path, text, trigger, unsupported=[1])
    assert result.unsupported == [1]
    (effect,) = result.supported_branches([*text.splitlines()])
    assert effect.casting is None and effect.payment is None


@pytest.mark.parametrize('result_line', [None, 2])
def test_tapping_a_chosen_permanent_is_not_a_self_tap(tmp_path, result_line):
    text = (
        'As an additional cost to cast this spell, tap an untapped Vampire you control.\n'
        'Gain control of target creature.'
    )
    row = cast({'tap_permanent': 't:vampire'}, {'output': None, 'line': result_line})
    result = read_cast(tmp_path, text, row, unsupported=[2])
    (pay,) = result.branches
    assert result.unsupported == [2] and pay.casting
    assert pay.output and (pay.output.event, pay.output.subject, pay.output.fragment) == (
        'became-tapped',
        'deck',
        't:vampire',
    )


def test_isolation_binds_the_payment_to_even_an_unlinked_outcome(tmp_path):
    text = HARROW + '\nWhen this creature enters, draw a card.'
    row = cast({'sacrifice': 't:land'}, {'output': None})
    listener = action(DRAW, line=3, trigger=end('creature-enters-battlefield', 'self'))
    result = read_cast(tmp_path, text, row, action(LAND, line=2), listener)
    assert result.unsupported == [1, 2]
    assert [b.branch for b in result.branches] == ['instruction-3-effect-1']


def test_spree_cannot_price_only_part_of_the_outline(tmp_path):
    row = dance()
    with pytest.raises(ValueError):
        read_cast(tmp_path, DANCE + '\n+ {1} — Draw a card.', row)


def test_incomplete_header_blocks_payment_and_effect(tmp_path):
    row = cast({'sacrifice': 't:land'}, {'line': 2, 'output': LAND})
    result = read_cast(tmp_path, HARROW, row, unsupported=[1])
    assert not result.supported_branches([*HARROW.splitlines()], independent_effects=True)


@pytest.mark.parametrize(
    'text, output, gaps',
    [
        (
            'As an additional cost to cast this spell, sacrifice X creatures.\nDestroy X target nonland permanents.',
            end('permanent-dies', 'deck', '-t:land', 'either', origin='battlefield'),
            [1],
        ),
        (
            'As an additional cost to cast this spell, you may exile any number of white cards from your hand. '
            'This spell costs {2} less to cast for each card exiled this way.\n'
            'Exile target artifact, creature, or enchantment with mana value X or less.',
            end('card-exiled', 'deck', '(t:artifact or t:creature or t:enchantment)', 'either', origin='battlefield'),
            [1, 2],
        ),
    ],
)
def test_unrepresentable_cost_leaves_a_gap_instead_of_a_free_spell(tmp_path, text, output, gaps):
    effect = action(output, line=2, kind='spell')
    result = read_cast(tmp_path, text, effect, unsupported=gaps)
    assert result.unsupported == gaps
    (raw,) = result.branches
    assert raw.output and raw.output.event == output['event']
    assert not result.supported_branches([*text.splitlines()], independent_effects=True)


def test_null_result_must_keep_the_unrepresented_source_gap(tmp_path):
    row = cast({'sacrifice': 't:land'}, {'output': None, 'line': 2})
    with pytest.raises(ValueError):
        read_cast(tmp_path, HARROW, row, action(DRAW, line=2, kind='triggered', conditions=['Sudden draw']))


def test_a_payment_is_not_an_ordinary_modal_activation(tmp_path):
    fake = {
        'line': 1,
        'kind': 'activated',
        'cost': {'sacrifice': 't:land'},
        'effects': [{'line': 2, 'mode': 'fetch', 'output': LAND}],
    }
    with pytest.raises(ValueError):
        read_cast(tmp_path, HARROW, fake)


def test_diabolic_intent_payment_survives_an_unsupported_search(tmp_path):
    text = (
        'As an additional cost to cast this spell, sacrifice a creature.\n'
        'Search your library for a card, put that card into your hand, then shuffle.'
    )
    row = cast({'sacrifice': 't:creature'}, {'output': None, 'line': 2})
    result = read_cast(tmp_path, text, row, name='Diabolic Intent', type_line='Sorcery', unsupported=[2])
    assert result.unsupported == [2]
    (payment,) = result.supported_branches([*text.splitlines()])
    assert payment.line == payment.payment == 1 and payment.output and payment.casting
    assert (payment.output.event, payment.output.fragment) == ('permanent-sacrificed', 't:creature')


def test_ransom_note_keeps_its_sacrifice_and_draw_without_a_goad_event(tmp_path):
    text = (
        'When this artifact enters, surveil 1.\n{2}, Sacrifice this artifact: Choose one —\n'
        '• Cloak the top card of your library.\n• Goad target creature.\n• Draw a card.'
    )
    trigger = action(
        end('card-enters-graveyard', 'deck', origin='library'),
        kind='triggered',
        trigger=end('artifact-enters', 'self'),
        targets=False,
    )
    modes = {
        'line': 2,
        'kind': 'activated',
        'targets': True,
        'moves_library': True,
        'cost': {'mana': '{2}', 'sacrifice_self': True},
        'effects': [
            {'line': 3, 'mode': 'cloak', 'output': end('creature-enters-battlefield', 'deck', origin='library')},
            {'line': 4, 'mode': 'goad', 'output': None},
            {'line': 5, 'mode': 'draw', 'output': DRAW},
        ],
    }
    result = read_cast(
        tmp_path, text, trigger, modes, name='Ransom Note', type_line='Artifact — Clue', unsupported=[1, 3, 4]
    )
    assert result.unsupported == [1, 3, 4]
    activated = [b for b in result.supported_branches([*text.splitlines()]) if b.kind == 'activated']
    assert [(b.line, b.mode, b.output.event) for b in activated if b.output] == [
        (2, None, 'permanent-sacrificed'),
        (3, 'cloak', 'creature-enters-battlefield'),
        (5, 'draw', 'draw-a-card'),
    ]
    assert all(b.payment == 2 and b.cost and b.cost.sacrifice_self and b.cost.mana == '{2}' for b in activated)
    assert activated[-1].branch == 'instruction-2-effect-3'


@pytest.mark.parametrize(
    'source,gaps,change',
    [
        ('• Goad target creature.', [], {}),
        ('• Goad target creature.', [2], {'tapped': True}),
        ('• Goad target creature.', [2], {'mode': 'draw'}),
        ('//', [2], {}),
        ('Other | • Goad target creature.', [2], {}),
    ],
)
def test_null_mode_needs_an_explicit_gap_and_a_real_distinct_citation(tmp_path, source, gaps, change):
    text = f'{{T}}: Choose one —\n{source}\n• Draw a card.'
    row = {
        'line': 1,
        'kind': 'activated',
        'cost': {'tap': True},
        'effects': [{'line': 2, 'mode': 'goad', 'output': None, **change}, {'line': 3, 'mode': 'draw', 'output': DRAW}],
    }
    with pytest.raises(ValueError):
        read_cast(tmp_path, text, row, unsupported=gaps)


def test_ignored_additional_cost_stays_visible_alongside_a_separate_trigger(tmp_path):
    text = 'As an additional cost to cast this spell, sacrifice a creature.\nWhen this creature enters, draw a card.'
    trigger = action(DRAW, line=2, trigger=end('creature-enters-battlefield', 'self'))
    result = read_cast(tmp_path, text, trigger, ignored=[1], type_line='Creature')
    assert result.unsupported == [1] and not result.ignored
    assert any(b.line == 2 and b.output and b.output.event == 'draw-a-card' for b in result.branches)
