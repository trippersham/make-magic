"""Replay typed payment evidence on the printed sources from the offline panel."""

import json

import pytest

from pipeline.transforms.strategy.tests.test_additional_costs import cast, read_cast
from pipeline.transforms.strategy.tests.test_instructions import Author, action, card, end, read
from pipeline.transforms.strategy.tests.test_shared_replay import PANEL, replay
from pipeline.transforms.strategy.token_rules import Cost


def source(clause):
    """Use the checked-in Oracle source and mana cost, without modifying the saved response."""
    (spell,) = (r['card'] for r in PANEL.values() if clause in r['card']['oracle_text'].splitlines()[0])
    return spell


LIFE = source('pay X life')
CHOICE = source('pay 5 life or')
SACRIFICE = source('sacrifice X')
EXILE = source('exile any number')
STATS = {'life': 'X', 'effect': {'line': 2, 'modifier': '-X/-X', 'fragment': 't:creature'}}
EITHER = {'one_of': {'life': 5, 'mana': '{2}'}}
COUNT = {'sacrifice': 't:creature', 'count': 'X', 'effect': {'line': 2, 'targets': 'X'}}
REPEAT = {
    'exile_from_hand': 'c:w',
    'count': 'N',
    'reduce_generic_each': 2,
    'effect': {'line': 2, 'max_mana_value': 'X'},
}
DESTROY = end('permanent-dies', 'deck', '-t:land', 'either', origin='battlefield')
TARGET = end('card-exiled', 'deck', 't:artifact or t:creature or t:enchantment', 'either', origin='battlefield')


def receipt(expression, output=None, *, optional=False):
    return cast(
        {'additional': expression}, {'line': 2, 'output': output}, casting='optional' if optional else 'additional'
    )


def graph(path, spell, row, trigger, *objects):
    """Check the reader twice. Only the payment survives an unsupported result."""
    watcher = card('Observer', 'Enchantment', 'Whenever this happens, draw a card.', colors=['U'])
    cards = [spell, watcher, *objects]

    class Responses(Author):
        def synthesize(self, prompt):
            answer = json.loads(super().synthesize(prompt))
            if answer['instructions'] == [row] and row['effects'][0]['output'] is None:
                answer['unsupported'] = [2]
            return json.dumps(answer)

    author = Responses(**{spell['name']: [row]}, Observer=[action(end('draw-a-card', 'player'), trigger=trigger)])
    result = read(path, cards, author)
    assert read(path, cards, author) == result and author.calls == 2
    return result


def test_original_answers_establish_no_payment_or_free_effect(tmp_path):
    g = replay(tmp_path, *(spell['name'] for spell in (LIFE, CHOICE, SACRIFICE, EXILE)))
    assert g.incomplete == (0, 1, 2, 3) and not g.abilities
    for position in g.incomplete:
        with pytest.raises(ValueError, match='No additional casting cost'):
            g.casting_cost(position)


def test_x_life_retains_the_stat_link_without_fabricating_a_death(tmp_path):
    g = graph(tmp_path, LIFE, receipt(STATS), end('life-loss-drain', 'player'))
    assert g.incomplete == (0,)
    (pay,) = (a for a in g.abilities if a.position == 0)
    assert pay.line == 1 and pay.cost and pay.cost.model_dump(exclude_defaults=True) == {'additional': STATS}
    (path,) = g.paths
    assert path.event == 'life-loss-drain' and path.source == pay and 'X > 0' in path.conditions
    price = g.casting_cost(0)
    assert price.total_mana == 3 and price.additional == (pay.cost,)


def test_one_mandatory_choice_produces_only_the_selected_price(tmp_path):
    g = graph(tmp_path, CHOICE, receipt(EITHER), end('life-loss-drain', 'player'))
    assert g.incomplete == (0,)
    (path,) = g.paths
    assert path.event == 'life-loss-drain' and 'Choose the life payment.' in path.conditions
    life = g.casting_cost(0, choice='life')
    mana = g.casting_cost(0, choice='mana')
    assert life.total_mana == 1 and life.additional == (Cost(life=5),)
    assert mana.total_mana == 3 and mana.additional == (Cost(mana='{2}'),)
    for choice in (None, 'both', 'none', 'other'):
        with pytest.raises(ValueError):
            g.casting_cost(0, choice=choice)


def test_sacrifice_and_target_counts_share_one_x_and_distinct_objects(tmp_path):
    g = graph(
        tmp_path,
        SACRIFICE,
        receipt(COUNT, DESTROY),
        end('permanent-sacrificed', 'any'),
        card('Body', 'Creature'),
        card('Rock', 'Artifact'),
    )
    assert not g.incomplete
    pay, result = (a for a in g.abilities if a.position == 0)
    assert pay.payment_id == result.payment_id == (0, 1)
    assert (pay.line, result.line) == (1, 2) and pay.cost == result.cost
    assert result.cost and result.cost.model_dump(exclude_defaults=True) == {'additional': COUNT}
    assert result.output and result.output.fragment == '-t:land' and result.quantity is None
    assert [(p.subject, p.event) for p in g.paths] == [('Body', 'permanent-sacrificed')]
    assert 'X > 0' in pay.conditions and g.casting_cost(0).additional == (pay.cost,)
    with pytest.raises(ValueError):
        g.casting_cost(0, choice='mana')


def test_nonland_target_filter_never_restricts_the_sacrifice(tmp_path):
    g = graph(
        tmp_path,
        SACRIFICE,
        receipt(COUNT, DESTROY),
        end('permanent-dies', 'any'),
        card('Body', 'Land Creature'),
        card('Rock', 'Artifact'),
    )
    assert {(p.source.line, p.subject) for p in g.paths} == {(1, 'Body'), (2, 'Rock'), (2, 'Observer')}


def test_optional_exile_counts_only_other_qualifying_cards_and_keeps_x_unresolved(tmp_path):
    g = graph(
        tmp_path,
        {**EXILE, 'colors': ['W']},
        receipt(REPEAT, TARGET, optional=True),
        end('card-exiled', 'any'),
        card('Body', 'Creature', colors=['W', 'U']),
        card('Rock', 'Artifact', colors=[]),
        card('Trick', 'Instant', colors=['W']),
    )
    assert not g.incomplete
    pay, result = (a for a in g.abilities if a.position == 0)
    assert pay.payment_id == result.payment_id == (0, 1) and pay.cost == result.cost
    assert pay.cost and pay.cost.model_dump(exclude_defaults=True) == {'additional': REPEAT}
    assert pay.output and pay.output.origin == 'hand' and pay.output.fragment == 'c:w'
    assert 'N > 0' in pay.conditions and not result.conditions
    assert {(p.subject, p.source.line) for p in g.paths} == {('Body', 1), ('Trick', 1)}
    assert {(p.subject, p.source.line) for p in g.unresolved} == {('Body', 2), ('Rock', 2), ('Observer', 2)}
    skipped = g.casting_cost(0, pay_optional=False)
    repeated = g.casting_cost(0, pay_optional=True)
    assert skipped.additional == () and repeated.additional == (pay.cost,)
    assert skipped.base_mana == repeated.base_mana == '{X}{W}'
    assert skipped.total_mana is repeated.total_mana is None
    with pytest.raises(ValueError):
        g.casting_cost(0)
    assert result.casting is not None
    with pytest.raises(ValueError):
        result.casting.select('{3}{W}', pay_optional=True)


def test_a_different_payment_can_supply_the_same_target_count(tmp_path):
    """Swap the two printed X clauses. The downstream use remains independent of the resource."""
    text = LIFE['oracle_text'].splitlines()[0] + '\n' + SACRIFICE['oracle_text'].splitlines()[1]
    row = receipt({'life': 'X', 'effect': COUNT['effect']}, DESTROY)
    pay, result = read_cast(tmp_path, text, row).branches
    assert pay.output and pay.output.event == 'life-loss-drain'
    assert result.cost and result.cost == pay.cost and result.cost.model_dump(exclude_defaults=True) == row['cost']


@pytest.mark.parametrize(
    'spell,row',
    [
        (LIFE, receipt({**STATS, 'life': 3})),
        (LIFE, receipt({**STATS, 'effect': {**STATS['effect'], 'modifier': '+X/+X'}})),
        (LIFE, receipt({**STATS, 'effect': {**STATS['effect'], 'fragment': 't:land'}})),
        (LIFE, receipt(STATS, DESTROY)),
        (CHOICE, receipt({'one_of': {'life': 5}})),
        (CHOICE, receipt({'one_of': {'life': 4, 'mana': '{2}'}})),
        (CHOICE, receipt({'one_of': {'life': 5, 'mana': '{1}'}})),
        (CHOICE, receipt(EITHER, optional=True)),
        (CHOICE, {**receipt(EITHER), 'casting': None, 'kind': 'activated'}),
        (CHOICE, {**receipt(EITHER), 'cost': {'additional': EITHER, 'life': 5}}),
        (SACRIFICE, receipt({**COUNT, 'sacrifice': 't:land'}, DESTROY)),
        (SACRIFICE, receipt({**COUNT, 'count': 1}, DESTROY)),
        (SACRIFICE, receipt({**COUNT, 'effect': {'line': 2, 'targets': 'N'}}, DESTROY)),
        (SACRIFICE, receipt({**COUNT, 'effect': {'line': 3, 'targets': 'X'}}, DESTROY)),
        (SACRIFICE, {**receipt(COUNT, DESTROY), 'targets': False}),
        (SACRIFICE, receipt(COUNT, {**DESTROY, 'fragment': ' '})),
        (SACRIFICE, receipt(COUNT, TARGET)),
        (EXILE, receipt(REPEAT, TARGET)),
        (EXILE, receipt({**REPEAT, 'count': 'X'}, TARGET, optional=True)),
        (EXILE, receipt({**REPEAT, 'exile_from_hand': 'c:u'}, TARGET, optional=True)),
        (EXILE, receipt({**REPEAT, 'reduce_generic_each': 3}, TARGET, optional=True)),
        (EXILE, receipt({**REPEAT, 'effect': {'line': 2, 'max_mana_value': 'N'}}, TARGET, optional=True)),
        (EXILE, receipt(REPEAT, {**TARGET, 'origin': 'hand'}, optional=True)),
        (EXILE, receipt(REPEAT, {**TARGET, 'fragment': 't:creature mv<=2'}, optional=True)),
        (EXILE, receipt(REPEAT, {**TARGET, 'event': 'permanent-sacrificed'}, optional=True)),
    ],
)
def test_bad_expression_cannot_release_an_effect(tmp_path, spell, row):
    gaps = [2] if row['effects'][0]['output'] is None else []
    with pytest.raises(ValueError):
        read_cast(tmp_path, spell['oracle_text'], row, unsupported=gaps)


def test_symbolic_destruction_keeps_the_selection_separate_from_the_payment(tmp_path):
    removal = {**DESTROY, 'event': 'permanent-destroyed'}
    g = graph(
        tmp_path,
        SACRIFICE,
        receipt(COUNT, removal),
        end('permanent-dies', 'any'),
        card('Spell', 'Instant'),
        card('Body', 'Land Creature'),
        card('Rock', 'Artifact'),
    )
    assert {(p.source.line, p.subject) for p in g.paths} == {(1, 'Body'), (2, 'Rock'), (2, 'Observer')}
    assert {p.source.payment_id for p in g.paths} == {(0, 1)}
    with pytest.raises(ValueError):
        graph(
            tmp_path / 'wrong',
            SACRIFICE,
            receipt(COUNT, {**removal, 'event': 'card-exiled'}),
            end('permanent-dies', 'any'),
        )
