"""No alternative, roll or spell paragraph may cross an unpaid source header."""

import pytest

from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.graph_observation import Selector, inspect_card
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACT,
    ACTION,
    DRAW,
    SPELL,
    TRIGGER,
    card,
    packet,
    trigger,
)
from pipeline.transforms.strategy.tests.test_direct_graph import disable_reader
from pipeline.transforms.strategy.tests.test_trigger_links import record
from pipeline.transforms.strategy.token_rules import Cost


@pytest.fixture(autouse=True)
def direct(monkeypatch, request):
    builder = getattr(request, 'param', 'direct')
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', builder)
    if builder == 'direct':
        disable_reader(monkeypatch)


def reads(text, action, ignored):
    source = card('Source', 'Artifact', text)
    return inspect_card(source, record(source, packet(action, ignored=ignored)), set(load_assets().events))


def test_mode_cannot_cross_activation_or_substitute_its_price():
    text = 'When this artifact enters, scry 1.\n{2}, Sacrifice this artifact: Choose one —\n• Draw a card.'
    fee = Cost(mana='{2}', sacrifice_self=True)

    def view(row, price=None):
        mode = {'id': 'draw', 'line': 3, 'cost': price}
        choices = {'minimum': 1, 'maximum': 1, 'repeatable': False, 'options': [mode]}
        action = dict(row, choices=choices, effects=[dict(DRAW, line=3, mode='draw')])
        return reads(text, action, [3 - row['line']])

    paid = dict(ACT, line=2, cost=fee.model_dump())
    misplaced = dict(TRIGGER, triggers=[trigger('artifact-enters', subject='self')])
    for bad in (view(misplaced), view(dict(SPELL, line=2)), view(paid, Cost(mana='{1}').model_dump())):
        assert bad.gaps and not bad.select(Selector(0, 'draw-a-card'))
    good = view(paid)
    (drawn,) = good.select(Selector(0, 'draw-a-card'))
    assert drawn.cost == fee and drawn.payment_id == good.payments[0].payment_id


@pytest.mark.parametrize('row', [SPELL, dict(ACT, cost=Cost(loyalty=1).model_dump())])
def test_activation_cannot_turn_into_a_free_spell_or_loyalty_effect(row):
    text = '{T}, Remove a gold counter from this artifact: Draw a card.'
    view = reads(text, dict(row, effects=[DRAW]), [])
    assert view.gaps and not view.abilities


def test_static_result_cannot_escape_a_cast_header():
    text = 'As an additional cost to cast this spell, sacrifice a land.\nDraw a card.'
    static = dict(ACTION, line=2, kind='static', modifies=None, effects=[DRAW])
    result = reads(text, static, [1])
    assert result.gaps and not result.abilities


@pytest.mark.parametrize('direct', ['reader', 'direct'], indirect=True)
def test_sacrifice_header_cannot_be_reclassified_as_a_spell(direct):
    text = 'Sacrifice this artifact: Draw a card.'
    fee = Cost(sacrifice_self=True)
    paid = reads(text, dict(ACT, cost=fee.model_dump(), effects=[DRAW]), [])
    (drawn,) = paid.select(Selector(0, 'draw-a-card'))
    assert drawn.cost == fee
    unpaid = reads(text, dict(SPELL, effects=[DRAW]), [])
    assert unpaid.gaps and not unpaid.abilities


@pytest.mark.parametrize(('price', 'n'), [('+1', 1), ('\u22122', -2), ('0', 0)])
def test_loyalty_needs_the_signed_printed_cost(price, n):
    text = f'{price}: Draw a card.'

    def seen(value):
        return reads(text, dict(ACT, cost=Cost(loyalty=value).model_dump(), effects=[DRAW]), [])

    assert seen(n).select(Selector(0, 'draw-a-card'))
    assert not seen(n + 1).abilities
