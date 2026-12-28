"""An activation asking for two sacrifices must retain the second requirement."""

import pytest

from pipeline.transforms.strategy.ability_compiler import compile_abilities
from pipeline.transforms.strategy.tests.test_ability_compiler import ACT, DRAW, packet
from pipeline.transforms.strategy.token_rules import Cost


def read(price, count=2, fragment='t:artifact'):
    cost = Cost(sacrifice=fragment, sacrifice_count=count).model_dump()
    activation = dict(ACT, cost=cost, effects=[DRAW], moves_library=True)
    return compile_abilities(packet(activation), [price + ': Draw a card.'], source_name='Smoke')


def test_two_sacrifices_keep_two_different_controlled_objects():
    raw = read('Sacrifice two artifacts')
    assert not raw.diagnostics
    paid, draw = raw.compile().branches
    assert paid.cost and paid.output
    assert paid.cost.sacrifice_count == 2 and draw.cost == paid.cost and paid.payment == draw.payment
    [guard] = paid.output.guards
    assert guard.slot == 'second' and guard.fragment == 't:artifact'
    assert guard.condition == 'event.object != event.second && event.second_controller == "you"'


@pytest.mark.parametrize(
    'payment,count,fragment',
    [
        ('Sacrifice two artifacts', None, 't:artifact'),
        ('Sacrifice two artifacts', 1, 't:artifact'),
        ('Sacrifice two artifacts', 2, 't:land'),
        ('Sacrifice an artifact', 2, 't:artifact'),
        ('Sacrifice two artifacts', 3, 't:artifact'),
        ('Sacrifice two untapped artifacts', 2, 't:artifact'),
    ],
)
def test_mismatched_price_blocks_the_draw(payment, count, fragment):
    assert not read(payment, count, fragment).compile().branches
