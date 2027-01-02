"""Payment of an activation precedes its unresolved or random results."""

import pytest

from pipeline.transforms.strategy.graph_observation import Selector, observe
from pipeline.transforms.strategy.tests.test_ability_compiler import ACT, CREATURE, RESULT, card, packet, watcher
from pipeline.transforms.strategy.tests.test_direct_graph import disable_reader
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.token_rules import Cost

UNKNOWN = dict(RESULT, unavailable='No corresponding result for the requested zone.')
COST = Cost(mana='{2}', tap=True)
TABLE = '{2}, {T}: Roll a d6. Exile the top card of your library.\n1—3 | You may cast it.\n4—6 | You may play it.'
ACTIVATION = dict(ACT, cost=COST.model_dump(), moves_library=True)


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    disable_reader(monkeypatch)


def inspect(text, results, **attrs):
    action = dict(ACTIVATION, effects=results) | attrs
    return deck((card('Relic', 'Artifact', text), packet(action)), watcher('became-tapped'))


def test_only_the_source_supplies_the_verified_tap_on_a_partial_activation():
    view = inspect(
        '{T}, Sacrifice this artifact: Move your commander to your hand.',
        [UNKNOWN],
        cost=Cost(tap=True, sacrifice_self=True).model_dump(),
    )
    (tap,) = view.select(Selector(0, 'became-tapped'))
    (sacrifice,) = view.select(Selector(0, 'permanent-sacrificed'))
    assert view.gaps and tap.is_mana_ability is None
    assert tap.payment_id == sacrifice.payment_id and tap.payment_id is not None
    assert tap.cost == Cost(tap=True, sacrifice_self=True)
    assert observe(view, Selector(0, 'became-tapped'), Selector(1, 'draw-a-card'), participant=0).status == 'supported'
    assert not observe(view, Selector(0, 'became-tapped'), Selector(1, 'draw-a-card'), participant=1).witnesses


def test_unavailable_die_results_never_turn_into_an_unconditional_roll_outcome():
    outcomes = [dict(UNKNOWN, line=i) for i in (1, 2, 3)]
    view = inspect(TABLE, outcomes)
    (tap,) = view.select(Selector(0, 'became-tapped'))
    assert view.gaps and tap.is_mana_ability is None
    assert tap.cost == COST and tap.roll_range is None and tap.line == 1
    assert [a for a in view.abilities if a.position == 0] == [tap]


@pytest.mark.parametrize(
    'changes',
    [
        {'cost': Cost(mana='{1}', tap=True).model_dump()},
        {'targets': [CREATURE]},
        {'source_clause': '{2}, {T}: Roll a d6.'},
        {'conditions': ['Activate only if you control a creature.']},
    ],
)
def test_unproven_or_conditional_action_cannot_supply_its_payment(changes):
    view = inspect(TABLE, [dict(UNKNOWN, line=i) for i in (1, 2, 3)], **changes)
    assert view.gaps and not view.select(Selector(0, 'became-tapped'))


@pytest.mark.parametrize(
    'body',
    [
        'Move target card to a different zone.',
        'Move your commander to your hand. Activate only if you control a creature.',
        'Move your commander to your hand. Activate only as a sorcery.',
        'Roll a d6.\n1—3 | Move target creature to a different zone.\n4—6 | Draw a card.',
    ],
)
def test_undeclared_selection_or_restriction_blocks_a_payment_only_route(body):
    view = inspect('{2}, {T}: ' + body, [UNKNOWN])
    assert view.gaps and not view.select(Selector(0, 'became-tapped'))
