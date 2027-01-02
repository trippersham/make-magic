"""CR 700.7 identifies a self return even when the holder has lost its printed type."""

import pytest

from pipeline.transforms.strategy.ability_migration import cost_declaration
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, card, packet
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_payment_contract import activate, effect
from pipeline.transforms.strategy.token_rules import Cost


@pytest.mark.skipif(not CANONICAL, reason='Canonical payment binding')
@pytest.mark.parametrize(
    ('name', 'kind', 'line', 'cost', 'count', 'holder', 'changed', 'spare'),
    [
        (
            'Attunement',
            'Enchantment',
            "Return this enchantment to its owner's hand: Draw three cards, then discard four cards.",
            Cost(return_permanent='t:enchantment', return_count=1),
            3,
            '0',
            True,
            False,
        ),
        (
            'Soratami Cloudskater',
            'Creature — Moonfolk Rogue',
            "{2}, Return a land you control to its owner's hand: Draw a card, then discard a card.",
            Cost(mana='{2}', return_permanent='t:land', return_count=1),
            1,
            'land',
            False,
            True,
        ),
    ],
)
def test_return_price_identifies_self_or_selects_a_land(name, kind, line, cost, count, holder, changed, spare):
    """Isolate the activation price and its first result. The discard is outside this query."""
    view = deck(
        (card(name, kind, line), packet(activate(cost_declaration(cost.model_dump()), effect(DRAW, quantity=count))))
    )
    (move,) = view.select(Selector(0, 'permanent-returned'))

    def propose(identity, face, zone='battlefield'):
        facts = {
            'actor': 'you',
            'source': '0',
            'object': identity,
            'object_controller': 'you',
            'origin': zone,
            'object_owner': 'opponent',
            'destination_player': 'opponent',
            'destination': 'hand',
        }
        item = Observation(
            'permanent-returned', facts, {identity: {'type_line': face, 'zone': zone}}, producer_key=move.key
        )
        return view.bind_pending(move, item)[0]

    printed = 'Enchantment' if holder == '0' else 'Land'
    assert propose(holder, printed) is True
    assert propose(holder, 'Artifact') is changed
    assert propose('spare', printed) is spare
    assert propose(holder, printed, 'graveyard') is False
    assert propose(holder, printed) is True
