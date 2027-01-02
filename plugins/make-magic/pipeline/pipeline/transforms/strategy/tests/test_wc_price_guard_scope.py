"""A payment guard can only use members of its own sacrifice selection."""

import json

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy.ability_costs import Cost
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.structured_author import checked_document
from pipeline.transforms.strategy.tests.test_ability_compiler import ACT, DRAW, EMPTY, ref
from pipeline.transforms.strategy.tests.test_cost_events import BASE
from pipeline.transforms.strategy.tests.test_wc_participant_contract import effect, spell
from pipeline.transforms.strategy.tests.test_wc_payment_contract import (
    CHOSEN,
    OTHER,
    SAC,
    SCHEMA,
    SECOND,
    accept,
    activate,
    sacrifice,
)


@pytest.mark.skipif(not CANONICAL, reason='Only the canonical author puts guards on the sacrifice selection')
@pytest.mark.parametrize(
    ('guard', 'operand'),
    [
        (dict(SECOND, condition=None), 'slot'),
        (dict(OTHER, condition='event.object != event.second'), 'event.second'),
        (dict(OTHER, condition='event.chosen_type || event.second_controller == "you"'), 'event.second_controller'),
    ],
)
def test_single_sacrifice_cannot_require_a_partner(guard, operand):
    def additional(quantity):
        cost = dict(BASE, events=[sacrifice(OTHER, guard, quantity=quantity)])
        price = {'id': 'fee', 'line': 1, 'cost': cost, 'optional': False}
        return dict(spell([], effect(DRAW)), line=2, additional=price)

    accept(additional(2))
    data = dict(EMPTY, abilities=[additional(1)])
    raw = checked_document(json.dumps(data).encode(), SCHEMA)
    with pytest.raises(ValidationError) as failure:
        ac.Extraction.model_validate_json(raw)
    errors = failure.value.errors(include_input=False, include_url=False)
    assert any('subject.guards[1]' in e['msg'] and operand in e['msg'] for e in errors)
    accept(additional(2))


def test_self_sacrifice_is_separate_from_the_selected_group():
    holder = {'event': SAC, 'subject': ref('self')}
    if not CANONICAL:
        # The archive keeps its guards on the action.
        archived = dict(BASE, events=[holder, sacrifice()])
        accept(dict(ACT, cost=archived, sacrifice_guards=[SECOND], effects=[DRAW]))
        return

    def price(quantity):
        return dict(BASE, events=[holder, sacrifice(SECOND, quantity=quantity)])

    with pytest.raises(ValidationError, match='second'):
        Cost.model_validate(price(1))
    for count in (2, 3, None):
        accept(activate(price(count)))
    literal = dict(OTHER, condition='event.object_name == "event.second"')
    accept(activate(dict(BASE, events=[holder, sacrifice(OTHER, CHOSEN, literal)])))
