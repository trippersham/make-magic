"""A fixed energy price debits the activating player, independently of mana and the holder."""

from dataclasses import replace

import pytest
from jsonschema import Draft202012Validator
from pydantic import ValidationError

from pipeline.transforms.strategy import ability_costs, ability_migration, replacement_rules
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.payment_selectors import _number
from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, card, packet, ref, trigger
from pipeline.transforms.strategy.tests.test_activation_allocation import propose
from pipeline.transforms.strategy.tests.test_cost_events import BASE, TAP
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_pending_replacement import BAN, PLAYERS
from pipeline.transforms.strategy.tests.test_wc_participant_contract import STATIC, effect
from pipeline.transforms.strategy.tests.test_wc_payment_contract import accept, activate
from pipeline.transforms.strategy.tests.test_wc_payment_occurrence import listener

ENERGY = {'event': 'counter-removed', 'subject': ref('you'), 'counter_kind': 'energy', 'quantity': 1}
USE = {'actor': 'you', 'activation_id': 'use'}


def test_player_price_is_fixed_energy_only():
    wire = Draft202012Validator(ability_costs.ActivationCost.model_json_schema())
    assert wire.is_valid(dict(BASE, events=[ENERGY])) is CANONICAL
    for change in ({'quantity': None}, {'quantity': 0}, {'counter_kind': 'rad'}, {'subject': ref('opponent')}):
        assert not wire.is_valid(dict(BASE, events=[ENERGY | change]))
        with pytest.raises(ValidationError):
            ability_costs.ActivationCost.model_validate(dict(BASE, events=[ENERGY | change]))
    if CANONICAL:
        assert ability_costs.ActivationCost.model_validate(dict(BASE, events=[ENERGY])).as_cost().remove_from == 'you'
    else:
        with pytest.raises(ValidationError):
            ability_costs.Cost.model_validate(dict(BASE, events=[ENERGY]))


@pytest.mark.skipif(not CANONICAL, reason='Canonical activation prices')
@pytest.mark.parametrize(
    ('name', 'line', 'count', 'draws'),
    [
        ('Shielded Aether Thief', '{T}, Pay {E}{E}{E}: Draw a card.', 3, 1),
        ('Roil Cartographer', '{T}, Pay six {E}: Draw three cards.', 6, 3),
    ],
)
def test_energy_and_tap_belong_to_one_activation(name, line, count, draws):
    source = card(name, 'Creature', line)
    price = dict(BASE, events=[TAP, dict(ENERGY, quantity=count)])
    graph = deck((source, accept(activate(price, effect(DRAW, quantity=draws)))))
    assert not graph.gaps
    tap, debit = graph.payment_components
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    assert draw.payment_id == debit.payment_id == tap.payment_id
    assert debit.output and debit.output.subject == 'player' and debit.output.origin is None
    assert debit.counter_kind == 'energy' and debit.quantity == count
    field = dict(USE, object='0', origin='battlefield', object_controller='you', tapped=False)
    tapped = Observation('became-tapped', field, {'0': source}, producer_key=tap.key)
    facts = dict(USE, object='you', counter_kind='energy', amount=count)
    paid = Observation('counter-removed', dict(facts, counter_count=count), {}, producer_key=debit.key)
    assert propose(graph, draw, (), tapped, paid) is True
    assert propose(graph, draw, (), paid) is False
    assert propose(graph, draw, (), tapped) is False
    assert propose(graph, draw, ('G',), tapped, paid) is False
    assert propose(graph, draw, (), tapped, replace(paid, facts=facts)) is None
    for delta, expected in (
        ({'counter_count': count - 1}, False),
        ({'counter_count': True}, None),
        ({'counter_count': None}, None),
        ({'object': 'opponent'}, False),
        ({'object': '0'}, False),
        ({'origin': 'battlefield'}, False),
        ({'source_controller': 'opponent'}, False),
        ({'actor': 'opponent', 'object': 'opponent'}, False),
        ({'counter_kind': 'rad'}, False),
        ({'amount': count - 1}, False),
        ({'activation_id': 'other'}, False),
        ({'counter_count': count + 1}, True),
    ):
        assert propose(graph, draw, (), tapped, replace(paid, facts=paid.facts | delta)) is expected, delta


@pytest.mark.skipif(not CANONICAL, reason='Canonical activation prices')
def test_existing_energy_pays_for_a_draw_under_solemnity():
    match = trigger('counter-placed', actor='either', subject='player')['match']
    rule = {'kind': 'pending', 'match': match, 'clause': PLAYERS, 'disposition': BAN}
    ban = card('Solemnity', 'Enchantment', PLAYERS), packet(dict(STATIC, effects=[effect(replace=rule)]))
    source = card('Cell', 'Artifact', 'Pay {E}: Draw a card.'), packet(activate(dict(BASE, events=[ENERGY])))
    graph = deck(source, ban, listener('draw a card', 'draw-a-card', subject='player'))
    assert not graph.gaps
    (debit,) = graph.payment_components
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    facts = dict(USE, object='you', amount=1, counter_kind='energy')
    gain = Observation('counter-placed', facts, {})
    assert replacement_rules.apply_pending(None, gain, graph.modifiers).permitted is False
    result = Observation('draw-a-card', dict(USE, object='you'), {})
    for count, expected in ((1, True), (0, False), (None, None), (1, True)):
        paid = Observation('counter-removed', dict(facts, counter_count=count), {}, producer_key=debit.key)
        assert graph.bind_pending(debit, paid)[0] is expected
        outcome = graph.replace_pending(draw, result, graph.modifiers, payments=[paid])
        assert outcome.permitted is expected
        assert bool(outcome.observed and outcome.observed.completed) is (expected is True)
    assert [p.target.position for p in graph.traverse().paths if p.source is draw] == [2]


@pytest.mark.skipif(not CANONICAL, reason='Canonical activation prices')
def test_energy_citation_cannot_pay_as_mana_or_remove_from_the_wrong_participant():
    for text, cost in (
        ('{E}', dict(BASE, mana='{E}')),
        ('Pay {E}', dict(BASE, events=[dict(ENERGY, subject=ref('self'))])),
        ('Remove an energy counter from this artifact', dict(BASE, events=[ENERGY])),
        ('Pay {E}{E}', dict(BASE, events=[ENERGY])),
        ('Pay six {E}', dict(BASE, events=[ENERGY])),
        ('Pay X {E}', dict(BASE, events=[ENERGY])),
        ('{T}, Pay {E}', dict(BASE, events=[ENERGY])),
        ('Pay {E}, Pay {E}', dict(BASE, events=[ENERGY])),
    ):
        graph = deck((card('Cell', 'Artifact', f'{text}: Draw a card.'), packet(activate(cost))))
        assert graph.gaps and not graph.payment_components and not graph.select(Selector(0, 'draw-a-card')), text


@pytest.mark.skipif(not CANONICAL, reason='Canonical activation prices')
def test_energy_and_mana_each_need_their_own_payment():
    source = card('Cell', 'Artifact', '{1}, Pay {E}: Draw a card.')
    price = dict(BASE, mana='{1}', events=[ENERGY])
    graph = deck((source, packet(activate(price))))
    assert not graph.gaps
    (debit,) = graph.payment_components
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    facts = dict(USE, object='you', counter_kind='energy', counter_count=1)
    paid = Observation('counter-removed', facts, {}, producer_key=debit.key)
    assert propose(graph, draw, ('G',), paid) is True
    assert propose(graph, draw, ('G',)) is False
    assert propose(graph, draw, (), paid) is False
    assert propose(graph, draw, (paid,), paid) is False
    assert propose(graph, draw, ('E',), paid) is False
    assert propose(graph, draw, ('G',), paid) is True


@pytest.mark.skipif(not CANONICAL, reason='Canonical activation prices')
def test_native_removal_retains_its_participant_and_older_prices_still_mean_self():
    price = ability_costs.Cost.model_validate(dict(BASE, events=[ENERGY])).as_cost().model_dump()
    assert ability_migration.cost_declaration(price)['events'] == [ENERGY]
    assert 'remove_from' not in ability_costs.Cost.mana_price('{2}').as_cost().model_dump()
    price.pop('remove_from')
    assert ability_migration.cost_declaration(price)['events'] == [dict(ENERGY, subject=ref('self'))]


@pytest.mark.skipif(not CANONICAL, reason='Canonical activation prices')
def test_aetherflux_conduit_uses_the_shared_payment_count():
    assert _number('fifty') == 50
    text = '{T}, Pay fifty {E}: Draw seven cards.'
    source = card('Aetherflux Conduit', 'Artifact', text)
    for count in (50, 5, 50):
        price = dict(BASE, events=[TAP, dict(ENERGY, quantity=count)])
        graph = deck((source, packet(activate(price, effect(DRAW, quantity=7)))))
        assert bool(graph.gaps) is (count != 50)
        assert [p.quantity for p in graph.payment_components] == ([None, 50] if count == 50 else [])
