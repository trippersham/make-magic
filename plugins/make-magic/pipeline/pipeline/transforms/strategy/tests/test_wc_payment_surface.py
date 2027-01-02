"""Check every declared price against independent, ordered graph inputs."""

import json
from dataclasses import replace
from typing import get_args

import pytest

from pipeline.transforms.strategy import ability_costs as costs
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.structured_author import checked_document
from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ, card, packet, ref
from pipeline.transforms.strategy.tests.test_cost_events import BASE, PUT, TAP
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_payment_contract import activate, sacrifice


def test_every_payment_reaches_its_own_component() -> None:
    permanent = dict(OBJ, controller='you', zone='battlefield', fragment='t:creature')
    card = dict(permanent, zone='hand', fragment='')
    cases = [
        (TAP, 'tap', True, {}),
        (
            {'event': 'became-tapped', 'symbol': None, 'subject': permanent, 'quantity': 2},
            'tap_permanent',
            't:creature',
            {'tap_count': 2},
        ),
        (PUT, 'put_counter', '-1/-1', {'put_count': 1}),
        (dict(PUT, event='counter-removed', quantity=2), 'remove_counter', '-1/-1', {'remove_count': 2}),
        ({'event': 'card-exiled', 'subject': ref('self'), 'origin': 'hand'}, 'exile_self_from_hand', True, {}),
        ({'event': 'card-exiled', 'subject': card, 'quantity': 2}, 'exile_from_hand', '', {'exile_count': 2}),
        (
            {'event': 'equipment-unattached', 'subject': dict(permanent, fragment='t:equipment')},
            'unattach',
            't:equipment',
            {},
        ),
        (
            {'event': 'permanent-returned', 'subject': permanent, 'quantity': 2},
            'return_permanent',
            't:creature',
            {'return_count': 2},
        ),
        ({'event': 'permanent-sacrificed', 'subject': ref('self')}, 'sacrifice_self', True, {}),
        (
            {'event': 'permanent-sacrificed', 'subject': dict(permanent, token=False), 'quantity': 2},
            'sacrifice',
            't:creature',
            {'sacrifice_count': 2, 'sacrifice_token': False},
        ),
        ({'event': 'discard', 'subject': card, 'quantity': 2}, 'discard', 2, {}),
        ({'event': 'life-loss-drain', 'subject': ref('you'), 'quantity': 2}, 'life', 2, {}),
    ]
    if CANONICAL:
        cases.append(
            (
                {'event': 'counter-removed', 'subject': ref('you'), 'quantity': 2, 'counter_kind': 'energy'},
                'remove_counter',
                'energy',
                {'remove_count': 2, 'remove_from': 'you'},
            )
        )
    schema = costs.Cost.model_json_schema()
    witnessed = set()
    for event, port, amount, details in cases:
        raw = json.dumps(dict(BASE, events=[event])).encode()
        cost = costs.Cost.model_validate_json(checked_document(raw, schema))
        assert cost.payment_order() == (port,)
        assert cost.as_cost().model_dump(exclude_defaults=True) == {port: amount, **details}
        witnessed.add(type(cost.events[0]))
    assert witnessed == set(get_args(costs.CostEvent.__value__))


# Exercise every author alternative through the same consumer, including
# implied unit quantities on operations with no public quantity field.
_CREATURE = dict(OBJ, controller='you', zone='battlefield', fragment='t:creature')
_FIELD = {'origin': 'battlefield', 'object_controller': 'you'}
_GRAVE = {'origin': 'graveyard', 'object_owner': 'you'}
_UNITS = [
    ('{T}', TAP, 'self', dict(_FIELD, tapped=False), 'tapped', True),
    (
        'Tap an untapped creature you control',
        {'event': 'became-tapped', 'symbol': None, 'subject': _CREATURE, 'quantity': 1},
        'chosen',
        dict(_FIELD, tapped=False),
        'tapped',
        True,
    ),
    ('Put a -1/-1 counter on this artifact', PUT, 'self', dict(_FIELD, counter_kind='-1/-1'), 'counter_kind', 'charge'),
    (
        'Remove a charge counter from this artifact',
        dict(PUT, event='counter-removed', counter_kind='charge'),
        'self',
        dict(_FIELD, counter_kind='charge'),
        'counter_kind',
        'age',
    ),
    (
        'Exile this card from your graveyard',
        {'event': 'card-exiled', 'subject': ref('self'), 'origin': 'graveyard'},
        'self',
        _GRAVE,
        'object_owner',
        'opponent',
    ),
    (
        'Exile a creature card from your graveyard',
        {'event': 'card-exiled', 'subject': dict(_CREATURE, zone='graveyard'), 'quantity': 1},
        'chosen',
        _GRAVE,
        'object_owner',
        'opponent',
    ),
    (
        'Unattach an Equipment you control',
        {'event': 'equipment-unattached', 'subject': dict(_CREATURE, fragment='t:equipment')},
        'chosen',
        _FIELD,
        'object_controller',
        'opponent',
    ),
    (
        "Return a creature you control to its owner's hand",
        {'event': 'permanent-returned', 'subject': _CREATURE, 'quantity': 1},
        'chosen',
        _FIELD,
        'object_controller',
        'opponent',
    ),
    (
        'Sacrifice this artifact',
        {'event': 'permanent-sacrificed', 'subject': ref('self')},
        'self',
        _FIELD,
        'object_controller',
        'opponent',
    ),
    ('Sacrifice a creature', sacrifice(), 'chosen', _FIELD, 'object_controller', 'opponent'),
    (
        'Discard a card',
        {'event': 'discard', 'subject': dict(_CREATURE, zone='hand', fragment=''), 'quantity': 1},
        'chosen',
        {'origin': 'hand', 'object_owner': 'you'},
        'object_owner',
        'opponent',
    ),
    ('Pay 1 life', {'event': 'life-loss-drain', 'subject': ref('you'), 'quantity': 1}, 'you', {}, 'actor', 'opponent'),
]
if CANONICAL:
    _UNITS.append(
        (
            'Pay {E}',
            {'event': 'counter-removed', 'subject': ref('you'), 'counter_kind': 'energy', 'quantity': 1},
            'you',
            {'counter_kind': 'energy', 'counter_count': 1, 'amount': 1},
            'counter_count',
            0,
        )
    )


@pytest.mark.skipif(not CANONICAL, reason='Uses the canonical activation contract')
def test_each_cost_operation_has_a_consumer_case():
    witnessed = {
        type(costs.Cost.model_validate_json(json.dumps(dict(BASE, events=[op]))).events[0]) for _, op, *_ in _UNITS
    }
    assert witnessed == set(get_args(costs.CostEvent.__value__))


@pytest.mark.skipif(not CANONICAL, reason='Uses the canonical activation contract')
@pytest.mark.parametrize(
    ('price', 'operation', 'role', 'requirements', 'key', 'bad'), _UNITS, ids=[u[0] for u in _UNITS]
)
def test_each_price_binds_one_unit_to_its_own_participant(price, operation, role, requirements, key, bad):
    source = card('Device', 'Artifact', f'{price}: Draw a card.')
    graph = deck((source, packet(activate(dict(BASE, events=[operation])))))
    assert not graph.gaps
    (fee,) = graph.payment_components
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    assert fee.output and fee.output.event == operation['event']
    kind = 'Artifact — Equipment' if operation['event'] == 'equipment-unattached' else 'Creature'
    objects = {'chosen': {'type_line': kind}, fee.object_id: source}
    who = fee.object_id if role == 'self' else role
    base = dict(requirements, actor='you', object=who, quantity=1)
    receive = Observation('draw-a-card', {'actor': 'you', 'object': 'you'}, objects)
    # Each admitted kind of payment can recur on a different activation.
    # An unrelated activation remains possible but cannot pay for this result.
    paid = Observation(fee.output.event, dict(base, activation_id='one'), objects, producer_key=fee.key)
    for identity in ('one', 'two', None, 'one'):
        result = replace(receive, facts=dict(receive.facts, activation_id=identity))
        assert graph.replace_pending(fee, paid, []).permitted is True
        assert graph.replace_pending(draw, result, [], payments=[paid]).permitted is (identity != 'two')

    controls = [({}, True), ({'quantity': 0}, False), ({'quantity': 2}, False), ({key: bad}, False)]
    if role == 'chosen' and key == 'object_controller':
        controls.append(({key: None}, None))
    for delta, expected in [*controls, ({}, True)]:
        proposed = Observation(fee.output.event, base | delta, objects, producer_key=fee.key)
        bound, _ = graph.bind_pending(fee, proposed)
        payment = graph.replace_pending(fee, proposed, [])
        result = graph.replace_pending(draw, receive, [], payments=[proposed])
        assert (bound, payment.permitted, result.permitted) == (expected,) * 3, delta
        assert bool(result.observed and result.observed.completed) is (expected is True)


@pytest.mark.skipif(not CANONICAL, reason='Uses the canonical activation contract')
def test_activation_choice_belongs_to_one_use():
    from pipeline.transforms.strategy.action_values import action_values

    source = card('Device', 'Artifact', '{X}, {T}: Draw a card.')
    graph = deck((source, packet(activate(dict(BASE, mana='{X}', events=[_UNITS[0][1]])))))
    assert not graph.gaps
    (price,) = graph.payment_components
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    facts = {'activation_id': 'one', 'actor': 'you'}
    choice = action_values(graph, price, actor='you', identity='one', chosen_x=1)
    move = Observation('draw-a-card', dict(facts, object='you'), {}, announcement=choice)
    for actor, identity, x, local, together in (
        ('you', 'one', 1, True, True),
        ('you', 'two', 1, False, False),
        ('opponent', 'one', 1, False, False),
        ('you', 'one', 2, True, False),
        ('you', 'one', 1, True, True),
    ):
        offer = action_values(graph, price, actor=actor, identity=identity, chosen_x=x)
        fee = Observation(
            'became-tapped',
            dict(facts, object=price.object_id, tapped=False),
            {},
            producer_key=price.key,
            announcement=offer,
        )
        assert graph.bind_pending(price, fee)[0] is local
        assert graph.replace_pending(price, fee, []).permitted is local
        assert graph.replace_pending(draw, move, [], payments=[fee]).permitted is together


@pytest.mark.skipif(not CANONICAL, reason='Uses the canonical activation contract')
@pytest.mark.parametrize(
    'other,role,reusable',
    [
        ('permanent-sacrificed', 'chosen', False),
        ('permanent-sacrificed', 'self', False),
        ('became-tapped', 'chosen', True),
    ],
)
@pytest.mark.parametrize('reverse', [True, False])
def test_two_material_payments(other, role, reusable, reverse):
    """Each object can move only once, even if both components qualify individually."""
    units = {(unit[1]['event'], unit[2]): unit for unit in _UNITS}
    first = units['permanent-returned', 'chosen']
    second = units[other, role]
    if reverse:
        first, second = second, first
    source = card('Device', 'Artifact Creature', f'{first[0]}, {second[0]}: Draw a card.')
    graph = deck((source, packet(activate(dict(BASE, events=[first[1], second[1]])))))
    assert not graph.gaps
    a, b = graph.payment_components
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    objects = {'0': source, 'other': {'type_line': 'Creature'}}
    use = {'activation_id': 'use', 'actor': 'you'}
    result = Observation('draw-a-card', dict(use, object='you'), objects)
    for participant, expected in (('other', True), ('0', reusable), ('other', True)):
        # When a component requires the source, vary the other selection.
        ids = (participant, '0') if second[2] == 'self' else ('0', participant)
        payments = [
            Observation(unit[1]['event'], dict(use | unit[3], object=who), objects, producer_key=p.key)
            for p, unit, who in ((a, first, ids[0]), (b, second, ids[1]))
        ]
        assert all(graph.bind_pending(edge, item)[0] is True for edge, item in zip((a, b), payments, strict=True))
        for order in (payments, payments[::-1]):
            outcome = graph.replace_pending(draw, result, [], payments=order)
            assert outcome.permitted is expected
            assert bool(outcome.observed and outcome.observed.completed) is expected
