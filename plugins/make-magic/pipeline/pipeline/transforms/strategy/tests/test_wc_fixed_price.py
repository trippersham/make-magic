"""A fixed component must stay fixed even if the payer omits its redundant count."""

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, OBJ, card, packet, ref
from pipeline.transforms.strategy.tests.test_cost_events import BASE, PUT, TAP
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, effect
from pipeline.transforms.strategy.tests.test_wc_payment_contract import activate

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Requires the canonical direct contract')
GRAVE = dict(OBJ, controller='you', zone='graveyard', fragment='t:creature')
FIELD = dict(GRAVE, zone='battlefield')
LIFE = {'event': 'life-loss-drain', 'subject': ref('you'), 'quantity': 2}


@pytest.mark.parametrize(
    'missing',
    [
        'exile a creature card from your graveyard',
        "return a creature you control to its owner's hand",
        'remove a charge counter from this artifact',
        'tap an untapped creature you control',
        'discard a card',
        'sacrifice a creature',
        'pay {B}',
    ],
)
def test_a_single_declared_component_must_cover_the_entire_price(missing):
    for rest in ('', f' and {missing}', ''):
        text = f'As an additional cost to cast this spell, pay 2 life{rest}.\nDraw a card.'
        fee = {'id': 'fee', 'line': 1, 'optional': False, 'cost': dict(BASE, events=[LIFE])}
        row = dict(ACTION, kind='spell', line=2, participants=[], additional=fee, effects=[effect(DRAW)])
        graph = deck((card('Offering', 'Instant', text, mana_cost='{G}'), packet(row)))
        assert bool(graph.gaps) is bool(rest)
        assert bool(graph.payment_components) is (not rest)
        assert bool(graph.select(Selector(0, 'draw-a-card'))) is (not rest)


@pytest.mark.parametrize(
    ('price', 'operation', 'context', 'conflict'),
    [
        ('{T}', TAP, {'tapped': False, 'origin': 'battlefield', 'object_controller': 'you'}, {'tapped': True}),
        ('{T}', TAP, {}, {'object_controller': 'opponent'}),
        ('{T}', TAP, {}, {'origin': 'hand'}),
        (
            'Remove a charge counter from this artifact',
            dict(PUT, event='counter-removed', counter_kind='charge', quantity=None),
            {'counter_kind': 'charge', 'origin': 'battlefield', 'object_controller': 'you'},
            {'counter_kind': 'age'},
        ),
        (
            'Exile this card from your graveyard',
            {'event': 'card-exiled', 'subject': ref('self'), 'origin': 'graveyard'},
            {'object_owner': 'you', 'origin': 'graveyard'},
            {'object_owner': 'opponent'},
        ),
        (
            'Exile a creature card from your graveyard',
            {'event': 'card-exiled', 'subject': GRAVE, 'quantity': None},
            {'object_owner': 'you', 'origin': 'graveyard'},
            {'object_owner': 'opponent'},
        ),
        (
            "Return a creature you control to its owner's hand",
            {'event': 'permanent-returned', 'subject': FIELD, 'quantity': None},
            {'object_controller': 'you', 'origin': 'battlefield'},
            {'object_controller': 'opponent'},
        ),
    ],
)
def test_one_proven_participant_cannot_pay_zero_or_twice(price, operation, context, conflict):
    source = card('Engine', 'Artifact', f'{price}: Draw a card.')
    graph = deck((source, packet(activate(dict(BASE, events=[operation])))))
    assert not graph.gaps
    (component,) = graph.payment_components
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    port = component.output
    assert port
    objects = {component.object_id: {'type_line': 'Artifact'}, 'selected': {'type_line': 'Creature'}}
    chosen = component.object_id if port.subject == 'self' else 'selected'
    recipient = Observation('draw-a-card', {'actor': 'you', 'object': 'you'}, objects)
    for delta, want in (
        ({}, True),
        ({'quantity': 0}, False),
        ({'quantity': 2}, False),
        (conflict, False),
        ({'quantity': 1}, True),
    ):
        facts = dict(actor='you', object=chosen, **context) | delta
        proposed = Observation(port.event, facts, objects, producer_key=component.key)
        assert graph.bind_pending(component, proposed)[0] is want
        out = graph.replace_pending(draw, recipient, [], payments=[proposed])
        assert out.permitted is want
        assert bool(out.observed and out.observed.completed) is want
