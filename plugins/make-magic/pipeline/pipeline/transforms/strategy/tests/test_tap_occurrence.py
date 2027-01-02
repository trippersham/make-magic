"""An allowed instruction need not change the permanent or reach its listener."""

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import ACT, DRAW, TRIGGER, card, packet, ref, trigger
from pipeline.transforms.strategy.tests.test_cost_events import BASE
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, effect
from pipeline.transforms.strategy.tests.test_wc_payment_contract import activate


@pytest.mark.parametrize(('event', 'desired'), [('became-tapped', True), ('untap', False)])
def test_tap_instruction_and_occurrence(monkeypatch, event, desired):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    cost = dict(BASE, mana='{U}')
    result = effect(event=event, subject=ref('self'), optional=False)
    if CANONICAL:
        action = activate(cost, result)
        listener = dict(ACTION, kind='triggered', participants=[], created_by=None, missing_trigger=None)
    else:
        action = dict(ACT, cost=cost, effects=[result])
        listener = TRIGGER
    body = card('Body', 'Creature', '{U}: Tap this creature.' if desired else '{U}: Untap this creature.')
    watch = card('Listener', 'Enchantment', 'Whenever a creature becomes tapped, draw a card.')
    heard = dict(listener, triggers=[trigger('became-tapped', fragment='t:creature')], effects=[effect(DRAW)])
    graph = deck((body, packet(action)), (watch, packet(heard)))
    (edge,) = graph.select(Selector(0, event))
    (draw,) = graph.select(Selector(1, 'draw-a-card'))

    def resolve(**fields):
        facts = {'actor': 'you', 'object': '0', 'object_controller': 'you', 'origin': 'battlefield'}
        return graph.replace_pending(edge, Observation(event, facts | fields, {'0': body}), ())

    assert resolve().permitted is True
    changed = resolve(tapped=not desired)
    assert changed.permitted is True and changed.observed and changed.observed.completed
    assert changed.observed.event == event and changed.observed.facts['object'] == '0'
    if desired:
        assert any(path.source is edge and path.target is draw for path in graph.traverse().paths)
        assert graph.matches_outcome(draw, changed) is True
    assert resolve(tapped=desired, source='foreign').permitted is False
    same = resolve(tapped=desired)
    assert same.permitted is True and same.observed is None
    assert graph.matches_outcome(draw, same) is False
    for prior in (None, int(desired)):
        unknown = resolve(tapped=prior)
        assert unknown.permitted is True and unknown.observed is None and unknown.status == 'unknown'
        if desired:
            assert graph.matches_outcome(draw, unknown) is None
