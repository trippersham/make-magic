"""Preserve the declared scope when a native port specializes a permanent's face."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, TRIGGER, card, packet, trigger
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_default_roles import declaration
from pipeline.transforms.strategy.tests.test_wc_target_eligibility import property_card


@pytest.mark.parametrize('types', ['Creature', 'Artifact'])
def test_generic_self_entry_keeps_the_actual_entrant_and_does_not_widen_a_typed_listener(monkeypatch, types):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    generic = 'permanent-enters-battlefield'
    typed = 'creature-enters-battlefield' if types == 'Creature' else 'artifact-enters'

    def watcher(name, event):
        source = card(name, types, 'When this permanent enters, draw a card.')
        action = dict(TRIGGER, triggers=[trigger(event, subject='self')], effects=[DRAW])
        return source, declaration(action)

    graph = deck(watcher('One', generic), watcher('Two', typed))
    (broad,) = graph.select(Selector(0, 'draw-a-card'))
    (specific,) = graph.select(Selector(1, 'draw-a-card'))
    assert broad.trigger and specific.trigger and broad.trigger.event == specific.trigger.event == typed
    for event, face in [(generic, 'Artifact'), ('land-enters-battlefield', 'Land')]:
        incoming = Observation(event, {'actor': 'you', 'object': '0'}, {'0': {'type_line': face}})
        assert incoming.check(broad.trigger, holder='0') is True
        assert incoming.check(broad.trigger, holder='1') is False
        assert incoming.check(specific.trigger, holder='0') is False
        assert incoming.check(broad.trigger, holder='0', producer=True) is False
        assert replace(incoming, objects={}).check(broad.trigger, holder='0') is None
        assert replace(incoming, objects={'0': {'type_line': 'Instant'}}).check(broad.trigger, holder='0') is False
        assert replace(incoming, facts=dict(incoming.facts, actor='opponent')).check(broad.trigger, holder='0') is False
        assert replace(incoming, event='spell-cast').check(broad.trigger, holder='0') is False


@pytest.mark.parametrize('clause', ['Enchant player', 'Enchant creature'])
def test_aura_spell_checks_an_offered_target_count_only_on_cast(monkeypatch, clause):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    graph = deck(property_card('Bond', clause, 'Enchantment — Aura'), (card('Tool', 'Artifact'), packet()))
    for edge, port in graph.native:
        if port.event != 'spell-cast':
            continue
        facts = {'actor': 'you', 'source': edge.object_id, 'object': edge.object_id, 'origin': 'hand'}
        cast = Observation('spell-cast', facts, {})
        assert cast.check(port, holder=edge.object_id, producer=True) is True
        for n, expected in [(1, True), (0, False), (2, False), (None, None), (True, None), (1, True)]:
            proposed = replace(cast, facts=dict(facts, target_count=n))
            assert proposed.check(port, holder=edge.object_id, producer=True) is (
                expected if edge.position == 0 else True
            )
            assert proposed.check(port, holder=edge.object_id) is True
