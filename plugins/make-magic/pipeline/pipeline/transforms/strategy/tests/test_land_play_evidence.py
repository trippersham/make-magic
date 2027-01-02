"""Separate ordinary land play timing, the printed grant and the resulting entry."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.ability_restrictions import RestrictionFacts, TurnUses
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.regulation_discovery import LandRegulation
from pipeline.transforms.strategy.tests.test_ability_compiler import card, packet
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck


@pytest.mark.skipif(not CANONICAL, reason='Requires bound land regulations')
def test_land_use_checks_the_window_without_changing_access_or_capacity():
    from pipeline.transforms.strategy.tests.test_wc_land import BROOD, CHANI, DESERT, PLAY, extra, facts, hazezon

    graph = deck(hazezon(), extra(CHANI), extra(BROOD))
    assert not graph.gaps
    routes = graph.discover_regulations(PLAY)
    roles = ['allow-origin', 'additional-plays', 'additional-plays']
    for route, role in zip(routes, roles, strict=True):
        assert isinstance(route, LandRegulation) and route.role == role
        edge = route.edge
        use = RestrictionFacts(edge.source_id, edge.object_id, 'p', 'p', 'p', True, True, charge_counters=3)
        for change, expected in [
            ({}, True),
            ({'priority': 'q'}, False),
            ({'turn_player': 'q'}, False),
            ({'main_phase': False}, False),
            ({'empty_stack': False}, False),
            ({'holder': 'other'}, False),
            ({'priority': None}, None),
            ({'main_phase': None}, None),
            ({'empty_stack': None}, None),
            ({'main_phase': 1}, None),
            ({'controller': 'either'}, None),
            ({'priority': None, 'empty_stack': False}, False),
            ({'charge_counters': 2, 'priority': None}, False if edge.card == BROOD else None),
            # Uses of one permission cannot establish the player's total on this board.
            ({'turn': 't', 'uses': TurnUses(edge.source_id, 't', 1)}, True),
        ]:
            assert graph.check_restrictions(edge, replace(use, **change)).possible is expected
        # Checking the continuous grant alone needs no action window.
        assert route.evaluate(graph, PLAY, DESERT, facts(route), charge_counters=3) is True
        assert graph.check_restrictions(edge, use).possible is True


@pytest.mark.skipif(not CANONICAL, reason='Requires bound land regulations')
def test_only_the_land_operation_receives_the_play_window():
    from pipeline.transforms.strategy.tests.test_wc_land import PLAY, oracle

    graph = deck(oracle())
    allowance, top = graph.discover_regulations(PLAY)
    (display,) = [p for p in graph.provisions if p.line == 2]
    for edge, expected in [(allowance.edge, False), (top.edge, False), (display.edge, True)]:
        use = RestrictionFacts(edge.source_id, edge.object_id, 'p', 'p', 'p', True, False)
        assert graph.check_restrictions(edge, use).possible is expected


def test_native_land_play_excludes_cast_without_changing_entry_listeners(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    graph = deck((card('Forest', 'Basic Land — Forest'), packet()))
    (port,) = [p for _, p in graph.native if p.event == 'land-enters-battlefield']
    base = {'actor': 'you', 'source': '0', 'object': '0', 'origin': 'hand'}
    for change, expected in [
        ({}, True),
        ({'cast': False}, True),
        ({'cast': True}, False),
        ({'cast': 0}, None),
        ({'cast': False, 'origin': 'graveyard'}, False),
        ({'cast': False, 'destination': 'hand'}, False),
        ({'cast': False}, True),
    ]:
        move = Observation(port.event, base | change, {'0': graph.cards[0]})
        assert move.check(port, holder='0', producer=True) is expected
    listener = Observation(port.event, base | {'cast': True}, {'0': graph.cards[0]})
    assert listener.check(port, holder='0') is True
