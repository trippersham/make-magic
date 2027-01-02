"""Check intrinsic activation windows on real card actions and their independent siblings."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.ability_restrictions import RestrictionFacts
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.tests.test_ability_compiler import BASE, packet
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_linked_token_controller import CREATOR, LEVELER, leveler
from pipeline.transforms.strategy.tests.test_wc_default_roles import declaration
from pipeline.transforms.strategy.tests.test_wc_land import BROOD, extra
from pipeline.transforms.strategy.tests.test_wc_specialized_discovery import chandra, foundry

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Uses canonical direct card declarations')


@pytest.fixture(scope='module')
def graph():
    """Keep the attack and cast triggers alongside the graveyard activation."""
    triggers = declaration(*leveler(CREATOR)['abilities'])
    keywords = [
        dict(BASE, keyword={'name': 'trample', 'clause': 'Trample'}),
        dict(BASE, line=3, keyword={'name': 'unearth', 'clause': 'Unearth {8}'}),
    ]
    level = packet(*triggers.abilities, keywords=keywords)
    board = deck(extra(BROOD), chandra(), (LEVELER, level), foundry())
    assert not board.gaps
    return board


@pytest.mark.parametrize('position,line', [(0, 1), (1, 1), (1, 2), (1, 3), (2, 3)])
def test_activation_window_on_every_branch(graph, position, line):
    edges = [e for e in graph.abilities if e.position == position and e.line == line and e.holder is None]
    assert edges and all(e.kind in ('activated', 'loyalty') for e in edges)
    for edge in edges:
        facts = RestrictionFacts(edge.source_id, edge.object_id, 'A', 'A', 'A', True, True)

        def allowed(source=edge, base=facts, /, **changes):
            return graph.check_restrictions(source, replace(base, **changes)).possible

        assert allowed() is True
        for field, bad in (('priority', 'B'), ('turn_player', 'B'), ('main_phase', False), ('empty_stack', False)):
            assert allowed(**{field: bad}) is False
            assert allowed(**{field: None}) is None
        assert allowed(holder='other') is False
        assert allowed(controller=None) is None
        assert graph.check_restrictions(edge, RestrictionFacts(edge.source_id, edge.object_id)).possible is None
        assert allowed(priority=None, empty_stack=False) is False
        assert allowed() is True


def test_static_bands_and_independent_trigger_and_token_actions(graph):
    others = [e for e in graph.abilities if e.position == 2 and (e.kind == 'triggered' or e.holder)]
    assert {e.kind for e in others} >= {'triggered', 'activated'}
    for edge in others:
        facts = RestrictionFacts(edge.source_id, edge.object_id, 'A', 'B', 'B', False, False)
        assert graph.check_restrictions(edge, facts).possible is True
    for line, threshold in ((2, 3), (3, 8)):
        (grant,) = (e for e in graph.abilities if e.position == 0 and e.line == line)
        facts = RestrictionFacts(grant.source_id, grant.object_id, charge_counters=threshold)
        assert graph.check_restrictions(grant, facts).possible is True
        assert graph.check_restrictions(grant, replace(facts, charge_counters=threshold - 1)).possible is False


def test_explicit_activation_window_does_not_restrict_another_tap_on_the_same_artifact(graph):
    taps = [e for e in graph.abilities if e.position == 3 and e.output and e.output.event == 'became-tapped']
    assert {e.line for e in taps} == {1, 2}
    for edge in taps:
        facts = RestrictionFacts(edge.source_id, edge.object_id, 'A', 'A', 'A', True, False)
        assert graph.check_restrictions(edge, facts).possible is (edge.line == 1)


def test_station_charge_availability_is_independent_of_the_activation_window(graph):
    (station,) = (e for e in graph.abilities if e.position == 0 and e.output and e.output.event == 'ability-activated')
    for count in (0, 8):
        band = RestrictionFacts(station.source_id, station.object_id, charge_counters=count)
        assert graph.check_restrictions(station, band).possible is True
        assert graph.check_restrictions(station, replace(band, priority='A')).possible is None
        assert graph.check_restrictions(station, replace(band, empty_stack=False)).possible is False
