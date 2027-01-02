"""Use real discovery and traversal when comparing two encodings of a relationship."""

import json

import pytest

from pipeline.transforms.strategy.benchmark_continuity import compare_graphs, snapshot
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.regulations import Regulation
from pipeline.transforms.strategy.tests.test_ability_compiler import ACT, DRAW, Cost, packet
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck, ref, search
from pipeline.transforms.strategy.tests.test_wc_immediate_exile import issuer
from pipeline.transforms.strategy.tests.test_wc_regulate_routes import cast, grant, source


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def timing(condition):
    graph = deck(grant('Issuer', timing=condition))
    assert not graph.gaps
    (bound,) = graph.provisions
    (route,) = graph.discover_regulations(cast())
    assert isinstance(route, Regulation)
    assert bound.belongs_to(graph) and bound.rule is route.rule
    assert route.edge is bound.edge and not route.edge.output
    assert graph.discover_regulations(source=bound.edge) == (route,)
    answers = [route.bind(graph, cast(), source(route, turn_player=t)).permits(prior=0) for t in ('a', 'b', None)]
    return graph.traverse(), answers


def test_opposite_timing_rules_cannot_share_proof_on_an_edge_without_event_output():
    before, own = timing('actor == turn_player')
    other, foreign = timing('actor != turn_player')
    restored, again = timing('actor == turn_player')
    assert own == again == [True, False, None]
    assert foreign == [False, True, None]
    original = snapshot(before)
    assert original == snapshot(restored)
    for candidate in (other, json.loads(json.dumps(snapshot(other)))):
        delta = compare_graphs(original, candidate).abilities
        assert delta.lost == delta.gained == (0,)
        assert not delta.matched
    assert compare_graphs(original, restored).abilities.matched == ((0, 0),)
    assert original == snapshot(before)


def test_same_exile_permission_keeps_its_proof_across_renames():
    card, packet_before = issuer()
    raw = packet_before.model_dump_json(by_alias=True)
    # Only these two result names change. Printed references and the grant still identify their actual suppliers.
    renamed = raw.replace('"away"', '"chosen"').replace('"return"', '"leftover"')
    assert raw != renamed
    original = deck((card, packet_before))
    other = deck((card, type(packet_before).model_validate_json(renamed)))
    for graph in (original, other):
        assert not graph.gaps
        (operation,) = graph.provisions
        (exile,) = graph.select(Selector(0, 'card-exiled', line=2))
        assert graph.requires(operation.edge) == (exile,)
    assert not original.provisions[0].belongs_to(other)
    delta = compare_graphs(original.traverse(), other.traverse()).abilities
    assert not delta.lost and not delta.gained
    assert len(delta.matched) == len(original.abilities)


def test_inserting_an_independent_declaration_before_a_search_does_not_replace_its_success_witness():
    card, initial = search([ref('search', 'action')])
    card['oracle_text'] += '\n{T}: Draw a card.'
    draw = dict(ACT, line=2, cost=Cost(tap=True).model_dump(), effects=[DRAW])
    action = initial.abilities[0].model_dump(by_alias=True)
    builds = []
    for order in ((draw, action), (action, draw), (draw, action)):
        graph = deck((card, packet(*order)))
        assert not graph.gaps
        (find,) = graph.select(Selector(0, 'search-library'))
        (move,) = graph.select(Selector(0, 'land-enters-battlefield'))
        (shuffle,) = graph.select(Selector(0, 'library-shuffled'))
        assert graph.dependency_roles(move) == {'subject': (find,)}
        assert graph.dependency_roles(shuffle) == {'after': (find,)}
        assert graph.requires(shuffle) == (find,)
        builds.append(graph.traverse())
    first, alternate, restored = builds
    assert snapshot(first) == snapshot(restored)
    delta = compare_graphs(first, alternate).abilities
    assert not delta.lost and not delta.gained
