"""Two legal casts in isolation need one consistent turn and all applicable restrictions."""

import pytest

from pipeline.transforms.strategy.regulations import compatible_uses
from pipeline.transforms.strategy.tests.test_ability_compiler import card
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_meld import LIMIT, face_document
from pipeline.transforms.strategy.tests.test_wc_regulate_routes import cast, grant, source

CLAUSE = 'Once during each of your turns, you may cast a permanent spell with mana value 2 or less from your graveyard.'


@pytest.mark.parametrize(
    'second_holder, actor, turn_player, with_ban, expected',
    [
        ('A', 'a', 'a', False, False),
        ('B', 'a', 'a', False, True),
        ('B', 'b', 'a', False, False),
        ('B', 'a', None, False, None),
        ('B', 'b', 'b', False, False),
        ('B', 'a', 'a', True, None),
    ],
)
def test_graveyard_grants_share_one_turn(monkeypatch, second_holder, actor, turn_player, with_ban, expected):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    sources = [grant(name, clause=CLAUSE) for name in ('A', 'B')]
    if with_ban:
        # The controller and applicability of this existing prohibition are unknown.
        sources.append((card('Restriction', 'Creature', LIMIT), face_document()))
    graph = deck(*sources)
    assert not graph.gaps
    first = cast(subject='first')
    second = cast(subject='second', actor=actor, origin_player=actor)
    assert len(graph.discover_regulations(first)) == (3 if with_ban else 2)
    a, b = graph.regulations_for(first)
    assert graph.discover_regulations(source=a.edge) == (a,)
    route = a if second_holder == 'A' else b
    one = a.bind(graph, first, source(a, turn_player='a' if turn_player else None))
    two = route.bind(graph, second, source(route, controller=actor, turn_player=turn_player))
    assert one.permits(prior=0) is (True if turn_player else None)
    assert [compatible_uses(graph, order) for order in ([one, two], [two, one])] == [expected, expected]
