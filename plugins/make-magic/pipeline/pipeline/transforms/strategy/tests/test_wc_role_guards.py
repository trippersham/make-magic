"""A symmetric role comparison must still bind exactly the declared participants."""

import pytest

from pipeline.transforms.strategy.graph_observation import Selector, observe
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    DRAW,
    OBJ,
    RESULT,
    TRIGGER,
    card,
    packet,
    ref,
    trigger,
    watcher,
)
from pipeline.transforms.strategy.tests.test_attacking_players import P, Q, attacker, check, guard
from pipeline.transforms.strategy.tests.test_direct_graph import disable_reader
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_player_projection import MEMBERSHIP, PLAYER, rewards

OTHER_LAND = 'event.source != event.object'
SAME_DEFENDER = 'event.trigger_destination == event.attack_target'


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    disable_reader(monkeypatch)


def returned_land(kind='Desert', **changes):
    clause = 'If you returned another Desert this way'
    text = f"When this land enters, return a land you control to its owner's hand. {clause}, draw a card."
    land = dict(OBJ, fragment='t:land', zone='battlefield', destination='hand', controller='you')
    move = dict(RESULT, event='permanent-returned', subject=land, result_id='returned')
    restriction = dict(guard('resolution', OTHER_LAND), fragment='t:desert') | changes
    draw = dict(
        DRAW,
        conditions=[clause],
        after=[ref('returned', 'action')],
        check=[{'participant': ref('returned'), 'guard': restriction}],
    )
    entry = trigger('land-enters-battlefield', subject='self')
    action = dict(TRIGGER, triggers=[entry], moves_library=True, effects=[move, draw])
    return deck(
        (card('Arch', 'Land — Desert', text), packet(action)),
        watcher('draw-a-card', subject='player'),
        (card('Extra', 'Land — ' + kind), packet()),
    )


@pytest.mark.parametrize('condition', ['event.object != event.source', OTHER_LAND])
def test_only_a_distinct_returned_desert_allows_the_draw(condition):
    for kind, status in [('Desert', 'supported'), ('Mountain', 'incompatible'), ('Desert', 'supported')]:
        graph = returned_land(kind, condition=condition)
        assert not graph.gaps
        (move,) = graph.select(Selector(0, 'permanent-returned'))
        (draw,) = graph.select(Selector(0, 'draw-a-card'))
        assert graph.dependencies(draw) == (move,)
        (restriction,) = draw.after_filters
        facts = {'object': 'land', 'source': 'arch'}
        desert = {'land': {'type_line': 'Land — Desert'}}
        assert restriction.check(facts, {}, desert) is True
        assert restriction.check(facts, desert, {}) is None
        assert restriction.check({'object': 'land'}, {}, desert) is None
        result = observe(graph, Selector(0, 'draw-a-card'), Selector(1, 'draw-a-card'), participant='you')
        assert result.status == status
        assert len(result.witnesses) == (1 if kind == 'Desert' else 0)


@pytest.mark.parametrize(
    'changes',
    [
        {'slot': 'source'},
        {'fragment': 't:land'},
        {'condition': 'event.source == event.object'},
        {'condition': 'event.second != event.object'},
        {'condition': f'{OTHER_LAND} && !event.token'},
        {'condition': f'({OTHER_LAND} && event.token) || ({OTHER_LAND} && event.cast)'},
    ],
)
def test_unverified_distinctness_withholds_only_the_draw(changes):
    graph = returned_land(**changes)
    assert graph.gaps and not graph.select(Selector(0, 'draw-a-card'))
    (move,) = graph.select(Selector(0, 'permanent-returned'))
    assert move.output and move.output.fragment == 't:land'


@pytest.mark.parametrize('condition', [MEMBERSHIP['condition'], SAME_DEFENDER])
def test_one_attacker_must_supply_both_the_defender_and_the_rewarded_controller(condition):
    eligible = dict(PLAYER, guards=[dict(MEMBERSHIP, condition=condition)])
    graph = deck(rewards('token-created', id='players', eligible=eligible))
    assert not graph.gaps
    own, other = graph.select(Selector(0, 'token-created'))
    assert not own.unresolved_actor and other.unresolved_actor
    assert check(graph, other, attacker(), uses={(1, 'controller'): ('p',)}) is True
    assert check(graph, other, attacker(), uses={(1, 'controller'): ('q',)}) is False
    rival = attacker('q', identity='b')
    assert check(graph, other, attacker(defender='other'), rival, chosen=(P, Q)) is False
    assert check(graph, other, attacker(), rival, chosen=(P, Q)) is True
    assert check(graph, other, attacker(kind='battle')) is False
    assert check(graph, other, attacker(controller=None)) is None


@pytest.mark.parametrize(
    'guards',
    [
        [dict(MEMBERSHIP, condition=SAME_DEFENDER, snapshot='objects')],
        [dict(MEMBERSHIP, condition=SAME_DEFENDER, slot='source')],
        [dict(MEMBERSHIP, condition=SAME_DEFENDER, fragment='t:creature')],
        [dict(MEMBERSHIP, condition='event.trigger_destination != event.attack_target')],
        [dict(MEMBERSHIP, condition='event.source == event.attack_target')],
        [dict(MEMBERSHIP, condition=f'{SAME_DEFENDER} && event.declared')],
        [dict(MEMBERSHIP, condition=f'({SAME_DEFENDER} && event.declared) || ({SAME_DEFENDER} && event.token)')],
        [MEMBERSHIP, dict(MEMBERSHIP, condition=SAME_DEFENDER)],
    ],
)
def test_only_one_exact_destination_guard_can_supply_an_attacking_opponent(guards):
    graph = deck(rewards('token-created', id='players', eligible=dict(PLAYER, guards=guards)))
    assert graph.gaps
    assert all(edge.result_index != 1 for edge in graph.select(Selector(0, 'token-created')))
