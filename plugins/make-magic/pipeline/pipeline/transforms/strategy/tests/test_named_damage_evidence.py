"""A single named hit keeps its player and permanent receipts separate."""

import pytest

from pipeline.transforms.strategy.action_values import action_values
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, OBJ, card, packet, ref
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_damage_x import GEYSER, X, hit, player
from pipeline.transforms.strategy.tests.test_wc_participant_contract import effect, spell

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical mixed damage results')

PLAYER = {'kind': 'player', 'player': 'either', 'guards': []}
PERMANENT = dict(OBJ, controller='either', zone='battlefield', fragment='t:creature or t:planeswalker or t:battle')
HIT = Selector(0, 'damage-dealt')


def spark(*later, name='hit', amount: int | dict[str, str] = 1, source=None):
    """Use the any-target declaration shared by Spikefield Hazard and Electrodominance."""
    slot = named('victim', targeting=True, eligible={'one_of': {'player': PLAYER, 'permanent': PERMANENT}})
    damage = effect(event='damage-dealt', source=ref('self'), recipient=ref('victim'), amount=amount, result_id=name)
    action = spell([slot], damage)
    action['effects'].extend(later)
    source = source or card('Spark', 'Instant', 'Spark deals 1 damage to any target.')
    return deck((source, packet(action)))


@pytest.mark.parametrize('name', [None, 'hit', 'renamed'])
def test_naming_damage_preserves_both_targets_and_the_selection(name):
    graph = spark(name=name)
    assert not graph.gaps
    (target,) = graph.select(Selector(0, 'became-target'))
    hits = graph.select(HIT)
    assert len(hits) == 2
    links = {}
    for edge in hits:
        assert edge.output and edge.output.amount == 1
        assert edge.result_index == 0
        assert edge.source_id == target.source_id
        links[edge.output.subject] = edge.from_results
    assert links == {'player': (), 'deck': (target.branch,)}


def test_success_accepts_either_hit_without_requiring_both_or_losing_the_reference():
    graph = spark(effect(DRAW, requires=[{'succeeded': 'hit'}]))
    assert not graph.gaps
    hits = graph.select(HIT)
    draws = graph.select(Selector(0, 'draw-a-card'))
    assert len(draws) == len(hits) == 2
    assert {d.after for d in draws} == {(h.branch,) for h in hits}
    assert all(not d.from_results for d in draws)


@pytest.mark.parametrize('success', [True, False])
@pytest.mark.parametrize('event,subject', [('untap', 'deck'), ('draw-a-card', 'player')])
def test_recipient_reuses_only_the_compatible_hit(event, subject, success):
    follow = effect(DRAW) if event == 'draw-a-card' else effect(event=event)
    requires = [{'succeeded': 'hit'}] if success else []
    graph = spark(dict(follow, subject=ref('hit', 'recipient'), requires=requires))
    assert not graph.gaps
    (consumer,) = graph.select(Selector(0, event))
    (supplier,) = graph.select(Selector(0, 'damage-dealt', subject=subject))
    expected = {'subject': (supplier,)}
    if success:
        expected['after'] = (supplier,)
    assert graph.dependency_roles(consumer) == expected


@pytest.mark.parametrize('bad', [ref('hit'), ref('hit', 'source'), ref('absent', 'recipient')])
def test_invalid_reference_does_not_erase_damage_or_supply_a_consumer(bad):
    graph = spark(effect(event='untap', subject=bad))
    assert graph.gaps
    assert len(graph.select(HIT)) == 2
    assert not graph.select(Selector(0, 'untap'))


def test_named_geyser_keeps_cast_x_and_cannot_prove_a_zero_hit():
    graph = spark(name='burn', amount=X, source=GEYSER)
    assert not graph.gaps
    edge = player(graph)
    for chosen, permitted in [(3, True), (0, False), (None, None)]:
        use = action_values(graph, edge, identity='one', actor='you', chosen_x=chosen)
        result = graph.replace_pending(edge, hit(use), ())
        assert result.permitted is permitted
        if permitted:
            assert result.observed and result.observed.facts['amount'] == 3
        else:
            assert result.observed is None


def test_missing_success_or_an_incompatible_kind_never_borrows_a_hit():
    graph = spark(
        effect(DRAW, requires=[{'succeeded': 'absent'}]),
        effect(event='ability-activated', subject=ref('hit', 'recipient')),
    )
    assert graph.gaps
    assert len(graph.select(HIT)) == 2
    assert not graph.select(Selector(0, 'draw-a-card'))
    assert not graph.select(Selector(0, 'ability-activated'))


def test_a_duplicate_name_cannot_supply_either_arm():
    graph = spark(effect(DRAW, result_id='hit'), effect(event='untap', subject=ref('hit', 'recipient')))
    assert graph.gaps
    assert not graph.select(HIT)
    assert not graph.select(Selector(0, 'draw-a-card'))
    assert not graph.select(Selector(0, 'untap'))
