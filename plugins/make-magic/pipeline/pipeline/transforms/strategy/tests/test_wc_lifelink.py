"""CR 702.15 and 120.3f. Only damage by this holder supplies its lifelink gain."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import lifelink
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.keyword_rules import KeywordUse
from pipeline.transforms.strategy.tests.test_ability_compiler import BASE, card, packet, watcher
from pipeline.transforms.strategy.tests.test_damage_rules import damage, events, proposed, shield, torment, vigor
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_pending_replacement import modifier


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def printed():
    use = KeywordUse(name='lifelink', clause='Lifelink')
    return card('Dealer', 'Creature', 'Lifelink'), packet(keywords=[dict(BASE, keyword=use.model_dump())])


def shield_one():
    return modifier(
        'Shield',
        'Prevent the next 1 damage that would be dealt to a creature.',
        damage(fragment='t:creature'),
        shield(amount=1),
    )


def hit(**changes):
    pending = proposed(**({'amount': 2, 'dealer_owner': 'opponent', 'source': 'other'} | changes))
    return replace(pending, objects={'0': {'type_line': 'Creature'}, 'body': {'type_line': 'Creature'}})


def test_gain_follows_only_the_surviving_hit_and_its_controller():
    graph = deck(printed(), shield_one(), vigor(), torment(), watcher('lifegain', subject='player'))
    assert not graph.gaps
    (keyword,) = graph.traverse().with_property('lifelink')
    (listener,) = graph.select(Selector(4, 'draw-a-card'))
    one, all_damage, no_gain, *_ = graph.modifiers
    pending = hit()
    assert not keyword.output and not keyword.trigger
    for modifiers, expected, heard in [
        ([], [('lifegain', None, 2)], True),
        ([one], [('damage-prevented', None, 1), ('lifegain', None, 1)], True),
        ([all_damage], [('damage-prevented', None, 2), ('counter-placed', '+1/+1', 2)], False),
        ([no_gain], [], False),
        ([], [('lifegain', None, 2)], True),
    ]:
        result = lifelink.resolve(graph, keyword, pending, modifiers)
        assert events(result) == expected
        assert graph.matches_outcome(listener, result) is heard
        if result.observed:
            assert result.observed.facts['lifelink_key'] == keyword.key
            if heard:
                gain = result.consequences[-1]
                assert gain.trigger is result.observed and gain.completed
                assert gain.facts['actor'] == gain.facts['object'] == 'you'
        else:
            assert result.status == 'prevented'
    hidden = hit(preventable=None)
    unknown = lifelink.resolve(graph, keyword, hidden, [one])
    assert unknown.status == 'unknown' and not unknown.consequences
    assert graph.matches_outcome(listener, unknown) is None
    assert 'lifelink' not in pending.facts


def test_only_explicit_absence_of_a_controller_allows_the_owner_to_gain():
    graph = deck(printed())
    (keyword,) = graph.traverse().with_property('lifelink')
    pending = hit(dealer_controller=None, dealer_zone='graveyard')
    assert lifelink.resolve(graph, keyword, pending, []).status == 'unknown'
    result = lifelink.resolve(graph, keyword, pending, [], uncontrolled=True)
    (gain,) = result.consequences
    assert result.observed and result.observed.facts['dealer_controller'] is None
    assert gain.facts['actor'] == gain.facts['object'] == 'opponent'
    missing = replace(pending, facts=dict(pending.facts, dealer_owner=None))
    assert lifelink.resolve(graph, keyword, missing, [], uncontrolled=True).status == 'unknown'
    with pytest.raises(ValueError):
        lifelink.resolve(graph, keyword, hit(), [], uncontrolled=True)


def test_copies_cannot_lend_their_property_or_another_graphs_receipt():
    graph = deck(printed(), printed())
    first, second = graph.traverse().with_property('lifelink')
    pending = replace(hit(combat=True, dealer='1', source='0'), event='combat-damage-dealt')
    for edge in (second, first, second):
        result = lifelink.resolve(graph, edge, pending, [])
        assert result.observed and result.observed.completed
        assert events(result) == ([('lifegain', None, 2)] if edge is second else [])
    foreign = deck(printed()).traverse().with_property('lifelink')[0]
    for bad in (foreign, replace(first)):
        with pytest.raises(ValueError):
            lifelink.resolve(graph, bad, pending, [])


@pytest.mark.parametrize(
    'changes,status',
    [
        ({'amount': None}, 'unknown'),
        ({'dealer': None}, 'unknown'),
        ({'amount': 0}, 'rejected'),
        ({'amount': True}, 'rejected'),
    ],
)
def test_missing_or_invalid_damage_cannot_supply_a_gain(changes, status):
    graph = deck(printed())
    (edge,) = graph.traverse().with_property('lifelink')
    pending = hit()
    result = lifelink.resolve(graph, edge, replace(pending, facts=pending.facts | changes), [])
    assert result.status == status and not result.consequences


def test_non_damage_and_conflicting_property_facts_cannot_supply_a_gain():
    graph = deck(printed(), vigor())
    (edge,) = graph.traverse().with_property('lifelink')
    pending = hit()
    for invalid in (replace(pending, event='life-loss-drain'), replace(pending, completed=True)):
        assert lifelink.resolve(graph, edge, invalid, []).status == 'rejected'

    with pytest.raises(ValueError):
        lifelink.resolve(graph, graph.modifiers[0], pending, [])
    for changed in (hit(lifelink=True), hit(lifelink=False), hit(lifelink_key=edge.key), hit(dealer_uncontrolled=True)):
        with pytest.raises(ValueError):
            lifelink.resolve(graph, edge, changed, [])
    result = lifelink.resolve(graph, edge, hit(dealer_controller='opponent', dealer_owner='you'), [])
    (gain,) = result.consequences
    assert gain.facts['actor'] == 'opponent'
