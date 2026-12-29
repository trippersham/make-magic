"""Cleave changes the cited instructions, preserving restrictions on each remaining operation."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.cleave_rules import Cleave
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_cleave import LAND, OTHER, check, proposal
from pipeline.transforms.strategy.tests.test_wc_cleave_success import linked
from pipeline.transforms.strategy.tests.test_wc_immediate_destination import HAND


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def guarded(index, *guards, keep=''):
    source, doc = linked(1, 2, keep=keep)
    wire = doc.model_dump(by_alias=True)
    wire['abilities'][0]['effects'][index]['guards'] = list(guards)
    graph = deck((source, Extraction.model_validate(wire)))
    assert not graph.gaps
    (rule,) = graph.discover_regulations(proposal())
    assert isinstance(rule, Cleave)
    return graph, rule


@pytest.mark.parametrize(
    'condition, expected',
    [
        ('event.destination == "hand" && event.origin == "library" && !event.token', True),
        ('event.destination == "exile"', False),
        ('event.actor == "opponent"', False),
        ('candidate.owner == actor.identity && event.object == candidate.identity', True),
        ('candidate.owner != actor.identity', False),
        ('event.amount > 0', None),
        ('event.amount > 0 && event.destination == "exile"', False),
    ],
)
def test_move_guards_apply_on_both_routes_only_after_a_find(condition, expected):
    graph, rule = guarded(2, HAND, dict(HAND, condition=condition))
    assert check(graph, rule, LAND) is expected
    assert check(graph, rule, OTHER, elected=True) is expected
    assert check(graph, rule, None) is True
    assert check(graph, rule, OTHER, elected=True, moved=('wrong',)) is False


def test_move_filter_uses_the_selected_card_at_the_requested_snapshot():
    creature = dict(HAND, fragment='t:creature', snapshot='resolution')
    graph, rule = guarded(2, creature)
    assert check(graph, rule, OTHER, elected=True) is True
    assert check(graph, rule, LAND, elected=True) is False
    assert check(graph, rule, replace(OTHER, resolution=None), elected=True) is None
    graph, rule = guarded(2, dict(creature, snapshot='objects'))
    assert check(graph, rule, OTHER, elected=True) is None


def test_only_a_bracketed_reveal_loses_its_guard_on_election():
    guard = dict(HAND, condition='event.actor == "opponent"')
    graph, rule = guarded(1, guard)
    assert check(graph, rule, LAND) is False
    assert check(graph, rule, OTHER, elected=True) is True
    assert check(graph, rule, None) is True
    graph, rule = guarded(1, guard, keep='card-revealed')
    assert check(graph, rule, OTHER, elected=True, revealed=('C',)) is False
    graph, rule = guarded(1, dict(HAND, condition='event.actor == "you"'), keep='card-revealed')
    assert check(graph, rule, OTHER, elected=True, revealed=('C',)) is True


@pytest.mark.parametrize('condition,expected', [('event.actor == "opponent"', False), ('event.amount > 0', None)])
def test_searcher_guards_survive_election_and_an_empty_find(condition, expected):
    graph, rule = guarded(0, dict(HAND, condition=condition))
    assert check(graph, rule, LAND) is expected
    assert check(graph, rule, OTHER, elected=True) is expected
    assert check(graph, rule, None) is expected


@pytest.mark.parametrize(
    'use, change, elected',
    [
        ('reveal', {'origin': 'graveyard'}, True),
        ('reveal', {'actor': 'opponent'}, True),
        ('move', {'actor': 'opponent'}, False),
    ],
)
def test_each_use_checks_its_own_projected_actor_and_zone(use, change, elected):
    graph, rule = guarded(2)
    edge = getattr(rule, use)
    output = type(edge.output).model_validate(edge.output.model_dump() | change)
    altered = tuple(replace(e, output=output) if e is edge else e for e in graph.abilities)
    changed = replace(graph, abilities=altered)
    (current,) = changed.discover_regulations(proposal())
    assert check(changed, current, LAND) is False
    assert check(changed, current, OTHER, elected=True) is elected
    assert check(graph, rule, LAND) is True


def test_side_labels_cannot_identify_the_found_object():
    graph, rule = guarded(2, HAND)
    for label in ('you', 'opponent', 'player', 'either'):
        assert check(graph, rule, replace(LAND, identity=label)) is None
        assert check(graph, rule, replace(OTHER, identity=label), elected=True) is None
    assert check(graph, rule, LAND) is True


def test_missing_projected_guard_cannot_turn_a_restriction_into_permission():
    graph, rule = guarded(2, dict(HAND, condition='event.destination == "exile"'))
    assert rule.move.output
    bare = replace(rule.move, output=rule.move.output.model_copy(update={'guards': []}))
    changed = replace(graph, abilities=tuple(bare if e is rule.move else e for e in graph.abilities))
    assert not changed.discover_regulations(proposal())
    assert check(graph, rule, LAND) is False


def test_move_uses_the_real_holder_and_card_even_if_member_facts_name_other_roles():
    guard = dict(HAND, condition='candidate.identity != source.identity && candidate.owner == actor.identity')
    graph, rule = guarded(2, guard)
    wrong = {'source': 'C', 'object': '0', 'actor': 'opponent', 'object_owner': 'opponent', 'destination': 'exile'}
    assert check(graph, rule, replace(OTHER, facts=wrong), elected=True) is True
    assert check(graph, rule, replace(OTHER, identity=rule.edge.object_id), elected=True) is False
    assert check(graph, rule, replace(OTHER, owner='Bob'), controller='Bob', elected=True) is True
    assert check(graph, rule, replace(OTHER, owner=None), elected=True) is None


def test_missing_identity_cannot_mask_a_contradiction_on_the_move():
    card = replace(OTHER, identity=None)
    graph, rule = guarded(2, HAND)
    assert check(graph, rule, card, elected=True) is None
    graph, rule = guarded(2, dict(HAND, condition='event.destination == "exile"'))
    assert check(graph, rule, card, elected=True) is False


def test_found_guard_uses_the_library_facts_even_when_the_quality_is_removed():
    source, doc = linked()
    wire = doc.model_dump(by_alias=True)
    found = wire['abilities'][0]['effects'][0]['found']
    found['guards'].append(dict(HAND, condition='event.origin == "library" && !event.token'))
    graph = deck((source, Extraction.model_validate(wire)))
    (rule,) = graph.discover_regulations(proposal())
    assert check(graph, rule, LAND) is True
    assert check(graph, rule, OTHER, elected=True) is True
    assert check(graph, rule, replace(OTHER, token=None), elected=True) is None
    assert check(graph, rule, replace(OTHER, token=True), elected=True) is False


def test_only_the_candidate_supplies_object_characteristics_for_a_move_guard():
    from pipeline.transforms.strategy.tests.test_ability_compiler import card, packet

    source, doc = linked()
    wire = doc.model_dump(by_alias=True)
    move = wire['abilities'][0]['effects'][2]
    move['guards'] = [dict(HAND, fragment='t:creature', condition='source.identity != candidate.identity')]
    graph = deck((source, Extraction.model_validate(wire)), (card('Visitor', 'Creature'), packet()))
    (rule,) = graph.discover_regulations(proposal())
    assert check(graph, rule, replace(OTHER, position=1), elected=True) is True
    assert check(graph, rule, replace(OTHER, position=0), elected=True) is False
    assert check(graph, rule, replace(OTHER, position=2), elected=True) is False
    assert check(graph, rule, replace(OTHER, position=1), elected=True) is True
