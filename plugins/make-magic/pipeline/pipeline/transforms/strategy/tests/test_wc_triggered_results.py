"""Bind a proposed keyword boost or graveyard result to the incoming occurrence."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.ability_events import StatChangeResult
from pipeline.transforms.strategy.ability_restrictions import RestrictionFacts
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.keyword_rules import KeywordUse
from pipeline.transforms.strategy.tests.test_ability_compiler import BASE, TRIGGER, card, packet, ref, trigger
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, effect

MOVE = 'recursion-from-graveyard'
SHUFFLE = 'library-shuffled'
BOOST = 'power-toughness-changed'


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def prowess():
    use = KeywordUse(name='prowess', clause='Prowess')
    body = card('Monastery Swiftspear', 'Creature — Human Monk', 'Prowess')
    graph = deck((body, packet(keywords=[dict(BASE, keyword=use.model_dump(exclude_none=CANONICAL))])))
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, BOOST))
    return graph, edge


def test_prowess_has_one_signed_self_change_with_its_own_duration():
    graph, edge = prowess()
    result = edge.printed_result
    assert isinstance(result, StatChangeResult)
    assert (result.delta.power, result.delta.toughness, result.delta.per) == (1, 1, None)
    assert result.restrictions == edge.restrictions
    for cleanup, expected in [(False, True), (True, False), (None, None), (False, True)]:
        facts = RestrictionFacts(edge.source_id, edge.object_id, cleanup_reached=cleanup)
        assert graph.check_restrictions(edge, facts).possible is expected
        assert graph.check_restrictions(edge, replace(facts, holder='rival')).possible is False


def test_prowess_needs_a_noncreature_cast_by_its_controller_on_each_offer():
    graph, edge = prowess()
    facts = {'object': 'spell', 'actor': 'you'}
    cast = Observation('spell-cast', facts, {'spell': {'type_line': 'Instant'}})
    change = Observation(BOOST, {'object': '0', 'actor': 'you'}, {'0': graph.cards[0]})
    for incoming, expected in [
        (cast, True),
        (replace(cast, event='spell-copied'), False),
        (replace(cast, objects={'spell': {'type_line': 'Artifact Creature'}}), False),
        (replace(cast, facts=dict(facts, actor='opponent')), False),
        (replace(cast, objects={}), None),
        (None, None),
        (cast, True),
    ]:
        outcome = graph.replace_pending(edge, replace(change, trigger=incoming), ())
        assert outcome.permitted is expected
        if expected:
            assert outcome.observed and outcome.observed.trigger is incoming


def shuffle_card(name):
    text = "When this creature is put into a graveyard from anywhere, shuffle it into its owner's library."
    put = effect(event=MOVE, destination='library', tapped=None, subject=ref('trigger'), optional=False)
    shuffle = effect(event=SHUFFLE, subject=ref('trigger', via='owner'), optional=False)
    entry = trigger('card-enters-graveyard', subject='self')
    base = (
        dict(ACTION, kind='triggered', participants=[], created_by=None, missing_trigger=None)
        if CANONICAL
        else dict(TRIGGER, moves_library=True)
    )
    return card(name, 'Creature — Elemental Incarnation', text), packet(
        dict(base, triggers=[entry], effects=[put, shuffle])
    )


@pytest.mark.parametrize('event', [MOVE, SHUFFLE])
def test_each_graveyard_result_needs_the_right_arrival_even_if_the_card_has_left(event):
    graph = deck(shuffle_card('Dread'), shuffle_card('Purity'))
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, event))
    cards = {str(i): c for i, c in enumerate(graph.cards)}
    facts = {
        'actor': 'you',
        'object': '0',
        'object_owner': 'you',
        'origin': 'battlefield',
        'object_controller_before_move': 'opponent',
    }
    arrival = Observation('card-enters-graveyard', facts, cards)
    result: dict = {'actor': 'you', 'object': 'you'}
    if event == MOVE:
        result.update(object='0', origin='graveyard', destination='library', object_owner='you', token=False)
    for incoming, expected in [
        (arrival, True),
        (replace(arrival, facts=dict(facts, object='1')), False),
        (replace(arrival, event='card-exiled'), False),
        (replace(arrival, facts=dict(facts, object_owner='opponent')), False),
        (replace(arrival, facts=dict(facts, actor='opponent')), False),
        (replace(arrival, facts=dict(facts, object=None)), None),
        (None, None),
        (arrival, True),
    ]:
        offer = Observation(event, result, cards, trigger=incoming)
        assert graph.replace_pending(edge, offer, ()).permitted is expected
    if event == MOVE:
        result['origin'] = 'exile'
    pending = Observation(event, result, cards, {'0': {'zone': 'exile'}}, trigger=arrival)
    assert graph.replace_pending(edge, pending, ()).permitted is (event == SHUFFLE)
