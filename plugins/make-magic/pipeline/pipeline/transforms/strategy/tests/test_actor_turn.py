"""An intervening condition rechecks the same tapper or caster at resolution."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.ability_restrictions import RestrictionFacts
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.tests.test_ability_compiler import MAKE, SPIRIT, TOKEN, card, packet, ref, trigger
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, effect

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical action restrictions')

OFF = {
    'kind': 'actor-off-turn',
    'clause': "if it's not that player's turn",
    'condition': 'event.actor != event.turn_player',
}
TRIGGER = dict(ACTION, kind='triggered', participants=[], created_by=None, missing_trigger=None)


def glory(*rules):
    source = card(
        'Price of Glory',
        'Enchantment',
        "Whenever a player taps a land for mana, if it's not that player's turn, destroy that land.",
    )
    tap = {'fragment': '', 'slot': 'object', 'snapshot': 'objects', 'condition': 'event.tapped_for_mana'}
    land = trigger('mana-produced', actor='either', fragment='t:land', guards=[tap])
    destroy = effect(event='permanent-destroyed', subject=ref('trigger'))
    action = dict(TRIGGER, conditions=[OFF['clause']], requires=list(rules), triggers=[land], effects=[destroy])
    return deck((source, packet(action)))


def test_same_tapper_at_both_checks_on_every_departure():
    graph = glory(OFF)
    assert not graph.gaps
    assert {e.output.event for e in graph.abilities if e.output} == {
        'permanent-destroyed',
        'permanent-dies',
        'permanent-leaves-battlefield',
    }
    tap = Observation(
        'mana-produced', {'actor': 'B', 'object': 'land', 'tapped_for_mana': True}, {'land': {'type_line': 'Land'}}
    )
    for edge in graph.abilities:
        assert edge.relation == 'same'
        facts = RestrictionFacts(edge.source_id, edge.object_id, 'A', 'A', trigger=tap, turn_player_at_resolution='A')
        for changes, heard, possible in [
            ({}, True, True),
            ({'controller': 'B'}, True, True),
            ({'turn_player': 'B'}, False, False),
            ({'turn_player_at_resolution': 'B'}, True, False),
            ({'turn_player_at_resolution': None}, True, None),
            ({'turn_player': None}, None, None),
            ({'turn_player': 'opponent'}, None, None),
            ({'turn_player': None, 'turn_player_at_resolution': 'B'}, None, False),
            ({'holder': 'other'}, False, False),
            ({'trigger': None}, None, None),
            ({'trigger': replace(tap, event='spell-cast')}, False, False),
            ({'trigger': replace(tap, action=edge.source_id._replace(line=2))}, False, False),
            ({'trigger': replace(tap, action=edge.source_id._replace(occurrence=True))}, False, False),
            ({'trigger': replace(tap, objects={'land': {'type_line': 'Artifact'}})}, False, False),
        ]:
            result = graph.check_restrictions(edge, replace(facts, **changes))
            assert result.at_trigger is heard and result.possible is possible
        for change, expected in [
            ({'actor': 'A'}, False),
            ({'actor': None}, None),
            ({'actor': 'either'}, None),
            ({'actor': 'opponent'}, None),
            ({'actor': 'you'}, None),
            ({'actor': 'player'}, None),
            ({'actor': ' opponent '}, None),
            ({'actor': True}, None),
            ({'origin': 'graveyard'}, False),
            ({'object': None}, None),
            ({'tapped_for_mana': False}, False),
            ({'tapped_for_mana': None}, None),
        ]:
            witness = replace(tap, facts=tap.facts | change)
            result = graph.check_restrictions(edge, replace(facts, trigger=witness))
            assert result.at_trigger is result.possible is expected


def test_intervening_comparison_needs_its_clause_and_both_seats():
    archived = glory()
    assert archived.abilities and all(not e.restrictions for e in archived.abilities)
    for rules in [
        (OFF, OFF),
        (dict(OFF, clause="that player's turn"),),
        (dict(OFF, condition='event.own_turn'),),
        (dict(OFF, condition='event.actor == event.turn_player'),),
        (dict(OFF, condition='true || event.actor != event.turn_player'),),
    ]:
        graph = glory(*rules)
        assert graph.gaps and not graph.abilities


def test_march_of_the_world_ooze_checks_the_opposing_caster_even_on_another_opponents_turn():
    source = card(
        'March of the World Ooze',
        'Enchantment',
        "Whenever an opponent casts a spell, if it's not their turn, you create a 3/3 green Elephant creature token.",
    )
    token = dict(SPIRIT, type_line='Token Creature — Elephant', colors=['G'], power=3, toughness=3)
    make = effect(MAKE, quantity=1, definition='elephant', subject=dict(TOKEN, controller='you'))
    rule = dict(OFF, clause="if it's not their turn")
    action = dict(
        TRIGGER,
        triggers=[trigger('spell-cast', actor='opponent')],
        conditions=[rule['clause']],
        requires=[rule],
        effects=[make],
    )
    graph = deck((source, packet(action, tokens=[{'definition': 'elephant', 'token': token}])))
    assert not graph.gaps
    (edge,) = graph.abilities
    assert edge.output and edge.output.event == 'token-created'
    cast = Observation('spell-cast', {'object': 'spell', 'actor': 'opponent', 'caster': 'B'}, {})
    facts = RestrictionFacts(
        edge.source_id, edge.object_id, 'A', 'C', opponents=('B', 'C'), trigger=cast, turn_player_at_resolution='C'
    )
    for change, expected in [
        ({}, True),
        ({'actor': 'you'}, False),
        ({'caster': 'A'}, False),
        ({'caster': 'C'}, False),
        ({'caster': 'D'}, False),
        ({'caster': 'opponent'}, None),
        ({'caster': None}, None),
    ]:
        witness = replace(cast, facts=cast.facts | change)
        result = graph.check_restrictions(edge, replace(facts, trigger=witness))
        assert result.at_trigger is result.possible is expected
    assert graph.check_restrictions(edge, replace(facts, opponents=None)).possible is None
    assert graph.check_restrictions(edge, replace(facts, turn_player_at_resolution='B')).possible is False
