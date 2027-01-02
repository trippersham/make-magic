"""Printed price and resolving token count share the same bound cast."""

import json
from dataclasses import replace

import pytest

from pipeline.transforms.strategy import card_extraction as author
from pipeline.transforms.strategy.action_values import action_values
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.tests.test_ability_compiler import MAKE, SPELL, SPIRIT, archived_packet, card
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

pytestmark = pytest.mark.skipif(not CANONICAL, reason='canonical source and quantity contract')


def test_source_cost_is_intrinsic_and_bound_to_its_face():
    face = card('Secure the Wastes', 'Instant', 'Create X 1/1 white Warrior creature tokens.', mana_cost='{X}{W}')
    data = author.card_input({**face, 'deck': 'ignored'})
    assert data['mana_cost'] == '{X}{W}' and 'deck' not in data
    assert json.loads(author.ability_prompt(data).split('Card data:\n')[-1]) == data
    assert author.fingerprint(data) != author.fingerprint(author.card_input(dict(face, mana_cost='{W}')))
    pair = card(
        'Spikefield Hazard // Spikefield Cave',
        'Instant // Land',
        card_faces=[{'name': 'Spikefield Hazard', 'mana_cost': '{R}'}, {'name': 'Spikefield Cave', 'mana_cost': ''}],
    )
    front = author.card_input(pair)
    assert front['face_mana_costs'] == {'Spikefield Hazard': '{R}', 'Spikefield Cave': ''}
    assert 'mana_cost' not in front
    author.CardSource.model_validate(front)


def creation(name, cost, color, symbol, subtype):
    source = card(
        name,
        'Instant' if symbol == 'W' else 'Sorcery',
        f'Create X 1/1 {color} {subtype} creature tokens.',
        mana_cost=cost,
    )
    effect = dict(MAKE, definition='group_token', quantity={'from': 'action', 'property': 'effective_x'})
    template = dict(SPIRIT, type_line=f'Token Creature — {subtype}', colors=[symbol])
    declaration = archived_packet(
        dict(SPELL, effects=[effect]), tokens=[{'definition': 'group_token', 'token': template}]
    )
    return source, declaration


def test_x_tokens_consume_their_own_cast_and_never_trust_a_proposed_total():
    graph = deck(
        creation('Secure the Wastes', '{X}{W}', 'white', 'W', 'Warrior'),
        creation('Goblin Offensive', '{X}{1}{R}{R}', 'red', 'R', 'Goblin'),
    )
    assert not graph.gaps
    first, second = [e for e in graph.abilities if e.output and e.output.event == 'token-created']
    for edge, other in ((first, second), (second, first)):
        use = action_values(graph, edge, identity='cast', actor='you', chosen_x=3)
        facts = {'object': 'new', 'actor': 'you', 'cast_id': 'cast', 'token': True}
        pending = Observation('token-created', facts, {}, action=edge.source_id, announcement=use)
        valid, bound = graph.bind_pending(edge, pending)
        assert valid and bound.facts['amount'] == 3
        assert graph.replace_pending(edge, replace(pending, facts=dict(facts, amount=1)), ()).permitted is False
        for invalid in (
            replace(pending, announcement=None),
            replace(pending, facts=dict(facts, cast_id='another')),
            replace(pending, announcement=action_values(graph, other, identity='cast', actor='you', chosen_x=3)),
        ):
            assert graph.replace_pending(edge, invalid, ()).permitted is not True
        zero = action_values(graph, edge, identity='cast', actor='you', chosen_x=0)
        assert graph.bind_pending(edge, replace(pending, announcement=zero))[1].facts['amount'] == 0
