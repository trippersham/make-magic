"""Response checks preserve the targeting event and the spell assigned to a displaced move."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member, ParticipantEvidence
from pipeline.transforms.strategy.tests.test_ability_compiler import card, packet
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_replacement_graph import FORCE
from pipeline.transforms.strategy.tests.test_wc_pending_contract import counterspell, document
from pipeline.transforms.strategy.tests.test_wc_response_shapes import COUNTER, MIXED, responding

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical participants')


@pytest.mark.parametrize('rule,event', [(COUNTER, 'spell-countered'), (MIXED, 'spell-or-ability-countered')])
def test_counter_uses_the_protected_permanent_on_the_selected_spell(rule, event):
    graph = deck((card('Shield', 'Instant', rule['clause']), packet(responding(rule))))
    (edge,) = graph.select(Selector(0, event))
    member = Member('bolt', 'spell', controller='B', zone='stack')
    facts = {
        'object': 'bear',
        'origin': 'battlefield',
        'object_controller': 'A',
        'targeting_kind': 'spell',
        'targeting_source': 'bolt',
        'targeting_controller': 'B',
    }

    def eligible(type_line='Creature', **overrides):
        seen = Observation('became-target', facts | overrides, {'bear': {'type_line': type_line}})
        return graph.participants(
            edge, {'selected': (member,)}, actor='A', stack_identity='acting', context=seen.context()
        ).possible

    assert eligible() is True
    assert eligible(object_controller='B') is False
    assert eligible(object_controller=None) is None
    assert eligible(origin='graveyard') is False
    assert eligible(origin=None) is None
    assert eligible(targeting_source='other') is False
    assert eligible(targeting_kind='ability') is False
    assert eligible(targeting_controller='A') is False
    assert eligible('Land') is (rule is COUNTER)
    assert eligible() is True


def test_displaced_move_binds_the_counter_and_its_own_target():
    graph = deck(
        (card('Force of Negation', 'Instant', FORCE), document(counterspell())),
        (card('Second', 'Instant', FORCE), document(counterspell())),
        (card('Victimize', 'Sorcery'), document()),
    )
    (cause,) = graph.select(Selector(0, 'spell-countered'))
    (other,) = graph.select(Selector(1, 'spell-countered'))
    (move,) = graph.select(Selector(0, 'card-exiled'))
    member = Member('one', 'spell', 2, 'B', 'B', 'stack')
    proof = ParticipantEvidence(cause, {'target': (member,)}, {}, 'A')
    cards = {'one': graph.cards[2], 'two': graph.cards[2]}
    facts = {
        'object': 'one',
        'actor': 'opponent',
        'origin': 'stack',
        'kind': 'spell',
        'is_card': True,
        'stack_identity': 'source',
        'destination': 'exile',
        'counterable': True,
    }

    def accepted(evidence=proof, current=cards, **changes):
        proposal = Observation(
            'card-exiled', facts | changes, cards, current, action=move.source_id, participants=evidence
        )
        return graph.replace_pending(move, proposal, ()).permitted

    assert accepted() is True
    assert accepted(object='two') is False
    assert accepted(object=None) is None
    assert accepted(counterable=False) is False
    assert accepted(replace(proof, edge=other)) is False
    assert accepted(current={'one': {'type_line': 'Creature'}}) is False
    assert accepted(current={'one': {}}) is None
    assert accepted() is True


def test_countered_card_enters_its_owners_graveyard():
    action = counterspell()
    action['effects'] = action['effects'][:1]
    graph = deck(
        (card('Negate', 'Instant', 'Counter target noncreature spell.'), document(action)),
        (card('Victimize', 'Sorcery'), document()),
    )
    (move,) = graph.select(Selector(0, 'card-enters-graveyard'))
    member = Member('one', 'spell', 1, 'B', 'C', 'stack')

    def accepted(owner: str | None = 'C', **changes):
        proof = ParticipantEvidence(move, {'target': (replace(member, owner=owner),)}, {}, 'A')
        facts = {
            'object': 'one',
            'actor': 'C',
            'origin': 'stack',
            'kind': 'spell',
            'is_card': True,
            'stack_identity': 'source',
            'destination': 'graveyard',
        }
        pending = Observation('card-enters-graveyard', facts | changes, {'one': graph.cards[1]}, participants=proof)
        return graph.replace_pending(move, pending, ()).permitted

    assert accepted() is True
    assert accepted(actor='B') is False
    assert accepted(zone_owner='B') is False
    assert accepted(object_owner='B') is False
    assert accepted(owner=None) is None
    assert accepted() is True
