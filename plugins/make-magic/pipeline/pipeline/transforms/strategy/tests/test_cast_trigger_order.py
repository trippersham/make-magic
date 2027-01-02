"""One cast can supply an earlier triggered offer without establishing either outcome."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member, ParticipantEvidence
from pipeline.transforms.strategy.tests.test_ability_compiler import card, packet
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_linked_token_controller import CREATOR, LEVELER, leveler
from pipeline.transforms.strategy.tests.test_wc_default_roles import declaration
from pipeline.transforms.strategy.tests.test_wc_flying_block import BRUNA, GISELA
from pipeline.transforms.strategy.tests.test_wc_return_continuity import proposal, return_action


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def test_brunas_offer_precedes_only_the_spell_that_triggered_it():
    text, action = return_action()
    graph = deck(
        (card(BRUNA['name'], BRUNA['type_line'], text), declaration(action)),
        (card(GISELA['name'], GISELA['type_line']), packet()),
    )
    (edge,) = graph.select(Selector(0, 'recursion-from-graveyard'))
    target = Member('selected', 'object', 1, owner='Ada', zone='graveyard', token=False)
    pending = proposal(graph, edge, target)
    cast = pending.trigger
    assert cast
    facts = dict(pending.facts, stack_identity='offer', cast_id='cast')

    def offer(incoming: Observation | None = cast, **changes):
        return graph.replace_pending(edge, replace(pending, facts=facts | changes, trigger=incoming), ())

    result = offer()
    assert result.permitted and edge.optional
    assert result.precedes_spell_resolution('cast') is True
    assert result.precedes_spell_resolution('recast') is False
    assert result.precedes_spell_resolution(None) is None
    assert offer(None).precedes_spell_resolution('cast') is None
    assert offer(replace(cast, facts=dict(cast.facts, cast_id=None))).precedes_spell_resolution('cast') is None
    assert offer(replace(cast, facts=dict(cast.facts, object='1'))).precedes_spell_resolution('cast') is False
    assert offer(replace(cast, action=edge.source_id._replace(occurrence=2))).precedes_spell_resolution('cast') is False
    assert offer(cast_id='recast').precedes_spell_resolution('cast') is False
    assert offer(stack_identity=None).precedes_spell_resolution('cast') is None
    assert offer(stack_identity='cast').precedes_spell_resolution('cast') is False
    # The order survives a missing resolution snapshot. No return is established.
    uncertain = graph.replace_pending(edge, replace(pending, facts=facts, resolution=None), ())
    assert uncertain.observed is None
    assert uncertain.precedes_spell_resolution('cast') is True
    assert offer().precedes_spell_resolution('cast') is True


def test_levelers_attack_route_cannot_borrow_its_cast_order():
    doc = declaration(*leveler(CREATOR)['abilities'])
    graph = deck((LEVELER, doc), (card('Rock', 'Artifact'), packet()))
    (cast,) = graph.select(Selector(0, 'permanent-destroyed', trigger='spell-cast'))
    (attack,) = graph.select(Selector(0, 'permanent-destroyed', trigger='creature-attacks'))
    assert cast.source_id == attack.source_id and cast.key != attack.key
    incoming = Observation('spell-cast', {'object': '0', 'actor': 'you', 'cast_id': 'cast'}, {'0': LEVELER})
    target = Member('1', 'object', 1, zone='battlefield', controller='Ada', owner='Ada')
    facts = {'object': '1', 'actor': 'you', 'origin': 'battlefield', 'stack_identity': 'destroy'}
    objects = {'1': graph.cards[1]}

    def destroy(edge):
        proof = ParticipantEvidence(edge, {'target_1': (target,)}, {}, 'Ada')
        pending = Observation('permanent-destroyed', facts, objects, objects, trigger=incoming, participants=proof)
        return graph.replace_pending(edge, pending, ())

    offer = destroy(cast)
    assert offer.permitted and offer.precedes_spell_resolution('cast') is True
    assert destroy(attack).precedes_spell_resolution('cast') is False
    sibling = replace(offer.proposed, producer_key=attack.key)
    assert replace(offer, proposed=sibling).precedes_spell_resolution('cast') is False
    assert replace(offer, producer=replace(cast)).precedes_spell_resolution('cast') is False
    assert offer.precedes_spell_resolution('cast') is True
