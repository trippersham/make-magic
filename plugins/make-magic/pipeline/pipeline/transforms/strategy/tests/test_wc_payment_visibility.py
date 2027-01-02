"""An activation and its price must use the same election and the supplied payment pool."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import CandidatePool, Member, ParticipantEvidence
from pipeline.transforms.strategy.payment_evidence import bind_activation
from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, card
from pipeline.transforms.strategy.tests.test_contingent_payments import GAIN
from pipeline.transforms.strategy.tests.test_cost_events import BASE, TAP
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_offer_guards import offer
from pipeline.transforms.strategy.tests.test_wc_participant_contract import effect
from pipeline.transforms.strategy.tests.test_wc_payment_contract import SAC, accept, activate

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Requires the canonical direct contract')


def _modal():
    """Two results of a single choice share the price with a different draw mode."""
    choices = {
        'minimum': 1,
        'maximum': 1,
        'repeatable': False,
        'options': [{'id': 'both', 'line': 2, 'cost': None}, {'id': 'draw', 'line': 3, 'cost': None}],
    }
    effects = [
        effect(DRAW, line=2, mode='both'),
        effect(GAIN, line=2, mode='both'),
        effect(DRAW, line=3, mode='draw', quantity=2),
    ]
    source = card('Well', 'Artifact', '{T}: Choose one —\n• Draw a card. You gain 3 life.\n• Draw two cards.')
    doc = accept(dict(activate(dict(BASE, events=[TAP])), choices=choices, effects=effects))
    graph = deck((source, doc), (source, doc))
    assert not graph.gaps
    (price,) = graph.select(Selector(0, 'became-tapped'))
    (draw,) = graph.select(Selector(0, 'draw-a-card', mode='both'))
    (gain,) = graph.select(Selector(0, 'lifegain'))
    (other,) = graph.select(Selector(0, 'draw-a-card', mode='draw'))
    facts = {'actor': 'you', 'activation_id': 'use'}
    tap = Observation(
        'became-tapped',
        dict(facts, object='0', origin='battlefield', object_controller='you', tapped=False),
        {'0': source},
        producer_key=price.key,
    )
    result = Observation('draw-a-card', dict(facts, object='you'), {})
    return graph, (price, tap), (draw, result), (gain, replace(result, event='lifegain')), (other, result)


def test_one_election_can_have_multiple_results_but_cannot_repeat_an_instruction():
    graph, receipt, draw, gain, other = _modal()
    assert graph.bind_pending(*receipt)[0] is True
    assert bind_activation(graph, [receipt, draw, gain])[0] is True
    assert bind_activation(graph, [receipt, other])[0] is True
    assert bind_activation(graph, [receipt, draw, other])[0] is False
    assert bind_activation(graph, [receipt, draw, draw])[0] is False
    assert bind_activation(graph, [receipt])[0] is False


def test_activation_announcement_is_independent_of_the_port_owners_payment_role():
    graph, receipt, draw, gain, _ = _modal()
    price, tap = receipt
    ((owner, port),) = [(e, p) for e, p in graph.supplies if p.event == 'ability-activated' and e.position == 0]
    for choice, expected in [('both', True), ('draw', False), ('foreign', False), (None, None)]:
        called = Observation(port.event, dict(tap.facts, choice=choice, source='0'), tap.objects)
        assert bind_activation(graph, [(owner, called), receipt, draw, gain])[0] is expected
    for choice, expected in [('draw', False), ('both', True)]:
        offered = replace(tap, facts=dict(tap.facts, choice=choice))
        assert graph.replace_pending(*draw, (), payments=(offered,)).permitted is expected
        assert bind_activation(graph, [draw, (price, offered)])[0] is expected


def test_coincident_activation_names_do_not_join_foreign_graphs_holders_or_results():
    graph, receipt, draw, _, other = _modal()
    edge, proposal = draw
    (second,) = graph.select(Selector(1, 'draw-a-card', mode='both'))
    foreign = _modal()[2]
    for wrong in (
        foreign,
        (second, proposal),
        (replace(edge), proposal),
        (edge, replace(proposal, producer_key=other[0].key)),
        (edge, replace(proposal, action=second.source_id)),
        (edge, replace(proposal, facts=dict(proposal.facts, activation_id='second'))),
    ):
        assert bind_activation(graph, [receipt, wrong])[0] is False
    assert bind_activation(graph, [draw, receipt])[0] is True


@pytest.mark.parametrize('route', ['activated', 'contingent'])
def test_only_an_exhaustive_sacrifice_pool_can_refute_a_missing_member(route):
    graph = offer(route, 'a creature')
    (price,) = graph.payment_components
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    body = Member('a', 'object', controller='you', zone='battlefield')
    other = replace(body, identity='b')
    objects = {key: {'type_line': 'Creature'} for key in ('a', 'b')}
    result = Observation('draw-a-card', {'actor': 'you', 'object': 'you'}, objects)
    for group, pool, complete, expected in [
        ((body,), (body,), True, True),
        ((body,), (other,), True, False),
        ((body,), (), True, False),
        ((body,), (), False, True),
        ((), (), True, False),
        ((), (), False, None),
        ((), (body,), True, None),
        ((body,), (replace(body, identity=None),), True, None),
    ]:
        evidence = ParticipantEvidence(
            price, {'object': group}, {'object': CandidatePool(pool, complete=complete)}, 'you'
        )
        fee = Observation(SAC, {'actor': 'you'}, objects, producer_key=price.key, participants=evidence)
        assert graph.bind_pending(price, fee)[0] is expected
        assert graph.replace_pending(draw, result, (), payments=(fee,)).permitted is expected


def test_a_complete_singleton_cannot_cover_a_two_creature_price():
    graph = offer('activated', 'two creatures', count=2)
    (price,) = graph.payment_components
    body = Member('a', 'object', controller='you', zone='battlefield')
    objects = {'a': {'type_line': 'Creature'}}
    for complete, expected in [(False, None), (True, False)]:
        pool = CandidatePool((body,), complete=complete)
        proof = ParticipantEvidence(price, {'object': (body,)}, {'object': pool}, 'you')
        fee = Observation(SAC, {'actor': 'you'}, objects, producer_key=price.key, participants=proof)
        assert graph.bind_pending(price, fee)[0] is expected
