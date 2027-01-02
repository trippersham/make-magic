"""A response only rules out results of the stack object it actually countered."""

from dataclasses import replace

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import RESULT, SPELL, card, ref
from pipeline.transforms.strategy.tests.test_combat_evidence import packet
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_stack_movement import ABILITY, EACH


def test_counter_and_proposal_disjointness():
    source = card('Clear', 'Instant', 'Counter all abilities.')
    group = named('pending', eligible=ABILITY, count=EACH)
    counter = dict(RESULT, event='ability-countered', subject=ref('pending'), unrestricted=True, optional=False)
    graph = deck((source, packet(dict(SPELL, targets=[group], effects=[counter]))))
    (edge,) = graph.select(Selector(0, 'ability-countered'))
    facts = {'object': 'first', 'kind': 'ability', 'origin': 'stack'}

    def respond(**changed):
        return graph.replace_pending(edge, Observation('ability-countered', facts | changed, {}), ())

    answer = respond()
    assert answer.observed and answer.observed.completed
    assert answer.excludes_resolution('first') is True
    assert answer.excludes_resolution('other') is False
    assert answer.excludes_resolution(None) is None
    assert respond(origin='hand').excludes_resolution('first') is False
    assert respond(origin=None).excludes_resolution('first') is None
    for forged in (
        replace(answer.observed, completed=False),
        replace(answer.observed, facts=dict(facts, object='other')),
        replace(answer.observed, producer_key=None),
    ):
        assert replace(answer, observed=forged).excludes_resolution('first') is None
    assert answer.excludes_resolution('first') is True


def test_counter_can_exclude_a_result_without_undoing_the_activation_cost():
    import pytest

    from pipeline.transforms.strategy.graph_builder import CANONICAL
    from pipeline.transforms.strategy.tests.test_cost_events import BASE, TAP
    from pipeline.transforms.strategy.tests.test_wc_payment_contract import activate

    if not CANONICAL:
        pytest.skip('Canonical activation prices')
    group = named('pending', eligible=ABILITY, count=EACH)
    effect = dict(RESULT, event='ability-countered', subject=ref('pending'), unrestricted=True, optional=False)
    stop = card('Clear', 'Instant', 'Counter all abilities.'), packet(dict(SPELL, targets=[group], effects=[effect]))
    ledger = card('Ledger', 'Artifact', '{1}, {T}: Draw a card.')
    graph = deck(stop, (ledger, packet(activate(dict(BASE, mana='{1}', events=[TAP])))))
    (edge,) = graph.select(Selector(0, 'ability-countered'))
    (draw,) = graph.select(Selector(1, 'draw-a-card'))
    (payment,) = graph.payment_components
    tap = Observation(
        'became-tapped',
        {
            'activation_id': 'use',
            'source': '1',
            'object': '1',
            'actor': 'you',
            'object_controller': 'you',
            'origin': 'battlefield',
            'tapped': False,
        },
        {'1': ledger},
        producer_key=payment.key,
    )
    response = graph.replace_pending(
        edge, Observation('ability-countered', {'object': 'use', 'kind': 'ability', 'origin': 'stack'}, {}), ()
    )
    proposal = Observation('draw-a-card', {'actor': 'you', 'object': 'you'}, {})

    def offer(**extra):
        return graph.replace_pending(draw, replace(proposal, facts=proposal.facts | extra), (), counter=response)

    assert graph.replace_pending(payment, tap, ()).observed
    assert offer(stack_identity='use').status == 'rejected'
    assert offer(stack_identity='another').observed
    assert offer().permitted is None
    assert offer(stack_identity='use').observed is None
    with pytest.raises(ValueError, match='payment'):
        graph.replace_pending(payment, tap, (), counter=response)
    with pytest.raises(ValueError, match='belong'):
        graph.replace_pending(draw, proposal, (), counter=replace(response, producer=replace(edge)))
    assert graph.replace_pending(payment, tap, ()).observed
