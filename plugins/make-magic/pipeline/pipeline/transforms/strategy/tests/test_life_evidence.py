"""A possible life change and a positive amount on a completed change answer different questions."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector, observe
from pipeline.transforms.strategy.tests.test_ability_compiler import card, packet, ref, trigger
from pipeline.transforms.strategy.tests.test_attacking_players import guard
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_life_exchange import listener, modifier
from pipeline.transforms.strategy.tests.test_trigger_quantities import outcome
from pipeline.transforms.strategy.tests.test_wc_participant_contract import effect, spell

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical direct author')
LOSS, GAIN = 'life-loss-drain', 'lifegain'
AMOUNT = {'from': 'trigger', 'property': 'amount'}


def pair(event, *, fixed=False, quantity=AMOUNT, guards=(), extra=()):
    """Isolate the loss and draw clauses of The One Ring, Infernal Grasp and Vilis, plus a gain analogue."""
    verb = 'lose' if event == LOSS else 'gain'
    text = f'You {verb} 2 life.' if fixed else f'You {verb} life equal to the number of cards in your hand.'
    change = effect(event=event, subject=ref('you'), quantity=2 if fixed else None)
    source = card('Change', 'Sorcery', text), packet(spell([], change))
    read = effect(event='draw-a-card', subject=ref('you'), quantity=quantity)
    heard = trigger(event, subject='player', guards=list(guards))
    receiver = card('Reader', 'Creature', f'Whenever you {verb} life, draw that many cards.')
    return deck(source, listener(receiver, heard, read), *extra)


@pytest.mark.parametrize('event', [LOSS, GAIN])
def test_missing_life_amount_preserves_discovery_without_completing_the_offer(event):
    graph = pair(event, quantity=None)
    source, target = Selector(0, event), Selector(1, 'draw-a-card')
    assert observe(graph, source, target, participant='you').status == 'supported'
    (change,) = graph.select(source)
    (draw,) = graph.select(target)
    for facts, expected in [({}, None), ({'amount': 0}, False), ({'quantity': 3}, True)]:
        proposal = Observation(event, {'actor': 'you', 'object': 'you', **facts}, {})
        result = graph.replace_pending(change, proposal, ())
        assert graph.matches_outcome(draw, result) is expected
        if expected:
            assert result.observed and result.observed.completed and result.observed.facts['amount'] == 3
        else:
            assert result.observed is None


@pytest.mark.parametrize('event', [LOSS, GAIN])
@pytest.mark.parametrize('fixed', [True, False])
def test_draw_reads_only_the_completed_life_change(event, fixed):
    graph = pair(event, fixed=fixed)
    assert not graph.gaps
    source, target = Selector(0, event), Selector(1, 'draw-a-card')
    assert observe(graph, source, target, participant='you').status == 'supported'
    (change,) = graph.select(source)
    (draw,) = graph.select(target)
    proposal = Observation(event, {'actor': 'you', 'object': 'you'}, {})
    offered = replace(proposal, facts=dict(proposal.facts, amount=3))
    if fixed:
        assert graph.replace_pending(change, offered, ()).status == 'rejected'
    result = graph.replace_pending(change, proposal if fixed else offered, ())
    seen = result.observed
    assert seen and seen.completed and graph.matches_outcome(draw, result) is True
    proposed = outcome(draw, seen, actor='you', object='you')
    expected = 2 if fixed else 3
    proof = graph.trigger_quantity(draw, seen, proposed)
    assert proof.possible is True and proof.amount == expected and proof.trigger is seen
    actual = graph.replace_pending(draw, proposed, ()).observed
    assert actual and actual.facts['amount'] == expected
    assert graph.trigger_quantity(draw, replace(seen), proposed).possible is False
    for other in (replace(seen, producer_key=draw.key), replace(seen, cause=draw.source_id)):
        assert graph.trigger_quantity(draw, other, replace(proposed, trigger=other)).possible is False
    other_player = replace(proposed, facts=dict(proposed.facts, object='someone-else'))
    assert graph.trigger_quantity(draw, seen, other_player).possible is False
    wrong = replace(proposed, facts=dict(proposed.facts, quantity=4))
    assert graph.trigger_quantity(draw, seen, wrong).possible is False
    assert graph.replace_pending(draw, replace(proposed, trigger=result.proposed), ()).observed is None


def test_life_amount_requires_a_matching_player_trigger_and_positive_integer():
    graph = pair(LOSS, guards=[guard('objects', 'event.amount >= 2')])
    assert not graph.gaps
    (draw,) = graph.select(Selector(1, 'draw-a-card'))
    loss = Observation(LOSS, {'actor': 'you', 'object': 'me', 'amount': 3}, {}, completed=True)

    def check(incoming):
        proposed = outcome(draw, incoming, actor='you', object='me')
        return graph.trigger_quantity(draw, incoming, proposed, actor='me')

    assert check(loss).amount == 3
    missing = replace(loss, facts={'actor': 'you', 'object': 'me'})
    assert check(missing).possible is None and check(missing).amount is None
    supplied = outcome(draw, missing, actor='you', object='me', amount=3)
    assert graph.replace_pending(draw, supplied, ()).observed is None
    for bad in (
        replace(loss, completed=False),
        replace(loss, event=GAIN),
        replace(loss, action=draw.source_id._replace(line=7)),
        replace(loss, facts=dict(loss.facts, actor='opponent')),
        replace(loss, facts=dict(loss.facts, object='other')),
        replace(loss, facts=dict(loss.facts, quantity=4)),
        *(replace(loss, facts=dict(loss.facts, amount=n)) for n in (0, -1, 1, True, '3', 3.0)),
    ):
        assert check(bad).possible is False and check(bad).amount is None


def test_draw_uses_the_surviving_gain_after_replacement():
    clause = 'If you would gain life, you gain twice that much life instead.'
    boost = modifier(1, clause, trigger(GAIN, subject='player')['match'], 'multiply', factor=2)
    graph = pair(GAIN, fixed=True, extra=[(card('Boon Reflection', 'Enchantment', clause), packet(boost))])
    assert not graph.gaps
    (change,) = graph.select(Selector(0, GAIN))
    (draw,) = graph.select(Selector(1, 'draw-a-card'))
    gain = Observation(GAIN, {'actor': 'you', 'object': 'you'}, {})
    result = graph.replace_pending(change, gain, graph.modifiers)
    assert result.status == 'modified' and result.proposed.facts['amount'] == 2
    seen = result.observed
    assert seen and seen.facts['amount'] == 4
    proposed = outcome(draw, seen, object='you', actor='you')
    assert graph.trigger_quantity(draw, seen, proposed).amount == 4
    unrelated = replace(
        seen,
        producer_key=draw.key,
        cause=draw.source_id,
        action=draw.source_id,
        facts=dict(seen.facts, source=draw.object_id),
    )
    assert graph.trigger_quantity(draw, unrelated, replace(proposed, trigger=unrelated)).possible is False
