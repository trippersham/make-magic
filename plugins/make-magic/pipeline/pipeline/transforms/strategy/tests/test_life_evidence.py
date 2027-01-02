"""A possible life change and a positive amount on a completed change answer different questions."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector, observe
from pipeline.transforms.strategy.tests import test_damage_rules as damage
from pipeline.transforms.strategy.tests.test_ability_compiler import archived_packet, card, packet, ref, trigger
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


def life_reader(event):
    verb = 'lose' if event == LOSS else 'gain'
    source = card('Reader', 'Creature', f'Whenever you {verb} life, draw that many cards.')
    read = effect(event='draw-a-card', subject=ref('you'), quantity=AMOUNT)
    return listener(source, trigger(event, subject='player'), read)


def check_draw(graph, change, player, expected, amount=None):
    """Both the direct quantity query and the pending draw must use the same receipt."""
    (draw,) = graph.select(Selector(1, 'draw-a-card'))
    proposal = outcome(draw, change, actor='you', object=player)
    proof = graph.trigger_quantity(draw, change, proposal, actor=player)
    result = graph.replace_pending(draw, proposal, ())
    assert (proof.possible, result.permitted) == (expected, expected)
    assert proof.amount == amount
    if expected:
        assert result.observed and result.observed.facts['amount'] == amount
    else:
        assert result.observed is None


def test_opponents_damage_loss_cannot_pay_for_your_draw():
    hit = effect(event='damage-dealt', source=ref('self'), recipient=dict(damage.YOU, player='opponent'), amount=3)
    source = card('Spark', 'Instant', 'Spark deals 3 damage to each opponent.'), packet(spell([], hit))
    graph = deck(source, life_reader(LOSS))
    (producer,) = graph.select(Selector(0, 'damage-dealt'))
    pending = damage.proposed(player=True, actor='opponent', object='them')
    (loss,) = graph.replace_pending(producer, pending, ()).consequences
    check_draw(graph, replace(loss, facts=dict(loss.facts, actor='you', object='me')), 'me', False)


@pytest.fixture
def spark(monkeypatch):
    # Spark uses the archived spell declaration. Migrate only that fixture for the canonical builder.
    monkeypatch.setattr(damage, 'packet', archived_packet)
    return damage.spark


@pytest.mark.parametrize(
    'fields, expected',
    [
        ({'object': 'other'}, False),
        ({'victim_type': 'creature', 'object': 'body'}, False),
        ({'dealer': 'other'}, False),
        ({'source': 'other', 'dealer': 'other'}, False),
        ({'infect': True}, False),
        ({'amount': 1}, False),
        ({'amount': None}, None),
        ({'dealer': None}, None),
    ],
)
def test_damage_loss_requires_the_matching_hit(spark, fields, expected):
    graph, edge = spark(life_reader(LOSS), player=True)
    result = graph.replace_pending(edge, damage.proposed(player=True), ())
    (loss,) = result.consequences
    parent = result.observed
    assert parent and loss.trigger is parent
    check_draw(graph, loss, 'me', True, 3)
    changed = replace(parent, facts=parent.facts | fields)
    check_draw(graph, replace(loss, trigger=changed), 'me', expected)


def test_damage_loss_cannot_borrow_another_cause(spark):
    graph, edge = spark(life_reader(LOSS), player=True)
    (draw,) = graph.select(Selector(1, 'draw-a-card'))
    result = graph.replace_pending(edge, damage.proposed(player=True), ())
    (loss,) = result.consequences
    assert result.observed
    check_draw(graph, replace(loss, trigger=replace(result.observed, cause=draw.source_id)), 'me', False)


def test_damage_loss_cannot_inflate_the_hit(spark):
    graph, edge = spark(life_reader(LOSS), player=True)
    (loss,) = graph.replace_pending(edge, damage.proposed(player=True), ()).consequences
    check_draw(graph, replace(loss, facts=dict(loss.facts, amount=7)), 'me', False)


def test_external_damage_cannot_transfer_its_loss(spark):
    graph, _ = spark(life_reader(LOSS), player=True)
    (loss,) = graph.external_damage(damage.proposed(player=True), ()).consequences
    check_draw(graph, loss, 'me', True, 3)
    check_draw(graph, replace(loss, facts=dict(loss.facts, object='other')), 'other', False)


def test_damage_loss_cannot_borrow_an_equal_second_hit(spark):
    graph, edge = spark(life_reader(LOSS), player=True)
    first = graph.replace_pending(edge, damage.proposed(player=True), ())
    second = graph.replace_pending(edge, damage.proposed(player=True), ())
    (loss,) = first.consequences
    check_draw(graph, replace(loss, trigger=second.observed), 'me', False)


def test_lifelink_draw_uses_the_gain_after_both_damage_and_life_replacements(spark):
    prevention = 'Prevent the next 1 damage that would be dealt to a creature.'
    rule = modifier(1, prevention, damage.damage(fragment='t:creature'), 'prevent', amount=1, result=None)
    shield = card('Shield', 'Enchantment', prevention), packet(rule)
    clause = 'If you would gain life, you gain twice that much life instead.'
    boost = modifier(1, clause, trigger(GAIN, subject='player')['match'], 'multiply', factor=2)
    boon = card('Boon Reflection', 'Enchantment', clause), packet(boost)
    graph, edge = spark(life_reader(GAIN), shield, boon)
    result = graph.replace_pending(edge, damage.proposed(lifelink=True), graph.modifiers)
    assert result.observed and result.observed.facts['amount'] == 2
    gain = result.consequences[-1]
    check_draw(graph, gain, 'you', True, 4)
    check_draw(graph, replace(gain, facts=dict(gain.facts, amount=2)), 'you', False)


@pytest.mark.parametrize('fields', [{'lifelink': False}, {'dealer_controller': 'opponent'}])
def test_damage_cannot_supply_gain_without_lifelink_for_that_player(spark, fields):
    graph, edge = spark(life_reader(GAIN))
    result = graph.replace_pending(edge, damage.proposed(lifelink=True), ())
    (gain,) = result.consequences
    assert result.observed
    changed = replace(result.observed, facts=result.observed.facts | fields)
    check_draw(graph, replace(gain, trigger=changed), 'you', False)


def test_lifelink_gain_follows_the_dealers_identified_controller(spark):
    graph, edge = spark(life_reader(GAIN))
    pending = damage.proposed(lifelink=True, dealer_controller_id='me')
    (gain,) = graph.replace_pending(edge, pending, ()).consequences
    check_draw(graph, gain, 'me', True, 3)
    check_draw(graph, replace(gain, facts=dict(gain.facts, object='other')), 'other', False)


@pytest.mark.parametrize('fields, expected', [({'dealer': 'another'}, False), ({'amount': None}, None)])
def test_supplied_loss_needs_a_consistent_compiled_hit(spark, fields, expected):
    graph, edge = spark(life_reader(LOSS), player=True)
    hit = replace(damage.proposed(player=True), completed=True, producer_key=edge.key, cause=edge.source_id)
    loss = Observation(
        LOSS,
        {'actor': 'you', 'object': 'me', 'amount': 3},
        {},
        completed=True,
        producer_key=edge.key,
        cause=edge.source_id,
        trigger=hit,
    )
    check_draw(graph, loss, 'me', True, 3)
    changed = replace(hit, facts=hit.facts | fields)
    check_draw(graph, replace(loss, trigger=changed), 'me', expected)


def test_changed_dealer_on_the_original_hit_cannot_supply_loss(spark):
    graph, edge = spark(life_reader(LOSS), player=True)
    result = graph.replace_pending(edge, damage.proposed(player=True), ())
    (loss,) = result.consequences
    assert result.observed
    result.observed.facts['dealer'] = 'another'
    check_draw(graph, loss, 'me', False)
