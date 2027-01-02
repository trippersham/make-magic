"""A per-player life change uses the resolving action, never the total lost by a group."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.action_values import action_values
from pipeline.transforms.strategy.event_evidence import CastPaymentTotal, Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.provision_x import Resolution
from pipeline.transforms.strategy.tests.test_ability_compiler import card, packet, ref, trigger
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_modify_x import TEXT, native
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, PRICE, effect, spell
from pipeline.transforms.strategy.tests.test_wc_quantity_binding import multiplier, upgrade

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical action quantities')
X = {'from': 'action', 'property': 'effective_x'}
EXACT = {'kind': 'exact', 'amount': X}
LOSS = 'life-loss-drain'
GAIN = 'lifegain'


def exsanguinate():
    text = 'Each opponent loses X life. You gain life equal to the life lost this way.'
    source = card('Exsanguinate', 'Sorcery', text, mana_cost='{X}{B}{B}')
    players = named(
        'opponents', eligible={'kind': 'player', 'player': 'opponent', 'guards': []}, count={'kind': 'each'}
    )
    loss = effect(event=LOSS, subject=ref('opponents'), result_id='life_lost', quantity=EXACT, optional=False)
    gain = effect(
        event=GAIN,
        subject=ref('you'),
        conditions=['equal to the life lost this way'],
        requires=[{'succeeded': 'life_lost'}],
        quantity=None,
        optional=False,
    )
    action = spell([players], loss)
    action['effects'].append(gain)
    return source, packet(action, unsupported=[{'line': 1, 'reason': 'Sum of actual life losses unavailable.'}])


def test_each_loss_reads_effective_x_but_the_linked_gain_has_no_total():
    listener = upgrade(multiplier())
    listener['triggers'] = [trigger('spell-cast', fragment='t:sorcery')]
    source = card('Test listener', 'Enchantment', TEXT.replace('a permanent', 'a sorcery'))
    graph = deck(exsanguinate(), (source, packet(listener)))
    (loss,) = graph.select(Selector(0, LOSS))
    (gain,) = graph.select(Selector(0, GAIN))
    assert graph.requires(gain) == (loss,)
    assert loss.quantity is gain.quantity is None
    assert [(gap.position, gap.lines) for gap in graph.gaps] == [(0, (1,))]
    assert graph.propose_counts((loss, True, 3)).possible is None
    (modifier,) = graph.provisions
    proof = Resolution(modifier, native(graph, 0), 'one', 'you')
    use = action_values(graph, loss, identity='one', actor='you', chosen_x=3, resolved=(proof,))
    facts = {'object': 'opponent', 'actor': 'opponent', 'cast_id': 'one', 'caster': 'you'}
    pending = Observation(LOSS, facts, {}, announcement=use)
    outcome = graph.replace_pending(loss, pending, ())
    assert outcome.observed and outcome.observed.facts['amount'] == 6
    assert outcome.observed.facts['actor'] == 'opponent'
    for change in ({'amount': 3}, {'quantity': 5}, {'amount': 6, 'quantity': 7}, {'amount': True}):
        assert graph.bind_pending(loss, replace(pending, facts=facts | change))[0] is False
    unknown = Observation(GAIN, dict(facts, object='you', actor='you'), {}, announcement=use)
    assert graph.bind_pending(gain, unknown)[1].facts.get('amount') is None
    assert graph.replace_pending(gain, unknown, ()).observed is None
    zero = graph.replace_pending(loss, replace(pending, announcement=replace(use, chosen_x=0)), ())
    assert zero.proposed.facts['amount'] == 0 and zero.observed is None


def test_a_supplied_loss_cannot_substitute_for_evidence_of_this_cast():
    graph = deck(exsanguinate())
    (loss,) = graph.select(Selector(0, LOSS))
    use = action_values(graph, loss, identity='one', actor='you', chosen_x=3)
    other = deck(exsanguinate())
    (foreign,) = other.select(Selector(0, LOSS))
    decoy = action_values(other, foreign, identity='one', actor='you', chosen_x=3)
    facts = {'object': 'opponent', 'actor': 'opponent', 'cast_id': 'one', 'caster': 'you', 'amount': 3}
    for announcement, change, expected in (
        (use, {}, True),
        (None, {}, None),
        (decoy, {}, None),
        (replace(use, resolved=None), {}, None),
        (replace(use, chosen_x=None), {}, None),
        (use, {'cast_id': None}, None),
        (use, {'cast_id': 'two'}, False),
        (use, {'caster': None}, None),
        (replace(use, actor='player'), {'caster': 'player'}, None),
        (use, {'caster': 'opponent'}, False),
        (use, {'source_controller': 'opponent'}, False),
        (use, {'actor': 'you', 'object': 'you'}, False),
    ):
        pending = Observation(LOSS, facts | change, {}, announcement=announcement)
        outcome = graph.replace_pending(loss, pending, ())
        assert outcome.permitted is expected, change
        assert bool(outcome.observed) is (expected is True)


def test_a_receipt_or_announcement_for_another_cast_cannot_supply_this_loss():
    graph = deck(exsanguinate(), exsanguinate())
    (loss,) = graph.select(Selector(0, LOSS))
    (other,) = graph.select(Selector(1, LOSS))
    use = action_values(graph, loss, identity='one', actor='alice', chosen_x=2)
    receipt = CastPaymentTotal('one', loss.object_id, 'alice', 4)
    facts = {'object': 'opponent', 'actor': 'opponent', 'cast_id': 'one', 'caster': 'alice'}
    pending = Observation(LOSS, facts, {}, announcement=use, cast_payment=receipt)
    outcome = graph.replace_pending(loss, pending, ())
    assert outcome.observed and outcome.observed.facts['amount'] == 2
    assert graph.bind_pending(other, replace(pending, cast_payment=None))[0] is False
    for wrong in (
        replace(receipt, cast_id='two'),
        replace(receipt, caster='bob'),
        replace(receipt, spell=other.object_id),
    ):
        assert graph.bind_pending(loss, replace(pending, cast_payment=wrong))[0] is False


def test_lifegain_reads_only_its_own_activation():
    source = card('Test artifact', 'Artifact', '{X}: You gain X life.')
    gain = effect(event=GAIN, subject=ref('you'), quantity=EXACT, optional=False)
    row = dict(ACTION, kind='activated', cost=dict(PRICE, mana='{X}'), participants=[], effects=[gain])
    graph = deck((source, packet(row)))
    (edge,) = graph.select(Selector(0, GAIN))
    use = action_values(graph, edge, identity='one', actor='you', chosen_x=4)
    facts = {'actor': 'you', 'object': 'you', 'activation_id': 'one', 'source_controller': 'you'}
    pending = Observation(GAIN, facts, {}, announcement=use)
    outcome = graph.replace_pending(edge, pending, ())
    assert outcome.observed and outcome.observed.facts['amount'] == 4
    for change, expected in (
        ({'activation_id': 'two'}, False),
        ({'activation_id': None, 'cast_id': 'one'}, None),
        ({'source_controller': 'opponent'}, False),
        ({'quantity': 3}, False),
    ):
        assert graph.bind_pending(edge, replace(pending, facts=facts | change))[0] is expected


@pytest.mark.parametrize(
    'event,quantity',
    [
        (GAIN, dict(EXACT, kind='up-to')),
        (GAIN, dict(EXACT, amount=dict(X, property='chosen_x'))),
        (GAIN, dict(EXACT, amount=dict(X, plus=1))),
        ('draw-a-card', EXACT),
        ('mill', EXACT),
    ],
)
def test_unsupported_counts_stay_unavailable(event, quantity):
    source = card('Test spell', 'Sorcery', 'You gain X life.', mana_cost='{X}{W}')
    result = effect(event=event, subject=ref('you'), quantity=quantity, optional=False)
    graph = deck((source, packet(spell([], result))))
    assert graph.gaps and not graph.select(Selector(0, event))


def test_an_unrelated_trigger_cannot_supply_a_resolving_actions_x():
    source = card('Test enchantment', 'Enchantment', 'Whenever you cast a spell, you gain X life.')
    gain = effect(event=GAIN, subject=ref('you'), quantity=EXACT, optional=False)
    row = dict(
        ACTION,
        kind='triggered',
        triggers=[trigger('spell-cast')],
        created_by=None,
        missing_trigger=None,
        participants=[],
        effects=[gain],
    )
    graph = deck((source, packet(row)))
    assert graph.gaps and not graph.select(Selector(0, GAIN))
