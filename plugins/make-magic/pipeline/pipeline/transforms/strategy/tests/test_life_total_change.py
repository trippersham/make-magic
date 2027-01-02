"""CR 119.5. A change of life total uses the same player's resolution snapshot."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import card, packet, trigger
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, effect, spell

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical direct author')


def test_set_life_keeps_totals_and_changes_distinct():
    you = {'kind': 'player', 'player': 'you', 'guards': []}
    setter = effect(event='life-total-set', subject=you, quantity=4)
    draw = effect(event='draw-a-card', subject=you, quantity=1)

    def listener(event, text):
        start = trigger(event, subject='player')
        action = dict(
            ACTION,
            kind='triggered',
            participants=[],
            effects=[draw],
            triggers=[start],
            created_by=None,
            missing_trigger=None,
        )
        return card(text, 'Enchantment', f'Whenever you {text}, draw a card.'), packet(action)

    graph = deck(
        (card('Balance', 'Sorcery', 'Your life total becomes 4.'), packet(spell([], setter))),
        listener('lifegain', 'gain life'),
        listener('life-loss-drain', 'lose life'),
    )
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, 'life-total-set'))
    (gain,) = graph.select(Selector(1, 'draw-a-card'))
    (loss,) = graph.select(Selector(2, 'draw-a-card'))

    def run(before):
        pending = Observation('life-total-set', {'object': 'you', 'actor': 'you'}, {}, resolution=before)
        return graph.replace_pending(edge, pending, ())

    def hears(outcome):
        return graph.matches_outcome(gain, outcome), graph.matches_outcome(loss, outcome)

    for initial, amount, checks in ((11, 7, (False, True)), (-1, 5, (True, False))):
        result = run({'you': {'life': initial}, 'someone': {'life': 4}})
        assert result.observed and result.observed.facts['amount'] == 4
        assert hears(result) == checks
        (change,) = result.consequences
        assert change.facts['amount'] == amount and change.facts['object'] == 'you'
        assert change.completed and change.producer_key == edge.key
        forged = replace(change, facts=change.facts | {'object': 'someone'})
        assert True not in hears(replace(result, consequences=(forged,)))
    missing = Observation('life-total-set', {'actor': 'you'}, {}, resolution={'you': {'life': 4}})
    assert hears(graph.replace_pending(edge, missing, ())) == (None, None)
    equal = run({'you': {'life': 4}})
    assert equal.observed and not equal.consequences and hears(equal) == (False, False)
    for evidence in (None, {'someone': {'life': 7}}, {'you': {'life': True}}):
        assert hears(run(evidence)) == (None, None)


def test_set_needs_its_own_unblocked_trigger_guard():
    from pipeline.transforms.strategy.tests.test_ability_compiler import ref
    from pipeline.transforms.strategy.tests.test_attacking_players import guard
    from pipeline.transforms.strategy.tests.test_combat_entry import unblocked

    condition = guard('objects', 'event.attack_target_kind == "player" && event.attack_target == "p2"')
    heard = trigger('creature-unblocked', subject='self', guards=[condition])
    setter = effect(event='life-total-set', subject=ref('trigger', 'destination'), quantity=1)
    action = dict(
        ACTION,
        kind='triggered',
        participants=[],
        effects=[setter],
        triggers=[heard],
        created_by=None,
        missing_trigger=None,
    )
    text = "Whenever this creature attacks a player and isn't blocked, that player's life total becomes 1."
    graph = deck((card('Rider', 'Creature', text), packet(action)))
    (edge,) = graph.select(Selector(0, 'life-total-set'))
    for player, expected in [('p2', True), ('p3', False), (None, None)]:
        incoming = replace(unblocked(object='0', attack_target=player), objects={'0': graph.cards[0]})
        pending = Observation('life-total-set', {'object': player, 'actor': 'opponent'}, {}, trigger=incoming)
        assert graph.replace_pending(edge, pending, ()).permitted is expected
