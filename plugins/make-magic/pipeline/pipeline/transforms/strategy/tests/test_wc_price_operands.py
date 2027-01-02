"""Evidence supplied for a price, source or target stays local to that occurrence."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import provision_values as values
from pipeline.transforms.strategy.ability_restrictions import RestrictionFacts
from pipeline.transforms.strategy.action_values import action_values
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, TRIGGER, card, packet, trigger
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_granted_price import HENZIE, henzie
from pipeline.transforms.strategy.tests.test_wc_quantity_binding import CHANGE, PRICE, activation, upgrade

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical direct author')


def test_standing_prices_need_their_own_present_issuer():
    graph = deck((HENZIE, packet(*henzie())))
    assert len(graph.provisions) == 2
    for bound in graph.provisions:
        edge = bound.edge
        for zone, expected in [('battlefield', True), ('graveyard', False), (None, None), ('battlefield', True)]:
            window = RestrictionFacts(edge.source_id, edge.object_id, zone_at_resolution=zone)
            assert graph.check_restrictions(edge, window).possible is expected
            assert graph.check_restrictions(edge, replace(window, holder='other')).possible is False


@pytest.mark.parametrize('event', ['permanent-dies', 'permanent-sacrificed'])
def test_departure_checks_the_listener_before_the_move(event):
    clause = 'a creature you control dies' if event == 'permanent-dies' else 'you sacrifice a creature'
    source = card('Listener', 'Enchantment', f'Whenever {clause}, draw a card.')
    row = dict(TRIGGER, triggers=[trigger(event, fragment='t:creature')], effects=[DRAW])
    graph = deck((source, packet(upgrade(row))))
    (edge,) = graph.select(Selector(0, 'draw-a-card'))
    for before, expected in [('battlefield', True), ('graveyard', False), (None, None), ('battlefield', True)]:
        window = RestrictionFacts(
            edge.source_id, edge.object_id, zone_at_trigger=before, zone_at_resolution='graveyard'
        )
        answer = graph.check_restrictions(edge, window)
        assert answer.possible is expected and answer.at_trigger is expected
        assert graph.check_restrictions(edge, replace(window, holder='other')).possible is False


def test_signed_change_rechecks_only_its_target_and_keeps_the_price():
    source = card('Grim Hireling', 'Creature — Tiefling Rogue', f'{{B}}, {PRICE}: {CHANGE}')
    graph = deck((source, packet(upgrade(activation()))))
    (fee,) = graph.payment_components
    (edge,) = graph.select(Selector(0, 'power-toughness-changed'))
    use = action_values(graph, fee, actor='you', identity='activation', chosen_x=2)
    attempt = values.ValueContext(edge.source_id, action=use, sacrificed=2, resolves=True)
    victim = Member('v', 'object', zone='battlefield', controller='opponent')
    creature = {'type_line': 'Creature'}
    for current, expected in [(creature, True), ({'type_line': 'Land'}, False), (None, None), (creature, True)]:
        resolution = {'other': creature}
        if current:
            resolution['v'] = current
        context = replace(use.context(resolution=resolution), objects={'v': creature})
        proof = values.propose(graph, edge, attempt, {'victim': (victim,)}, context=context)
        assert proof.selection.possible is True and proof.values[0].possible is True
        assert proof.possible is expected
