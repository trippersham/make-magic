"""Tap prices use the paying permanent. A later untap needs a battlefield recipient of its own."""

import os
import subprocess
import sys
from dataclasses import replace

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import card, packet
from pipeline.transforms.strategy.tests.test_cost_events import BASE
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_payment_components import UNTAP
from pipeline.transforms.strategy.tests.test_wc_participant_contract import effect
from pipeline.transforms.strategy.tests.test_wc_payment_contract import activate
from pipeline.transforms.strategy.tests.test_wc_price_continuity import druid

FACTS = {'actor': 'you', 'object': '0', 'origin': 'battlefield', 'activation_id': 'first'}


def check_departure() -> None:
    """Exiling the recipient after placement leaves the price and the other activation intact."""
    graph = druid()
    tap, counter = graph.payment_components
    (untap,) = graph.select(Selector(0, 'untap'))
    (mana,) = graph.select(Selector(0, 'mana-produced'))
    objects = {'0': dict(graph.cards[0], zone='battlefield')}
    price = Observation('counter-placed', FACTS, objects, producer_key=counter.key)
    paid = graph.replace_pending(counter, price, ())
    assert paid.observed and paid.observed.facts['amount'] == 1
    for origin, zone, expected in (
        ('battlefield', 'battlefield', True),
        ('exile', 'exile', False),
        ('exile', 'battlefield', False),
        ('battlefield', 'exile', False),
        ('battlefield', None, None),
        ('battlefield', 'battlefield', True),
    ):
        facts = dict(FACTS, origin=origin, tapped=True)
        move = Observation('untap', facts, objects, {'0': {'zone': zone}, 'other': {'zone': 'exile'}})
        outcome = graph.replace_pending(untap, move, (), payments=[price])
        assert outcome.permitted is expected
        assert (outcome.observed is not None) is (expected is True)
    assert graph.replace_pending(counter, price, ()) == paid
    ready = dict(FACTS, activation_id='second', tapped=False)
    fee = Observation('became-tapped', ready, objects, producer_key=tap.key)
    assert graph.replace_pending(mana, Observation('mana-produced', ready, objects), (), payments=[fee]).observed


def check_mana_only() -> None:
    """Horseshoe Crab has no counter price that could supply a battlefield check."""
    crab = card('Horseshoe Crab', 'Creature — Crab', '{U}: Untap this creature.')
    graph = deck((crab, packet(activate(dict(BASE, mana='{U}'), effect(UNTAP)))))
    (untap,) = graph.select(Selector(0, 'untap'))
    proposal = Observation('untap', dict(FACTS, tapped=True), {'0': crab})
    assert graph.bind_pending(untap, proposal)[0] is True
    for zone, expected in (('battlefield', True), ('graveyard', False), (None, None), ('battlefield', True)):
        current = replace(proposal, resolution={'0': {'zone': zone}})
        assert graph.bind_pending(untap, current)[0] is expected


def check_price_snapshot() -> None:
    """A proposal cannot override conflicting evidence on the paying holder."""
    graph = druid()
    tap, counter = graph.payment_components
    for edge, event in ((tap, 'became-tapped'), (counter, 'counter-placed')):
        for zone, expected in (('battlefield', True), ('exile', False), (None, None), ('battlefield', True)):
            objects = {'0': dict(graph.cards[0], zone=zone)}
            price = Observation(event, dict(FACTS, tapped=False), objects, producer_key=edge.key)
            assert graph.bind_pending(edge, price)[0] is expected
    (mana,) = graph.select(Selector(0, 'mana-produced'))
    later = {'0': dict(graph.cards[0], zone='battlefield', tapped=True)}
    production = Observation('mana-produced', dict(FACTS, tapped=False), later)
    for tapped, expected in ((False, True), (True, False), (None, None), (False, True)):
        objects = {'0': dict(graph.cards[0], zone='battlefield', tapped=tapped)}
        price = Observation('became-tapped', dict(FACTS, tapped=False), objects, producer_key=tap.key)
        assert graph.bind_pending(tap, price)[0] is expected
        assert graph.replace_pending(mana, production, (), payments=[price]).permitted is expected


def test_tap_snapshots() -> None:
    if CANONICAL:
        check_departure()
        check_mana_only()
        check_price_snapshot()
    else:
        env = dict(os.environ, MAKE_MAGIC_AUTHOR_CONTRACT='canonical', MAKE_MAGIC_GRAPH_BUILDER='direct')
        env['PYTHONPATH'] = os.pathsep.join(sys.path)
        subprocess.run([sys.executable, '-B', __file__], env=env, check=True, timeout=60)


if __name__ == '__main__':
    assert CANONICAL
    test_tap_snapshots()
