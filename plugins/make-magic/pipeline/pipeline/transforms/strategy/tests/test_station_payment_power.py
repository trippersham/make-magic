"""One tap determines Station's printed amount before replacement."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member, ParticipantEvidence
from pipeline.transforms.strategy.tests.test_ability_compiler import BASE, card, packet
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_land import BROOD, STATION, extra

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Uses canonical payment selection')


@pytest.fixture(scope='module')
def ships():
    """Use the independent Station line of Hearthhull alongside Broodship."""
    second = card('Hearthhull, the Worldseed', 'Legendary Artifact — Spacecraft', STATION)
    keyword = dict(BASE, keyword={'name': 'station', 'clause': 'Station'})
    board = deck(extra(BROOD), (second, packet(keywords=[keyword])))
    assert not board.gaps
    return board


def proposal(board, pos=0):
    (tap,) = board.select(Selector(pos, 'became-tapped'))
    (charge,) = board.select(Selector(pos, 'counter-placed'))
    bodies = {'paid': {'type_line': 'Creature', 'power': 2}, 'other': {'type_line': 'Creature', 'power': 5}}
    facts = {'actor': 'you', 'activation_id': 'use'}
    payment = dict(facts, object='paid', object_controller='you', origin='battlefield', tapped=False)
    price = Observation('became-tapped', payment, bodies, producer_key=tap.key)
    now: dict[str, dict] = {k: dict(v, zone='battlefield') for k, v in bodies.items()}
    now['paid']['power'] = 3
    pending = Observation('counter-placed', dict(facts, object=str(pos), counter_kind='charge'), bodies, now)
    return charge, pending, price


@pytest.mark.parametrize('pos', [0, 1])
def test_station_reads_the_bound_tap_on_this_activation(ships, pos):
    charge, pending, tap = proposal(ships, pos)

    def resolve(*payments, **changes):
        event = replace(pending, facts=pending.facts | changes)
        return ships.replace_pending(charge, event, (), payments=payments)

    result = resolve(tap)
    assert result.observed and result.observed.facts['amount'] == 3
    assert 'amount' not in pending.facts
    assert resolve(tap, amount=2).permitted is False
    assert resolve(tap, quantity=5).permitted is False
    other = replace(tap, facts=dict(tap.facts, object='other'))
    assert resolve(other, amount=5).permitted is True
    assert resolve(tap, activation_id='another').permitted is False
    assert resolve(tap, tap).permitted is False
    assert resolve(proposal(ships, 1 - pos)[2]).permitted is False
    assert resolve(amount=3).permitted is None
    assert ships.bind_pending(charge, pending)[0] is None
    assert resolve(replace(tap, facts=dict(tap.facts, tapped=True))).permitted is False
    assert resolve(tap, amount=3).permitted is True


@pytest.mark.parametrize('power', [0, -2])
def test_station_nonpositive_power_places_nothing(ships, power):
    charge, pending, tap = proposal(ships)
    current = {'paid': {'power': power, 'zone': 'battlefield'}}
    event = replace(pending, resolution=current)
    done = ships.replace_pending(charge, event, (), payments=(tap,))
    assert done.permitted is True and done.observed is None and done.proposed.facts['amount'] == 0
    proposed = replace(event, facts=dict(event.facts, amount=1))
    assert ships.replace_pending(charge, proposed, (), payments=(tap,)).permitted is False


def test_departure_needs_last_battlefield_power_on_the_result(ships):
    charge, pending, tap = proposal(ships)
    last = {'paid': {'zone': 'battlefield', 'power': 4}}
    event = replace(pending, objects=last, facts=dict(pending.facts, amount=4))

    def check(current, initial=last):
        candidate = replace(event, resolution=current, objects=initial)
        return ships.replace_pending(charge, candidate, (), payments=(tap,)).permitted

    departed = {'paid': {'zone': 'graveyard', 'power': 7}}
    assert check(departed) is True
    assert check(departed, {'paid': {'power': 5}}) is False
    assert check(departed, {}) is None
    assert check({'paid': {'zone': 'battlefield'}}) is None
    assert check({'paid': {'zone': 'battlefield', 'power': True}}) is None
    assert check({'paid': {'power': 4}}) is None
    assert check(None) is None
    assert check(departed) is True


def test_station_follows_the_selected_member_through_departure(ships):
    charge, pending, tap = proposal(ships)
    (price,) = ships.select(Selector(0, 'became-tapped'))
    member = Member('paid', 'object', controller='you', zone='battlefield', facts={'tapped': False})
    # Supply identity only through the selection. Neither the tap's two power
    # nor the five power of a different creature is last known information.
    receipt = replace(tap, facts={'actor': 'you', 'activation_id': 'use'})

    def resolve(selected, event):
        proof = ParticipantEvidence(price, {'object': (selected,)}, {}, 'you')
        return ships.replace_pending(charge, event, (), payments=(replace(receipt, participants=proof),))

    current = resolve(member, pending)
    assert current.observed and current.observed.facts['amount'] == 3
    other = resolve(replace(member, identity='other'), pending)
    assert other.observed and other.observed.facts['amount'] == 5
    gone = replace(pending, resolution={'paid': {'zone': 'exile', 'power': 9}})
    last = {'paid': {'zone': 'battlefield', 'power': 4}}
    for missing in ({}, {'other': last['paid']}, {'paid': {'zone': 'hand', 'power': 4}}):
        assert resolve(member, replace(gone, objects=missing)).permitted is None
    departed = resolve(member, replace(gone, objects=last))
    assert departed.observed and departed.observed.facts['amount'] == 4
