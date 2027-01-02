"""Crew and Station select other creatures on one activation. Only Crew tests power at payment."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.ability_restrictions import RestrictionFacts, TurnUses
from pipeline.transforms.strategy.benchmark_contract import project
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import CandidatePool, Member, ParticipantEvidence
from pipeline.transforms.strategy.tests.test_ability_compiler import BASE, card, packet
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_land import BROOD, STATION
from pipeline.transforms.strategy.tests.test_wc_regulate import CAP, TEXT

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Requires canonical selected payments')
TAP = 'became-tapped'
USE = {'actor': 'you', 'activation_id': 'one'}
DREADNOUGHT = (
    'Crew 6 (Tap any number of creatures you control with total power 6 or more: '
    'This Vehicle becomes an artifact creature until end of turn.)'
)


def vehicle(line=DREADNOUGHT, value=6, *requires):
    name = 'Consulate Dreadnought' if line == DREADNOUGHT else 'Luxurious Locomotive'
    declaration = dict(BASE, keyword={'name': 'crew', 'value': value}, requires=list(requires))
    return card(name, 'Artifact — Vehicle', line), packet(keywords=[declaration])


@pytest.fixture(scope='module')
def graph():
    ship = card(BROOD, 'Artifact — Spacecraft', STATION)
    station = dict(BASE, keyword={'name': 'station', 'clause': 'Station'})
    board = deck(vehicle(), vehicle(), (ship, packet(keywords=[station])))
    assert not board.gaps
    return board


def team(tap, *powers):
    # Identical printed creatures can denote distinct occurrences.
    bodies = {
        str(i): {'name': 'Centaur Courser', 'type_line': 'Creature — Centaur Warrior', 'power': power}
        for i, power in enumerate(powers, 3)
    }
    group = tuple(
        Member(key, 'object', controller='you', zone='battlefield', facts={'tapped': False}) for key in bodies
    )
    proof = ParticipantEvidence(tap, {'object': group}, {}, 'you')
    return Observation(TAP, USE, bodies, producer_key=tap.key, participants=proof)


def verify(graph, tap, fee, expected):
    """A selected price, its activation and the resulting type grant need the same evidence."""
    valid, bound = graph.bind_pending(tap, fee)
    assert valid is expected
    paid = graph.replace_pending(tap, fee, ())
    assert paid.permitted is expected
    if expected is True:
        assert paid.observed and paid.observed.facts['amount'] == bound.facts['amount']
    for event in ('ability-activated', 'type-granted'):
        (edge,) = graph.select(Selector(tap.position, event))
        pending = Observation(event, dict(USE, object=tap.object_id), fee.objects)
        outcome = graph.replace_pending(edge, pending, (), payments=[fee])
        assert outcome.permitted is expected
        assert bool(outcome.observed) is (expected is True)


def test_keyword_prices_and_conditional_attack_survive_without_a_team(graph):
    assert len(graph.payment_components) == 3
    for pos, count, code in [(0, 'any', 'w'), (1, 'any', 'w'), (2, 1, 'p')]:
        (tap,) = graph.select(Selector(pos, TAP))
        assert tap.payment_evidence and tap.payment_evidence.tap_count == count
        assert tap.output and tap.output.fragment == 't:creature' and tap.output.actor == 'you'
        assert tap.quantity == (1 if pos == 2 else None)
        assert tap.cost and tap.cost.tap_permanent == 't:creature' and not tap.cost.tap
        assert tap.cost.crew_power is None
        group = [e for e in graph.abilities if e.position == pos]
        assert len(group) == 3 and {e.payment_id for e in group} == {tap.payment_id}
        assert all(e.source_id == tap.source_id for e in group)
        if pos != 2:
            assert all(e.printed_number and e.printed_number.value == 6 for e in group)
            (attack,) = [a for a, port in graph.supplies if a.position == pos and port.event == 'creature-attacks']
            assert any('Resolve Crew 6' in c for c in attack.conditions)
        assert {c for c in project(graph, position=pos).basic if c[1] == 'pay'} == {(1, 'pay', code)}


def test_identity_alone_can_exclude_any_payer(graph):
    (tap,) = graph.select(Selector(0, TAP))
    for alias in (0, 1, 2, None):
        group = tuple(Member(tap.object_id if i == alias else str(i + 3), 'object') for i in range(3))
        proof = ParticipantEvidence(tap, {'object': group}, {}, 'you')
        fee = Observation(TAP, USE, {}, producer_key=tap.key, participants=proof)
        verify(graph, tap, fee, False if alias is not None else None)


def test_signed_group_power_uses_only_selected_payment_snapshots(graph):
    (tap,) = graph.select(Selector(0, TAP))
    for powers, expected in [
        ((6,), True),
        ((3, 3), True),
        ((3, 2), False),
        ((3, 3, -1), False),
        ((3, 3, 0), True),
        ((6, None), None),
        ((6, True), None),
        ((6, 1.0), None),
        ((2**65 + 6, -(2**65)), True),
        ((2**65 + 5, -(2**65)), False),
        ((), False),
    ]:
        fee = team(tap, *powers)
        fee.objects['spare'] = {'type_line': 'Creature', 'power': 12}
        verify(graph, tap, replace(fee, resolution={'3': {'power': 20}}), expected)
    paid = team(tap, 3, 3)
    for change, expected in [({'amount': 6}, False), ({'quantity': 1}, False), ({'amount': 2}, True)]:
        verify(graph, tap, replace(paid, facts=USE | change), expected)


def test_later_members_cannot_borrow_eligibility_or_another_activation(graph):
    (tap,) = graph.select(Selector(0, TAP))
    paid = team(tap, 3, 3, 3)
    proof = paid.participants
    assert proof
    a, b, c = proof.assignments['object']
    for change, expected in [
        ({'identity': a.identity}, False),
        ({'kind': 'player'}, False),
        ({'controller': 'opponent'}, False),
        ({'zone': 'graveyard'}, False),
        ({'facts': {'tapped': True}}, False),
        ({'facts': {}}, None),
        ({'controller': None}, None),
    ]:
        assignment = replace(proof, assignments={'object': (a, b, replace(c, **change))})
        verify(graph, tap, replace(paid, participants=assignment), expected)
    for complete in (True, False):
        pool = CandidatePool((a, b), complete=complete)
        proposal = replace(paid, participants=replace(proof, pools={'object': pool}))
        verify(graph, tap, proposal, not complete)
    for change in ({'type_line': 'Land'}, {'zone': 'graveyard'}, {'tapped': True}, {'controller': 'opponent'}):
        objects = paid.objects | {'5': paid.objects['5'] | change}
        verify(graph, tap, replace(paid, objects=objects), False)
    (other,) = graph.select(Selector(1, TAP))
    verify(graph, tap, replace(paid, participants=replace(proof, edge=other)), False)
    (grant,) = graph.select(Selector(0, 'type-granted'))
    pending = Observation('type-granted', dict(USE, object=tap.object_id), {})
    for prices, expected in [
        ([], None),
        ([paid, paid], False),
        ([team(other, 6)], False),
        ([replace(paid, facts=dict(USE, activation_id='two'))], False),
        ([paid], True),
    ]:
        assert graph.replace_pending(grant, pending, (), payments=prices).permitted is expected
    verify(graph, tap, paid, True)


def test_flat_roles_and_station_singleton(graph):
    (crew,) = graph.select(Selector(0, TAP))
    (station,) = graph.select(Selector(2, TAP))
    bodies = {'a': {'type_line': 'Creature', 'power': 6}, 'b': {'type_line': 'Creature', 'power': -1}}
    facts = dict(USE, object='a', object_controller='you', origin='battlefield', tapped=False)
    pair = dict(facts, second='b', second_origin='battlefield', second_controller='you', second_tapped=False)
    verify(graph, crew, Observation(TAP, facts, bodies, producer_key=crew.key), True)
    verify(graph, crew, Observation(TAP, pair, bodies, producer_key=crew.key), False)
    assert graph.bind_pending(station, Observation(TAP, pair, bodies))[0] is False
    assert graph.bind_pending(station, team(station, 3, 3))[0] is False
    assert graph.bind_pending(station, team(station, None))[0] is True
    assert graph.bind_pending(station, Observation(TAP, dict(facts, entered_this_turn=True), bodies))[0] is True


def test_restricted_crew_requires_the_whole_matching_citation():
    line = 'Crew 1. ' + TEXT
    for invalid in [(), (dict(CAP, clause='Activate only during combat.'),), (dict(CAP, maximum=2),), (CAP, CAP)]:
        bad = deck(vehicle(line, 1, *invalid))
        assert bad.gaps and not bad.abilities
    for invalid in [vehicle('Crew 1', 1, CAP), vehicle(line, 2, CAP), vehicle(line + ' Draw a card.', 1, CAP)]:
        assert deck(invalid).gaps
    restricted = deck(vehicle(line, 1, CAP))
    assert not restricted.gaps and len(restricted.abilities) == 3 and len(restricted.regulations) == 1
    for edge in restricted.abilities:
        for uses, expected in [(0, True), (1, False), (None, None)]:
            prior = TurnUses(edge.source_id, 'turn', uses)
            window = RestrictionFacts(edge.source_id, edge.object_id, turn='turn', uses=prior)
            assert restricted.check_restrictions(edge, window).possible is expected


def test_projected_attack_requires_its_grant_and_its_exact_tap():
    from pipeline.transforms.strategy.tests.test_wc_payment_occurrence import listener

    board = deck(vehicle(), vehicle(), listener('attack', 'creature-attacks', fragment='t:vehicle'))
    tap, other = board.payment_components
    (grant,) = board.select(Selector(0, 'type-granted'))
    for view, positions in [
        (board, {0, 1}),
        (replace(board, payments=(other,)), {1}),
        (replace(board, payments=(replace(tap), other)), {1}),
        (replace(board, abilities=tuple(a for a in board.abilities if a is not tap)), {1}),
        (replace(board, abilities=tuple(a for a in board.abilities if a is not grant)), {1}),
        (board, {0, 1}),
    ]:
        paths = view.traverse().paths
        assert {p.support.position for p in paths if p.support} == positions
        assert {a.position for a, port in view.supplies if port.event == 'creature-attacks'} == positions


def test_only_the_selected_payment_supplies_a_tap_listener():
    from pipeline.transforms.strategy.tests.test_wc_payment_occurrence import listener

    board = deck(vehicle(), listener('tap an artifact', TAP, fragment='t:artifact'))
    (tap,) = board.payment_components
    (watch,) = board.select(Selector(1, 'draw-a-card'))
    (grant,) = board.select(Selector(0, 'type-granted'))
    for last, power, expected in [
        ('Artifact Creature', 1, True),
        ('Creature', 1, False),
        ('Artifact Creature', -1, False),
    ]:
        price = team(tap, 3, 3, power)
        price.objects['5']['type_line'] = last
        paid = board.replace_pending(tap, price, ())
        assert board.matches_outcome(watch, paid) is expected
        move = Observation('type-granted', dict(USE, object=tap.object_id), {})
        result = board.replace_pending(grant, move, (), payments=[price])
        assert board.matches_outcome(watch, result) is False


def test_crew_and_station_keep_distinct_activation_windows_and_results(graph):
    for tap in graph.payment_components:
        station = tap.keyword_rule == 'station'
        (activation,) = graph.select(Selector(tap.position, 'ability-activated'))
        price = team(tap, 6)
        facts = dict(USE, object=tap.object_id, origin='battlefield')
        use = Observation('ability-activated', facts, {})
        bound = graph.replace_pending(activation, use, (), payments=[price])
        assert bound.observed and bound.observed.facts['keyword'] == tap.keyword_rule
        other = replace(use, facts=dict(facts, keyword='crew' if station else 'station'))
        assert graph.replace_pending(activation, other, (), payments=[price]).permitted is False
        for change in ({'source_controller': 'opponent'}, {'priority': False}):
            assert graph.bind_pending(tap, replace(price, facts=price.facts | change))[0] is False
        for edge in (e for e in graph.abilities if e.payment_id == tap.payment_id):
            window = RestrictionFacts(edge.source_id, edge.object_id, 'A', 'B', 'A', False, False)
            assert graph.check_restrictions(edge, window).possible is (not station)
            assert graph.check_restrictions(edge, replace(window, priority='B')).possible is False
            if not station:
                grant = edge.output and edge.output.event == 'type-granted'
                expired = replace(window, cleanup_reached=True)
                assert graph.check_restrictions(edge, expired).possible is (not grant)


def test_numbered_receipt_keeps_its_occurrence_and_an_ignored_cap_stays_a_gap():
    source = card('Vehicle', 'Artifact — Vehicle', 'Flying, crew 2')
    use = dict(BASE, occurrence=2, keyword={'name': 'crew', 'value': 2})
    board = deck((source, packet(keywords=[use])))
    assert not board.gaps and len(board.abilities) == 3
    assert {a.source_id.occurrence for a in board.abilities} == {2}
    restricted, _ = vehicle('Crew 1. ' + TEXT, 1, CAP)
    ignored = deck((restricted, packet(ignored=[1])))
    assert ignored.gaps and not ignored.abilities
