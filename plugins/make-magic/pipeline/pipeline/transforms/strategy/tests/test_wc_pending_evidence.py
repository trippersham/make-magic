"""Bind supplied zones, players and readiness to the proposed occurrence."""

import pytest

from pipeline.transforms.strategy import payment_selection, replacement_rules
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, OBJ, card, packet, ref
from pipeline.transforms.strategy.tests.test_cost_events import BASE, TAP
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_participant_contract import effect, spell
from pipeline.transforms.strategy.tests.test_wc_payment_contract import SAC, activate
from pipeline.transforms.strategy.tests.test_wc_pending_contract import TOKENS, document, token_alias

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical pending results')


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


@pytest.mark.parametrize(
    'field, wrong',
    [
        ('object', 'B'),
        ('origin', 'graveyard'),
        ('destination', 'library'),
        ('origin_player', 'B'),
        ('destination_player', 'B'),
        ('library_rank', 2),
    ],
)
def test_draw_moves_the_top_card_for_the_drawing_player(field, wrong):
    source = card('Insight', 'Sorcery', 'Draw a card.')
    graph = deck((source, packet(spell([], effect(DRAW)))))
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    facts = {
        'object': 'A',
        'actor': 'you',
        'source_controller': 'A',
        'origin': 'library',
        'destination': 'hand',
        'origin_player': 'A',
        'destination_player': 'A',
        'library_rank': 1,
    }
    for value, expected in ((facts[field], True), (wrong, False), (None, None), (facts[field], True)):
        offer = Observation('draw-a-card', facts | {field: value}, {})
        assert graph.bind_pending(draw, offer)[0] is expected
    assert graph.bind_pending(draw, Observation('draw-a-card', {'object': 'you', 'actor': 'you'}, {}))[0]


def test_one_extra_turn_is_a_single_occurrence():
    source = card('Another Turn', 'Sorcery', 'Take an extra turn after this one.')
    turn = effect(event='extra-turn', subject=ref('you'), optional=False)
    graph = deck((source, packet(spell([], turn))))
    (edge,) = graph.select(Selector(0, 'extra-turn'))
    for amount in (1, 2, 0, 1):
        use = Observation('extra-turn', {'object': 'you', 'actor': 'you', 'amount': amount}, {})
        assert graph.bind_pending(edge, use)[0] is (amount == 1)


@pytest.fixture
def devices():
    action = activate(dict(BASE, events=[TAP, {'event': SAC, 'subject': ref('self')}]))
    source = card('Device', 'Artifact', '{T}, Sacrifice this artifact: Draw a card.', keywords=[])
    return deck((source, packet(action)), (source, packet(action)))


def payment(edge, **extra):
    facts = {
        'actor': 'you',
        'object': edge.object_id,
        'object_controller': 'you',
        'origin': 'battlefield',
        'token': False,
    }
    return edge, Observation(edge.output.event, facts | extra, {edge.object_id: {'type_line': 'Artifact'}})


def test_one_tap_per_object_in_a_joint_price(devices):
    tap, fee, other, _ = devices.payment_components
    for second in (other, tap, other):
        costs = [payment(tap, tapped=False), payment(second, tapped=False), payment(fee)]
        assert (payment_selection.bind_materials(costs, payer='A') is not None) is (second is other)


def test_current_creature_type_on_a_noncreature_tap_source(devices):
    tap = devices.payment_components[0]
    for haste, state, expected in [
        (True, {}, True),
        (False, {}, None),
        (False, {'entered_this_turn': False}, True),
        (False, {'entered_this_turn': True}, False),
        (True, {'tapped': True}, False),
    ]:
        _, use = payment(tap, tapped=False)
        face = {'type_line': 'Artifact Creature', 'keywords': ['Haste'] if haste else []}
        offered = Observation(use.event, use.facts | state, {'0': face})
        assert devices.bind_pending(tap, offered)[0] is expected


def test_borrowed_sacrifice_delivery_is_independent_of_control(devices):
    fee = devices.payment_components[1]
    for owner, seat, expected in [
        ('opponent', 'opponent', True),
        ('opponent', 'you', False),
        ('B', 'A', False),
        ('B', 'B', True),
        (None, 'A', None),
    ]:
        _, use = payment(fee, object_owner=owner, destination='graveyard', destination_player=seat)
        assert devices.bind_pending(fee, use)[0] is expected
    assert devices.bind_pending(fee, payment(fee, destination='exile')[1])[0] is True


@pytest.mark.parametrize(
    'zone, recipient, actor, expected',
    [
        ('battlefield', 'A', 'opponent', True),
        ('battlefield', 'B', 'you', False),
        ('graveyard', 'A', 'you', False),
        (None, 'A', 'opponent', None),
        ('battlefield', None, 'you', None),
    ],
)
def test_token_multiplier_checks_its_own_controller_and_prior_zone(zone, recipient, actor, expected):
    graph = deck((card('Anointed Procession', 'Enchantment', TOKENS), document(token_alias(), lines=[TOKENS])))
    (rule,) = graph.modifiers
    facts = {
        'actor': actor,
        'object': 'new',
        'object_controller': recipient,
        'source_controller': 'B',
        'token': True,
        'amount': 1,
    }
    objects = {'0': {'zone': zone, 'controller': 'A'}}
    offer = Observation('token-created', facts, objects, resolution={'0': {'zone': 'battlefield'}})
    assert replacement_rules.matches_pending(rule, None, offer) is expected
    assert offer.facts['actor'] == actor


@pytest.mark.parametrize('phase', ['library', 'entry'])
def test_found_card_owner_and_ordinary_entry(phase):
    source = card(
        'Journey',
        'Sorcery',
        'Search your library for up to two basic land cards, put them onto the battlefield, then shuffle.',
    )
    find = effect(
        event='search-library',
        subject=ref('you'),
        library_owner=ref('you'),
        maximum=2,
        found=dict(OBJ, zone='library', fragment='t:basic t:land', token=False),
        result_id='search',
    )
    entry = effect(event='land-enters-battlefield', subject=ref('search', 'found'), tapped=None)
    row = dict(spell([], find), effects=[find, entry, effect(event='library-shuffled', subject=ref('you'))])
    graph = deck((source, packet(row)))
    (search,) = graph.select(Selector(0, 'search-library'))
    (place,) = graph.select(Selector(0, 'land-enters-battlefield'))
    objects = {'a': card('Island', 'Basic Land — Island')}
    facts = {'object': 'a', 'origin': 'library', 'actor': 'you', 'token': False, 'source_controller': 'A'}
    if phase == 'library':
        for owner, expected in [('you', True), ('opponent', False), (None, None), ('A', True), ('B', False)]:
            offer = Observation('search-library', dict(facts, object_owner=owner), objects)
            assert graph.bind_pending(search, offer)[0] is expected
        return
    facts['object_owner'] = 'you'
    found, member = graph.bind_pending(search, Observation('search-library', facts, objects))
    assert found and member.selection
    assert graph.bind_pending(place, Observation('land-enters-battlefield', facts, objects))[0] is None
    for extra, expected in [({}, True), ({'tapped': True}, False), ({'tapped': False}, True)]:
        ok, seen = graph.bind_pending(
            place, Observation('land-enters-battlefield', facts | extra, objects, selection=member.selection)
        )
        assert ok is expected
        if ok:
            assert seen.facts['tapped'] is False


def test_return_price_goes_to_the_owners_hand():
    text = "Return an artifact you control to its owner's hand: Draw a card."
    returned = {
        'event': 'permanent-returned',
        'subject': dict(OBJ, fragment='t:artifact', zone='battlefield', controller='you'),
        'quantity': 1,
    }
    action = activate(dict(BASE, events=[returned]))
    graph = deck((card('Collector', 'Artifact', text), packet(action)))
    (fee,) = graph.payment_components
    for seat, expected in [('opponent', True), ('you', False), (None, None)]:
        _, use = payment(fee, object_owner='opponent', destination='hand', destination_player=seat)
        assert graph.bind_pending(fee, use)[0] is expected


def test_partial_payment_face_preserves_holder_keywords(devices):
    tap = devices.payment_components[0]
    _, use = payment(tap, tapped=False, entered_this_turn=True)
    offered = Observation(use.event, use.facts, {'0': {'type_line': 'Artifact Creature'}})
    assert devices.bind_pending(tap, offered)[0] is False


def test_cleanup_checks_the_regulation_only():
    from pipeline.transforms.strategy.ability_restrictions import RestrictionFacts
    from pipeline.transforms.strategy.tests.test_wc_land import rule

    text = 'You may play an additional land this turn.'
    grant = effect(regulate=rule(text, duration='end-of-turn'))
    row = dict(spell([], grant), effects=[grant, effect(DRAW, line=2)])
    graph = deck((card('Explore', 'Sorcery', text + '\nDraw a card.'), packet(row)))
    (route,) = graph.discover_regulations()
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    for edge in (route.edge, draw):
        for cleanup, expected in [(False, True), (True, False), (None, None)]:
            facts = RestrictionFacts(edge.source_id, edge.object_id, cleanup_reached=cleanup)
            assert graph.check_restrictions(edge, facts).possible is (True if edge is draw else expected)
        assert graph.check_restrictions(edge, RestrictionFacts(edge.source_id, edge.object_id)).possible is True


def test_current_counter_on_a_split_spell_target():
    from dataclasses import replace

    from pipeline.transforms.strategy.fuse_rules import split_spell
    from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
    from pipeline.transforms.strategy.tests.test_wc_fuse import LEFT, check

    faces = [
        {'name': 'Left', 'type_line': 'Instant', 'mana_cost': '{2}{R}', 'oracle_text': 'Destroy target artifact.'},
        {'name': 'Right', 'type_line': 'Instant', 'mana_cost': '{U}', 'oracle_text': 'Draw a card.'},
    ]
    split = card('Left // Right', 'Instant // Instant', layout='split', card_faces=faces, selected_face='Left')
    slot = named(
        'item', targeting=True, eligible=dict(OBJ, controller='either', zone='battlefield', fragment='t:artifact')
    )
    destroy = spell([slot], effect(event='permanent-destroyed', subject=ref('item'), optional=False))
    graph = deck((split, packet(destroy, dict(spell([], effect(DRAW)), line=2))), (card('Relic', 'Artifact'), packet()))
    route = split_spell(graph, 0)
    shield = {'counter_kind': 'indestructible', 'counter_count': 1, 'has_counter': True}
    for fields, destroyed in [
        ({}, True),
        (shield, False),
        (dict(shield, counter_kind='flying'), True),
        (dict(shield, counter_count=0, has_counter=False), True),
        (dict(shield, indestructible=False), True),
    ]:
        current = replace(LEFT, facts=fields)
        outcome = check(route, targets={(1, 'item'): LEFT}, current={'relic': current})
        assert outcome.permitted is outcome.resolves is True
        assert bool(outcome.results) is destroyed


def test_draw_cannot_substitute_a_different_player_for_an_assigned_group():
    from pipeline.transforms.strategy.participant_assignments import CandidatePool, ParticipantEvidence
    from pipeline.transforms.strategy.tests.test_attacking_players import P, Q
    from pipeline.transforms.strategy.tests.test_player_projection import PLAYER
    from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named

    players = named('others', eligible=PLAYER, count={'kind': 'each'})
    action = spell([players], effect(DRAW, subject=ref('others')))
    graph = deck((card('Group', 'Sorcery', 'Each opponent draws a card.'), packet(action)))
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    pool = CandidatePool((P,), complete=True, turn_order=('p',))
    evidence = ParticipantEvidence(draw, {'others': (P,)}, {'others': pool}, 'me')
    for player, expected in [(P, True), (Q, False), (P, True)]:
        facts = {'object': player.identity, 'actor': 'opponent', 'source_controller': 'me'}
        offer = Observation('draw-a-card', facts, {}, participants=evidence)
        assert graph.bind_pending(draw, offer)[0] is expected
