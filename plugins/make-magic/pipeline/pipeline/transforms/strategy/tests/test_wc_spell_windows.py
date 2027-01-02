"""Occurrence evidence on keyword windows, linked movements and spell results."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.ability_restrictions import RestrictionFacts
from pipeline.transforms.strategy.action_values import action_values
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member, ParticipantEvidence
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    DRAW,
    RESULT,
    SPELL,
    TRIGGER,
    card,
    packet,
    ref,
    trigger,
)
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_default_roles import declaration
from pipeline.transforms.strategy.tests.test_wc_keyword_cast import keyword, propose
from pipeline.transforms.strategy.tests.test_wc_quantity_binding import inquiry

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical graph evidence')


def test_special_action_needs_own_turn_and_priority_but_no_main_phase():
    graph = deck(keyword('Doomskar', 'Sorcery', 'Foretell {1}{W}{W}', '{3}{W}{W}'))
    (setup,) = graph.select(Selector(0, 'card-exiled'))
    facts = RestrictionFacts(setup.source_id, '0', 'A', 'A', 'A', False, False)
    for field in ('turn_player', 'priority'):
        for value, expected in [('A', True), ('B', False), (None, None), ('A', True)]:
            assert graph.check_restrictions(setup, replace(facts, **{field: value})).possible is expected
    move = Observation(
        'card-exiled', {'object': '0', 'actor': 'you', 'object_owner': 'you', 'origin': 'hand'}, {'0': graph.cards[0]}
    )
    for total, valid in [(2, True), (1, False), (None, None), (2, True)]:
        assert graph.bind_pending(setup, replace(move, facts=dict(move.facts, mana_spent=total)))[0] is valid


def test_keyword_origin_does_not_waive_priority():
    graph = deck(keyword('Think Twice', 'Instant', 'Flashback {2}{U}', '{1}{U}'))
    (edge,) = graph.select(Selector(0, 'spell-cast'))
    for priority in (True, False, None, True):
        _, obs = propose(graph, edge, 'CCU')
        assert graph.bind_pending(edge, obs)[0] is True
        seat = None if priority is None else 'A' if priority else 'B'
        request = RestrictionFacts(edge.source_id, '0', controller='A', turn_player='A', priority=seat)
        assert graph.check_restrictions(edge, request).possible is priority
    missing = {k: v for k, v in obs.facts.items() if k != 'origin_player'}
    assert graph.bind_pending(edge, replace(obs, facts=missing))[0] is None


@pytest.fixture(scope='module')
def listener():
    heard = trigger('became-target', actor='opponent', origin='battlefield')
    action = dict(TRIGGER, triggers=[heard], effects=[DRAW])
    graph = deck(
        (card('Watcher', 'Creature', 'Whenever a permanent becomes a target, draw a card.'), declaration(action))
    )
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    return graph, draw


def test_target_trigger_and_holder_presence_are_separate(listener):
    graph, draw = listener
    for zone, verdict in [('battlefield', True), ('graveyard', False), (None, None), ('battlefield', True)]:
        facts = RestrictionFacts(draw.source_id, '0', controller='A', zone_at_trigger=zone, source_remained=False)
        result = graph.check_restrictions(draw, facts)
        assert (result.possible, result.at_trigger) == (verdict, verdict)
    for kind, verdict in [('object', True), ('player', False), ('object', True)]:
        seen = Observation(
            'became-target', {'object': 'a', 'actor': 'opponent', 'kind': kind, 'origin': 'battlefield'}, {}
        )
        assert seen.check(draw.trigger, holder='0') is verdict


def test_draw_binds_the_seat_and_top_card_without_requiring_a_card_identity(listener):
    graph, draw = listener

    def check(**updates):
        facts = {'actor': 'you', 'object': 'A', 'source_controller': 'A', 'amount': 1} | updates
        return graph.replace_pending(draw, Observation('draw-a-card', facts, {}), ())

    observed = check().observed
    assert observed and observed.facts.get('destination') == 'hand'
    assert check(object='B').permitted is False
    assert check(source_controller=None).permitted is None
    assert check(destination='graveyard').permitted is False
    assert check(library_rank=2).permitted is False
    assert check(library_rank=1, destination='hand').permitted is True


@pytest.fixture(scope='module')
def hunter():
    slot = named('body', targeting=True)
    move = dict(
        RESULT,
        event='card-exiled',
        subject=ref('body'),
        result_id='removed',
        optional=True,
        conditions=['you may exile target creature'],
    )
    enter = dict(
        TRIGGER, triggers=[trigger('permanent-enters-battlefield', subject='self')], targets=[slot], effects=[move]
    )
    back = dict(RESULT, event='permanent-enters-battlefield', subject=ref('removed'), tapped=None, optional=False)
    leave = dict(TRIGGER, line=2, triggers=[trigger('permanent-leaves-battlefield', subject='self')], effects=[back])
    text = (
        'When this creature enters, you may exile target creature.\n'
        'When this creature leaves the battlefield, return the exiled card to the battlefield.'
    )
    source = card('Exiler', 'Creature', text), declaration(enter, leave)
    graph = deck(source, (card('Victim', 'Creature'), packet()), source)
    assert not graph.gaps
    (exile,) = graph.select(Selector(0, 'card-exiled'))
    (entry,) = graph.select(Selector(0, 'permanent-enters-battlefield'))
    return graph, exile, entry


def test_self_entry_and_departure_use_the_occurrence(hunter):
    graph, exile, entry = hunter
    # Discovery indexes the printed face. Replay this as an actual
    # permanent entry to supply the current face and holder together.
    incoming = Observation('artifact-enters', {'actor': 'you', 'object': '0'}, {'0': {'type_line': 'Artifact'}})
    assert incoming.check(exile.trigger, holder='0') is True
    for identity, expected in [('0', True), ('2', False), ('0', True)]:
        seen = Observation(exile.trigger.event, {'actor': 'you', 'object': identity}, {})
        assert seen.check(exile.trigger, holder='0') is expected
    for zone, verdict in [('battlefield', True), ('hand', False), (None, None), ('battlefield', True)]:
        facts = RestrictionFacts(entry.source_id, '0', controller='A', zone_at_trigger=zone, source_remained=False)
        result = graph.check_restrictions(entry, facts)
        assert (result.possible, result.at_trigger) == (verdict, verdict)


def test_entry_honors_the_exiling_source_and_selected_card(hunter):
    graph, exile, entry = hunter
    (other,) = graph.select(Selector(2, 'card-exiled'))
    member = Member('first', 'object', 1, zone='battlefield', owner='you', controller='you', token=False)
    proof = ParticipantEvidence(exile, {'body': (member,)}, {}, 'you')
    for source, identity, valid in [
        (exile, 'first', True),
        (other, 'first', False),
        (exile, 'other', False),
        (exile, 'first', True),
    ]:
        facts = {'object': identity, 'actor': 'you', 'object_owner': 'you', 'origin': 'exile', 'token': False}
        pending = Observation(
            'permanent-enters-battlefield', facts, {identity: graph.cards[1]}, participants=replace(proof, edge=source)
        )
        assert graph.bind_pending(entry, pending)[0] is valid


def test_copy_is_one_distinct_uncast_stack_spell():
    copy = dict(
        RESULT,
        event='spell-copied',
        original=ref('self'),
        optional=False,
        copy={'kind': 'spell', 'controller': 'you', 'zone': 'stack', 'fragment': 't:sorcery', 'guards': []},
    )
    graph = deck((card('Echo', 'Sorcery', 'Copy this spell.'), declaration(dict(SPELL, effects=[copy]))))
    (edge,) = graph.select(Selector(0, 'spell-copied'))

    def offer(face=None, **updates):
        facts = {'object': 'copy', 'origin': 'stack', 'actor': 'you', 'stack_identity': 'original'} | updates
        return graph.replace_pending(
            edge, Observation('spell-copied', facts, {'0': graph.cards[0], 'copy': face or graph.cards[0]}), ()
        )

    assert offer().permitted is True
    for change in [
        {'amount': 2},
        {'token': True},
        {'kind': 'object'},
        {'object': 'original'},
        {'cast': True},
        {'is_card': True},
    ]:
        assert offer(**change).permitted is False
    assert offer(card('Elsewhere', 'Sorcery')).permitted is False
    observed = offer().observed
    assert observed and observed.facts['cast'] is False and observed.facts['amount'] == 1


def test_investigate_checks_the_same_selection_without_counting_survivors():
    graph, move, clue = inquiry()
    use = action_values(graph, move, identity='one', actor='you', chosen_x=2)
    members = tuple(Member(key, 'object', 1, zone='battlefield') for key in ('a', 'b'))
    proof = graph.participants(move, {'victims': members}, actor='you', context=use.context()).evidence
    assert proof

    def check(kind, **updates):
        facts = {'object': 'clue', 'actor': 'you', 'token': True, 'caster': 'you', 'cast_id': 'one'} | updates
        state = {'a': {'type_line': 'Land'}, 'b': {'type_line': kind}}
        pending = Observation(
            'token-created',
            facts,
            {'clue': {'type_line': 'Artifact — Clue'}},
            resolution=state,
            participants=proof,
            announcement=use,
        )
        return graph.replace_pending(clue, pending, ())

    assert check('Creature').permitted is True
    assert check('Land').permitted is False
    assert check('Creature', cast_id='second').permitted is False
    assert check('Creature', actor='opponent').permitted is False
    seen = check('Creature').observed
    assert seen and seen.facts['amount'] == 2


@pytest.mark.parametrize(
    ('name', 'kind', 'term', 'price', 'units'),
    [
        ('Think Twice', 'Instant', 'Flashback {2}{U}', '{1}{U}', 'U'),
        ('Doomskar', 'Sorcery', 'Foretell {1}{W}{W}', '{3}{W}{W}', 'WW'),
    ],
)
def test_generic_reductions_cannot_pay_for_colored_symbols(name, kind, term, price, units):
    graph = deck(keyword(name, kind, term, price))
    (edge,) = graph.select(Selector(0, 'spell-cast'))
    for mana, expected in [(units, True), ('', False), (units, True)]:
        _, obs = propose(graph, edge, mana)
        assert graph.bind_pending(edge, obs)[0] is expected


def test_exile_target_requires_a_current_image(hunter):
    graph, exile, _ = hunter
    member = Member('body', 'object', 1, zone='battlefield', owner='you', controller='you', token=False)
    proof = ParticipantEvidence(exile, {'body': (member,)}, {}, 'you')
    facts = {'object': 'body', 'actor': 'you', 'origin': 'battlefield', 'token': False}
    cards = {'body': graph.cards[1]}
    for state, expected in [(cards, True), (None, None), ({'body': {'type_line': 'Land'}}, False), (cards, True)]:
        heard = Observation('creature-enters-battlefield', {'actor': 'you', 'object': '0'}, {})
        obs = Observation('card-exiled', facts, cards, resolution=state, participants=proof, trigger=heard)
        assert graph.bind_pending(exile, obs)[0] is expected


def test_return_uses_the_selected_permanents_own_entry_rule():
    from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ
    from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, effect, spell

    slot = named(
        targeting=True, eligible=dict(OBJ, zone='graveyard', fragment='t:land', controller='either', token=False)
    )
    result = effect(
        event='recursion-from-graveyard',
        subject=ref('chosen'),
        destination='battlefield',
        entry_controller='you',
        tapped=None,
        optional=False,
    )
    source = card(
        'Restore', 'Sorcery', 'Return target land card from a graveyard to the battlefield under your control.'
    )
    entry = effect(event='land-enters-battlefield', subject=ref('self'), tapped=True, optional=False)
    tapped = dict(ACTION, kind='static', effects=[entry])
    graph = deck(
        (source, packet(spell([slot], result))),
        (card('Forest', 'Basic Land — Forest'), packet()),
        (card('Gate', 'Land', 'This land enters tapped.'), packet(tapped)),
    )
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, 'recursion-from-graveyard'))
    for pos, expected in [(1, False), (2, True), (1, False)]:
        member = Member('land', 'object', pos, owner='you', zone='graveyard', token=False)
        proof = ParticipantEvidence(edge, {'chosen': (member,)}, {}, 'you')
        cards = {'land': graph.cards[pos]}
        facts = {
            'actor': 'you',
            'object': 'land',
            'origin': 'graveyard',
            'destination': 'battlefield',
            'token': False,
            'object_owner': 'you',
        }
        obs = Observation('recursion-from-graveyard', facts, cards, resolution=cards, participants=proof)
        allowed, proposal = graph.bind_pending(edge, obs)
        assert allowed is True
        assert proposal.facts.get('tapped') is expected
        assert graph.bind_pending(edge, replace(obs, facts=dict(facts, tapped=not expected)))[0] is False


def test_special_action_payment_cannot_be_a_stack_response_target():
    from pipeline.transforms.strategy.tests.test_wc_response_shapes import BOTH, MIXED, responding

    graph = deck(
        keyword('Doomskar', 'Sorcery', 'Foretell {1}{W}{W}', '{3}{W}{W}'),
        (card('Shield', 'Instant', BOTH), packet(responding(MIXED))),
    )
    (setup,) = graph.select(Selector(0, 'card-exiled'))
    (counter,) = graph.select(Selector(1, 'spell-or-ability-countered'))
    assert graph.traverse().response(counter, setup).selected is False
