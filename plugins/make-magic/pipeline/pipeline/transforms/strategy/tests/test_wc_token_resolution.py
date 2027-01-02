"""A token's maker, entry state and controller constrain different observations."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import ParticipantEvidence
from pipeline.transforms.strategy.tests.test_ability_compiler import BASE, MAKE, SPIRIT, TOKEN, card, packet, trigger
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_fabricate_quantity import issuer
from pipeline.transforms.strategy.tests.test_wc_movement_evidence import GREEN, activation
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, effect, spell

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical direct contract')


def fabricate():
    maker = card('Weaponcraft Enthusiast', 'Creature — Aetherborn Artificer', 'Fabricate 2')
    return deck((maker, packet(keywords=[dict(BASE, keyword={'name': 'fabricate', 'value': 2})])), issuer('Guide', 1))


def test_servo_uses_creator_even_when_fabricating_creature_is_gone():
    g = fabricate()
    tokens = g.select(Selector(0, 'token-created'))
    assert len(tokens) == 2
    for edge in tokens:
        facts = {'actor': 'you', 'object': 'servo', 'token': True, 'amount': edge.quantity, 'object_controller': 'you'}
        pending = Observation('token-created', facts, {}, {'0': {'zone': 'exile'}})
        for change, expected in [
            ({}, True),
            ({'object_controller': 'opponent'}, False),
            ({'owner': 'opponent'}, False),
            ({'tapped': True}, False),
            ({}, True),
        ]:
            assert g.bind_pending(edge, replace(pending, facts=facts | change))[0] is expected


def test_fabricate_counter_needs_the_same_permanent_at_resolution():
    g = fabricate()
    counters = g.select(Selector(0, 'counter-placed'))
    assert len(counters) == 2
    for edge in counters:
        facts = {'actor': 'you', 'object': '0', 'amount': edge.quantity, 'counter_kind': '+1/+1'}
        for zone, expected in [('battlefield', True), ('graveyard', False), (None, None), ('battlefield', True)]:
            pending = Observation('counter-placed', facts, {}, {'0': {'zone': zone}, '1': {'zone': 'battlefield'}})
            assert g.bind_pending(edge, pending)[0] is expected


def spirit():
    """A second death-triggered maker with a different amount and no Saga."""
    line = 'When this token dies, create a Treasure token.'
    reward = effect(
        MAKE, subject=dict(TOKEN, controller='you'), definition=None, quantity=1, rule='treasure', result_id=None
    )
    death = dict(
        ACTION,
        kind='triggered',
        participants=[],
        triggers=[trigger('permanent-dies', subject='self')],
        effects=[reward],
        created_by=None,
        missing_trigger=None,
    )
    token = dict(SPIRIT, lines=[line], abilities=[death])
    make = effect(MAKE, quantity=1, result_id=None)
    source = card('Host', 'Sorcery', f'Create a Spirit creature token with "{line}"')
    return source, packet(spell([], make), tokens=[{'definition': 'spirit', 'token': token}])


def test_self_death_binds_creator_to_last_controller_even_after_sacrifice():
    g = deck(spirit())
    (edge,) = g.select(Selector(0, 'token-created', trigger='permanent-dies'))
    facts = {'actor': 'you', 'object': 'reward', 'token': True, 'object_controller': 'B', 'object_owner': 'B'}
    proof = ParticipantEvidence(edge, {}, {}, 'B')
    for event in ('permanent-dies', 'permanent-sacrificed'):
        for seat, expected in [('B', True), ('A', False), (None, None), ('B', True)]:
            prior = {
                'object': edge.object_id,
                'actor': 'you',
                'token': True,
                'origin': 'battlefield',
                'destination': 'graveyard',
                'object_owner': 'A',
            }
            if seat:
                prior['object_controller_before_move'] = seat
            death = Observation(event, prior, {}, completed=True)
            pending = Observation('token-created', facts, {}, participants=proof, trigger=death)
            assert g.bind_pending(edge, pending)[0] is expected
            assert (
                g.bind_pending(edge, replace(pending, trigger=replace(death, facts=prior | {'object': 'other'})))[0]
                is False
            )


def test_mana_symbol_belongs_to_the_offered_production():
    land = card('Garden', 'Land', '{T}: Add {G}.'), packet(activation(GREEN))
    g = deck(spirit(), land)
    for position, red, colorless in [(0, True, False), (1, False, False)]:
        (edge,) = g.select(Selector(position, 'mana-produced'))
        for symbol, expected in [('G', True), ('R', red), ('C', colorless), (None, None), ('G', True)]:
            facts = {'actor': 'you', 'object': edge.object_id, 'amount': 1, 'mana_symbol': symbol}
            assert g.bind_pending(edge, Observation('mana-produced', facts, {}))[0] is expected


def test_populate_uses_a_fresh_entry_and_preserves_each_selected_maker():
    copy = effect(
        MAKE, quantity=1, definition=None, rule='populate', result_id=None, subject=dict(TOKEN, controller='you')
    )
    gardens = [(card(name, 'Sorcery', 'Populate.'), packet(spell([], copy))) for name in ('Garden', 'Grove')]
    g = deck(spirit(), *gardens)
    (first,) = [e for e in g.select(Selector(1, 'token-created')) if e.template and e.template[0] == 0]
    facts = {'actor': 'you', 'object': 'new', 'token': True, 'original': f'token:{first.template}', 'amount': 1}
    for tapped, expected in [(False, True), (True, False), (False, True)]:
        pending = Observation('token-created', dict(facts, tapped=tapped), {})
        assert g.bind_pending(first, pending)[0] is expected
    (second,) = [e for e in g.select(Selector(2, 'token-created')) if e.template == first.key]
    assert not any(e.template == second.key for e in g.abilities)
    for original, expected in [(first.key, True), (first.template, False), (first.key, True)]:
        pending = Observation('token-created', dict(facts, original=f'token:{original}'), {})
        assert g.bind_pending(second, pending)[0] is expected


def test_bearer_must_belong_to_tempted_player():
    tempted = effect(event='ring-tempts', subject={'kind': 'player', 'player': 'you', 'guards': []})
    g = deck((card('Temptation', 'Sorcery', 'The Ring tempts you.'), packet(spell([], tempted))))
    (choice,) = g.select(Selector(0, 'ring-bearer-chosen'))
    for controller, expected in [('you', True), ('opponent', False), (None, None), ('you', True)]:
        facts = {'actor': 'you', 'object': 'c', 'origin': 'battlefield', 'object_controller': controller}
        pending = Observation('ring-bearer-chosen', facts, {'c': {'type_line': 'Creature'}})
        assert g.bind_pending(choice, pending)[0] is expected


def test_copy_needs_the_original_maker_even_with_its_immediate_parent_intact():
    copy = effect(
        MAKE, quantity=1, definition=None, rule='populate', result_id=None, subject=dict(TOKEN, controller='you')
    )
    gardens = [(card(name, 'Sorcery', 'Populate.'), packet(spell([], copy))) for name in ('Garden', 'Grove')]
    g = deck(spirit(), *gardens)
    (first,) = [e for e in g.select(Selector(1, 'token-created')) if e.template and e.template[0] == 0]
    (second,) = [e for e in g.select(Selector(2, 'token-created')) if e.template == first.key]
    facts = {'actor': 'you', 'object': 'new', 'token': True, 'original': f'token:{first.key}', 'amount': 1}
    pending = Observation('token-created', facts, {})
    partial = replace(g, abilities=tuple(e for e in g.abilities if e.key != first.template))
    assert partial.bind_pending(second, pending)[0] is None


def test_player_result_survives_empty_election_but_not_loss_of_all_targets():
    from pipeline.transforms.strategy.participant_assignments import Member
    from pipeline.transforms.strategy.tests.test_ability_compiler import ref
    from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named

    chosen = named(targeting=True, count={'kind': 'up-to', 'amount': 2})
    untap = effect(event='untap', subject=ref('chosen'))
    tempted = effect(event='ring-tempts', subject={'kind': 'player', 'player': 'you', 'guards': []})
    chapter = dict(
        ACTION,
        kind='triggered',
        participants=[chosen],
        triggers=[trigger('counter-placed', subject='self', actor='either')],
        effects=[untap, tempted],
        created_by=None,
        missing_trigger=None,
    )
    saga = card('Tale', 'Enchantment — Saga', 'I — Untap up to two target creatures. The Ring tempts you.')
    g = deck((saga, packet(chapter)))
    (edge,) = g.select(Selector(0, 'ring-tempts'))
    facts = {'actor': 'you', 'object': 'A', 'stack_identity': 'chapter'}
    for kinds, expected in [
        ((), True),
        (('Creature',), True),
        (('Land',), False),
        (('Land', 'Creature'), True),
        (('Land', 'Land'), False),
        ((None,), None),
        ((), True),
    ]:
        members = tuple(Member(str(i), 'object', controller='B', zone='battlefield') for i in range(1, len(kinds) + 1))
        proof = ParticipantEvidence(edge, {'chosen': members}, {}, 'A')
        current = {str(i): {'type_line': kind} for i, kind in enumerate(kinds, 1) if kind}
        initial = {str(i): {'type_line': 'Creature'} for i in range(1, len(kinds) + 1)}
        request = Observation('ring-tempts', facts, initial, current, participants=proof)
        assert g.bind_pending(edge, request)[0] is expected


def test_search_candidate_belongs_to_the_specified_library():
    from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ, ref

    own = {'kind': 'player', 'player': 'you', 'guards': []}
    find = effect(
        event='search-library',
        subject=ref('you'),
        library_owner=own,
        maximum=1,
        result_id='take',
        found=dict(OBJ, zone='library', fragment='t:forest', token=False),
    )
    g = deck((card('Survey', 'Sorcery', 'Search your library for a Forest card.'), packet(spell([], find))))
    (edge,) = g.select(Selector(0, 'search-library'))
    for seat, expected in [('you', True), ('opponent', False), ('A', True), ('B', False), (None, None), ('you', True)]:
        facts = {'actor': 'you', 'object': 'trees', 'token': False, 'origin': 'library', 'source_controller': 'A'}
        if seat:
            facts['object_owner'] = seat
        request = Observation('search-library', facts, {'trees': {'type_line': 'Basic Land — Forest'}})
        assert g.bind_pending(edge, request)[0] is expected
