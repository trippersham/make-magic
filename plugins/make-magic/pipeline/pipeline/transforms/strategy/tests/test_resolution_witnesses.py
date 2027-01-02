"""A proposal can rely only on the supplied holder and the relevant snapshot."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.attachment_rules import AttachmentRules
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import card, packet, trigger
from pipeline.transforms.strategy.tests.test_attack_tap_evidence import PORT
from pipeline.transforms.strategy.tests.test_combat_entry import attack
from pipeline.transforms.strategy.tests.test_damage_rules import proposed
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_flying_block import DRUID
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, effect


def test_declaration_needs_haste_on_the_fresh_attacker_only():
    fresh = attack(source='0', entered_this_turn=True)
    for keywords, expected in [([], False), (['Haste'], True), (None, None)]:
        sample = replace(fresh, objects={'0': dict(DRUID, keywords=keywords), '1': dict(DRUID, keywords=['Haste'])})
        assert sample.check(PORT, holder='0', producer=True) is expected
        assert sample.check(PORT, holder='0') is True
        assert replace(sample, completed=True).check(PORT, holder='0', producer=True) is True


@pytest.mark.parametrize('role,state', [('attacker', 'attacking'), ('blocker', 'blocking')])
def test_damage_requires_the_supplied_combat_role_to_persist(role, state):
    graph = deck((card('Attacker', 'Creature'), packet()))
    for active, expected in [(True, True), (False, False), (None, None)]:
        hit = proposed(combat=True, combat_role=role, **{state: active})
        hit.objects['0'] = DRUID
        assert graph.external_damage(replace(hit, event='combat-damage-dealt'), ()).permitted is expected
    assert graph.external_damage(proposed(combat=False, attacking=False), ()).permitted is True


def test_hexproof_on_the_current_recipient_uses_its_controller():
    for keywords, expected in [(['Hexproof'], False), ([], True), (None, None)]:
        rules = AttachmentRules((), effective={'1': dict(DRUID, keywords=keywords)})
        for side, other in [('you', 'opponent'), ('opponent', 'you')]:

            def allowed(who, target, rules=rules, side=side):
                return rules.target_legal(target, source={}, controller=who, object_controller=side)

            assert allowed(other, '1') is expected
            assert allowed(other, '0') is True
            assert allowed(side, '1') is True


@pytest.fixture
def proliferate():
    from pipeline.transforms.strategy.tests.test_wc_entry_counter_view import prohibitions

    text = 'Whenever Kilo becomes tapped, proliferate.'
    row = dict(
        ACTION,
        kind='triggered',
        created_by=None,
        missing_trigger=None,
        participants=[],
        triggers=[trigger('became-tapped', subject='self', actor='either')],
        effects=[
            effect(event='proliferate', optional=False, subject={'kind': 'player', 'player': 'you', 'guards': []})
        ],
    )
    graph = deck(
        (card('Kilo, Apogee Mind', 'Legendary Artifact Creature — Robot Artificer', text), packet(row)), prohibitions()
    )
    (maker,) = graph.select(Selector(0, 'proliferate'))
    tap = Observation('became-tapped', {'object': '0', 'source': '0', 'actor': 'you', 'has_counter': True}, {})

    def check(*, prohibited=False, **facts):
        o = Observation(
            'proliferate',
            dict(object='you', source='0', actor='you', **facts),
            {'0': graph.cards[0], 'body': dict(DRUID, keywords=['Shroud'])},
            action=maker.source_id,
            trigger=tap,
        )
        return graph.replace_pending(maker, o, graph.modifiers if prohibited else ())

    return check


@pytest.mark.skipif(not CANONICAL, reason='Canonical player result')
def test_proliferate_is_untargeted_and_needs_a_current_mark_on_each_chosen_recipient(proliferate):
    assert proliferate().permitted is True
    for choice in [{'player': 'B'}, {'selected_object': 'body', 'selected_controller': 'opponent'}]:
        for count, marked, expected in [
            (3, True, True),
            (0, False, False),
            (None, None, None),
            (True, True, None),
            (0, True, False),
        ]:
            result = proliferate(**choice, counter_kind='charge', counter_count=count, has_counter=marked)
            assert result.permitted is expected
            assert len(result.consequences) == int(expected is True)
        assert proliferate(**choice, has_counter=False).permitted is False
        assert proliferate(**choice).permitted is None


@pytest.mark.skipif(not CANONICAL, reason='Canonical player result')
def test_proliferation_uses_each_witnessed_kind_once_and_preserves_the_cause(proliferate):
    for selection, target, kinds in [
        ({'player': 'B', 'rad_counters': 2, 'poison_counters': 4}, 'B', {'rad', 'poison'}),
        ({'player': 'C', 'rad_counters': 2, 'poison_counters': 0}, 'C', {'rad'}),
        (
            {'selected_object': 'body', 'selected_controller': 'opponent', 'counter_kind': '-1/-1', 'counters': 3},
            'body',
            {'-1/-1'},
        ),
    ]:
        result = proliferate(**selection, has_counter=True)
        assert result.observed and len(result.consequences) == len(kinds)
        assert {o.facts['counter_kind'] for o in result.consequences} == kinds
        for child in result.consequences:
            assert child.trigger is result.observed and child.completed
            assert child.producer_key == result.observed.producer_key
            assert child.event == 'counter-placed'
            assert child.facts['object'] == target and child.facts['amount'] == 1


def test_only_a_declaration_can_supply_a_tap_and_only_without_vigilance():
    from pipeline.transforms.strategy.card_rules import Endpoint

    tap = Endpoint(event='became-tapped', subject='self', actor='either', fragment='')
    for keywords, expected in [([], True), (['Vigilance'], False), (None, None)]:
        event = replace(attack(source='0'), objects={'0': dict(DRUID, keywords=keywords, tapped=False)})
        assert event.check(tap, holder='0') is expected
        assert event.check(tap, holder='1') is False
        assert replace(event, event='creature-enters-battlefield').check(tap, holder='0') is False
        assert replace(event, facts=dict(event.facts, declared=False)).check(tap, holder='0') is False


@pytest.mark.skipif(not CANONICAL, reason='Canonical permissions')
def test_defending_lands_and_controller_qualify_the_same_walk_restriction():
    from pipeline.transforms.strategy.corpus_properties import landwalk_prohibits
    from pipeline.transforms.strategy.tests.test_wc_land import hazezon

    g = deck(hazezon())
    (walk,) = g.select(Selector(0, property_name='landwalk'))
    for line, owner, expected in [
        ('Land — Desert', 'p', True),
        ('Land — Forest', 'p', False),
        ('Land — Desert', 'q', False),
        ('Land — Desert', None, None),
    ]:
        land = {'type_line': line, 'object_controller': owner}
        assert landwalk_prohibits(walk, DRUID, 'p', [land]) is expected
        assert landwalk_prohibits(walk, {'type_line': 'Artifact'}, 'p', [land]) is False


@pytest.mark.skipif(not CANONICAL, reason='Canonical permissions')
def test_origin_permission_only_changes_the_same_native_land_play():
    from pipeline.transforms.strategy.provision_land import authorized_entry, available_play
    from pipeline.transforms.strategy.regulation_discovery import LandRegulation
    from pipeline.transforms.strategy.tests.test_wc_land import DESERT, PLAY, facts, hazezon

    g = deck(hazezon(), (card('Desert', 'Land — Desert'), packet()))
    a = replace(PLAY, subject='1', actor='you', source_zone='graveyard')
    (r,) = g.discover_regulations(a)
    member = replace(DESERT, identity='1', position=1, owner='you')
    assert isinstance(r, LandRegulation) and r.bound and member.resolution
    f = replace(facts(r), controller='you', turn_player='you')
    move = Observation(
        'land-enters-battlefield',
        {
            'actor': 'you',
            'object': '1',
            'source': '1',
            'token': False,
            'origin': 'graveyard',
            'destination': 'battlefield',
            'played': True,
        },
        {'1': member.resolution},
    )
    for change, expected in [
        ({}, True),
        ({'destination': 'hand'}, False),
        ({'object': '2'}, False),
        ({'played': False}, False),
        ({'cast': True}, False),
        ({'origin': 'hand'}, False),
    ]:
        assert authorized_entry(g, r.bound, a, member, f, replace(move, facts=move.facts | change)) is expected
    assert authorized_entry(g, r.bound, a, member, replace(f, applies=False), move) is False
    assert authorized_entry(g, r.bound, a, member, replace(f, applies=None), move) is None
    assert available_play(1, 0) is False
    assert available_play(1, 1) is True
    assert available_play(None, 0) is None
    assert available_play(True, 0) is None


@pytest.mark.skipif(not CANONICAL, reason='Canonical player result')
def test_proliferate_count_and_mixed_roles_need_independent_stock(proliferate):
    for choice in [{'player': 'B'}, {'selected_object': 'body'}]:
        for count, expected in [(0, False), (2, True), (None, None)]:
            assert proliferate(**choice, counters=count).permitted is expected
    for poison, expected in [(0, False), (2, True), (None, None)]:
        result = proliferate(
            selected_object='body',
            selected_controller='opponent',
            player='B',
            charge_counters=2,
            poison_counters=poison,
        )
        assert result.permitted is expected
        if expected:
            assert {(c.facts['object'], c.facts['counter_kind']) for c in result.consequences} == {
                ('body', 'charge'),
                ('B', 'poison'),
            }


@pytest.mark.skipif(not CANONICAL, reason='Canonical player result')
def test_proliferation_does_not_override_a_placement_prohibition(proliferate):
    for banned in (False, True, False):
        result = proliferate(
            selected_object='body', selected_controller='you', counter_kind='slime', counter_count=1, prohibited=banned
        )
        assert result.permitted is True and result.observed
        assert len(result.consequences) == int(not banned)
