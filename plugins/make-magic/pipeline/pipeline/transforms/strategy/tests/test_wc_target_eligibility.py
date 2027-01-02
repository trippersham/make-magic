"""Target restrictions follow the actual selector, object and source on the direct graph."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member, ParticipantEvidence
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    BASE,
    OBJ,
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
from pipeline.transforms.strategy.tests.test_wc_response_shapes import COUNTER, DIRECTED, SOURCE, responding
from pipeline.transforms.strategy.typed_guards import PredicateContext


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def property_card(name, clause, kind='Creature'):
    keyword = {'name': clause.split()[0].lower(), 'clause': clause}
    if not CANONICAL:
        keyword.update(value=None, mana=None, land_type=None)
    return card(name, kind, clause), packet(keywords=[dict(BASE, keyword=keyword)])


def selection(targeting=True, zone='battlefield', **fields):
    obj = dict(OBJ, fragment='t:creature', zone=zone, controller='either')
    chosen = named(targeting=targeting, eligible=obj)
    exile = dict(RESULT, event='card-exiled', subject=ref('chosen'))
    text = 'Exile target creature.' if targeting else 'Choose a creature. Exile it.'
    if zone == 'graveyard':
        text = 'Exile target creature card from a graveyard.'
    return card('Removal', 'Instant', text, **fields), declaration(dict(SPELL, targets=[chosen], effects=[exile]))


def test_only_battlefield_targets_are_barred_by_their_own_shroud():
    for targeting, zone, expected in [
        (True, 'battlefield', False),
        (False, 'battlefield', True),
        (True, 'graveyard', True),
    ]:
        graph = deck(selection(targeting, zone), property_card('Wall', 'Shroud'), (card('Bear', 'Creature'), packet()))
        assert not graph.gaps
        (edge,) = graph.select(Selector(0, 'card-exiled'))
        # A free occurrence name cannot identify the holder of the property.
        for identity, position, answer in [('1', 2, True), ('other', 1, expected), ('1', 2, True)]:
            target = Member(identity, 'object', position, zone=zone, token=False)
            assert graph.participants(edge, {'chosen': (target,)}, actor='A', stack_identity='cast').possible is answer


def test_triggered_selector_needs_the_effective_property_even_if_a_keyword_tag_remains():
    body = named(targeting=True, eligible=dict(OBJ, fragment='t:creature', zone='battlefield', controller='either'))
    tap = dict(RESULT, event='became-tapped', subject=ref('chosen'))
    entry = trigger('creature-enters-battlefield', subject='self')
    action = dict(TRIGGER, targets=[body], triggers=[entry], effects=[tap])
    source = card('Tidebinder', 'Creature', 'When this creature enters, tap target creature.')
    wall, property_doc = property_card('Wall', 'Shroud')
    graph = deck((source, declaration(action)), (dict(wall, keywords=['Shroud']), property_doc))
    (edge,) = graph.select(Selector(0, 'became-target'))
    (shroud,) = [e for e in graph.abilities if e.property_name == 'shroud']
    without = replace(graph, abilities=tuple(e for e in graph.abilities if e is not shroud))
    target = Member('chosen', 'object', 1, zone='battlefield')
    for view, expected in [(graph, False), (without, True), (graph, False)]:
        assert view.participants(edge, {'chosen': (target,)}, actor='you').possible is expected


def test_hexproof_depends_on_controller_not_owner_and_needs_both_sides():
    graph = deck(selection(), property_card('Guarded', 'Hexproof'))
    (edge,) = graph.select(Selector(0, 'became-target'))
    for actor, controller, answer in [
        ('A', 'A', True),
        ('B', 'A', False),
        (None, 'A', None),
        ('A', None, None),
        ('you', 'opponent', False),
        ('B', 'B', True),
    ]:
        target = Member('body', 'object', 1, controller, 'B', 'battlefield')
        assert graph.participants(edge, {'chosen': (target,)}, actor=actor).possible is answer


@pytest.mark.parametrize(('source', 'answer'), [({'colors': ['R']}, False), ({'colors': ['U']}, True), ({}, None)])
def test_protection_checks_the_actual_source(source, answer):
    graph = deck(selection(**source), property_card('Shield', 'Protection from red'))
    (edge,) = graph.select(Selector(0, 'became-target'))
    target = Member('body', 'object', 1, zone='battlefield')
    forged = PredicateContext({'source': 'other'}, {'other': {'colors': ['U']}})
    assert graph.participants(edge, {'chosen': (target,)}, actor='A', context=forged).possible is answer


@pytest.mark.skipif(not CANONICAL, reason='Canonical response declarations')
def test_permanent_responses_exclude_player_and_stack_only_selectors():
    graph = deck(
        (SOURCE, packet(responding(DIRECTED))),
        (card('Rebuff', 'Instant', COUNTER['clause']), packet(responding(COUNTER))),
        property_card('Curse', 'Enchant player', 'Enchantment — Aura'),
        selection(),
        (card('Another', 'Instant', COUNTER['clause']), packet(responding(COUNTER))),
    )
    assert not graph.gaps
    (redirect,) = graph.select(Selector(0, 'became-target'))
    (shield,) = graph.select(Selector(1, 'spell-countered'))
    (aura,) = [edge for edge in graph.abilities if edge.property_name == 'enchant']
    (aim,) = graph.select(Selector(3, 'became-target'))
    (other,) = graph.select(Selector(4, 'spell-countered'))
    view = graph.traverse()
    assert view.response(shield, aim, target=0).selected is True
    assert view.response(shield, aura, target='you').selected is False
    assert view.response(shield, other, target=3).selected is False
    assert view.response(shield, aim, target=None).selected is None
    assert view.response(redirect, aura, target='you', replacement=0).possible is False
    assert view.response(redirect, shield, target=3, replacement=0).possible is False


@pytest.mark.skipif(not CANONICAL, reason='Canonical response declarations')
def test_pending_redirect_preserves_the_selected_stack_occurrence():
    graph = deck((SOURCE, packet(responding(DIRECTED))), selection())
    (edge,) = graph.select(Selector(0, 'became-target'))
    facts = {
        'object': '0',
        'actor': 'opponent',
        'source': '0',
        'origin': 'battlefield',
        'redirected': True,
        'targeting_controller': 'opponent',
        'targeting_source': 'aim',
        'stack_identity': 'use',
        'activation_id': 'use',
    }
    target = Member('aim', 'spell', 1, 'opponent', zone='stack')
    for current, expected in [
        (target, True),
        (replace(target, zone='graveyard'), False),
        (replace(target, zone=None), None),
        (replace(target, identity='other'), False),
        (target, True),
    ]:
        evidence = ParticipantEvidence(edge, {'selected': (current,)}, {}, 'you')
        pending = Observation(
            'became-target', facts, {'0': graph.cards[0]}, action=edge.source_id, participants=evidence
        )
        assert graph.replace_pending(edge, pending, ()).permitted is expected
        crossed = replace(pending, facts=dict(facts, selected_object='unrelated'))
        assert graph.replace_pending(edge, crossed, ()).permitted is False


@pytest.mark.skipif(CANONICAL, reason='Archived token supplier fixture')
def test_only_the_token_with_shroud_is_protected():
    from pipeline.transforms.strategy.tests.test_wc_token_shroud import target_graph

    graph = target_graph(0)
    (edge,) = graph.select(Selector(3, 'became-target'))
    assert len(graph.tokens) == 4
    for token in graph.tokens:
        target = Member(f'token:{token.maker}', 'object', 0, 'you', zone='battlefield', token=True)
        expected = 'shroud' not in token.keywords
        assert graph.participants(edge, {'body': (target,)}, actor='you').possible is expected
    maker = Member('maker', 'object', 0, 'you', zone='battlefield', token=False)
    assert graph.participants(edge, {'body': (maker,)}, actor='you').possible is True


@pytest.mark.skipif(not CANONICAL, reason='Canonical Aura cast selection')
def test_player_aura_selects_one_player_without_a_permanent_target():
    graph = deck(
        property_card('Curse', 'Enchant player', 'Enchantment — Aura'),
        property_card('Bond', 'Enchant creature', 'Enchantment — Aura'),
    )
    (player,) = [port for edge, port in graph.secondary if edge.position == 0]
    assert player.event == 'became-target' and player.subject == 'player' and player.origin is None
    (creature,) = [p for e, p in graph.secondary if e.position == 1 and p.event == player.event]
    facts = {'actor': 'you', 'object': 'defender', 'kind': 'player', 'targeting_kind': 'spell', 'targeting_cast': True}
    target = Observation(player.event, facts, {})
    assert target.check(creature, holder='1', producer=True) is False
    for fields, expected in [
        ({'target_count': 1}, True),
        ({'target_count': 2}, False),
        ({'kind': 'object'}, False),
        ({'kind': None}, None),
        ({'targeting_kind': 'ability'}, False),
        ({'targeting_cast': False}, False),
        ({'targeting_cast': None}, None),
        ({'origin': 'battlefield'}, False),
        ({'target_count': 1}, True),
    ]:
        offered = replace(target, facts=facts | fields)
        assert offered.check(player, holder='0', producer=True) is expected


@pytest.mark.parametrize('shared', [False, True])
def test_sacrifice_uses_its_own_selection_even_with_the_same_creature_filter(shared):
    eligible = dict(OBJ, fragment='t:creature', controller='either', zone='battlefield')
    targets = [named('chosen', targeting=True, eligible=eligible)]
    tap = dict(RESULT, event='became-tapped', subject=ref('chosen'))
    if not shared:
        targets.append(named('other', eligible=eligible))
    sacrifice = dict(RESULT, event='permanent-sacrificed', subject=ref('chosen' if shared else 'other'))
    text = 'Tap target creature. ' + (
        'Its controller sacrifices it.' if shared else 'Each player sacrifices a creature.'
    )
    move = declaration(dict(SPELL, targets=targets, effects=[tap, sacrifice]))
    listen = trigger('permanent-sacrificed', fragment='t:creature', actor='either')
    listener = declaration(
        dict(TRIGGER, triggers=[listen], effects=[dict(RESULT, event='draw-a-card', subject=ref('you'), quantity=1)])
    )
    graph = deck(
        (card('Test', 'Sorcery', text), move),
        property_card('Hidden', 'Shroud'),
        (card('Bear', 'Creature'), packet()),
        (card('Watch', 'Enchantment', 'Whenever a creature is sacrificed, draw a card.'), listener),
    )
    assert not graph.gaps
    result = graph.traverse()
    assert not result.unresolved
    assert {p.position for p in result.paths} == ({2} if shared else {1, 2})
