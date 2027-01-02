"""Proposed changes preserve the typed schedule, selector and starting state."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.ability_restrictions import RestrictionFacts
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector, check_absence
from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ, card, packet, ref
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_grant_duration import combat
from pipeline.transforms.strategy.tests.test_provision_copies import candidate_graph
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_grant_shapes import STATIC, grant
from pipeline.transforms.strategy.tests.test_wc_participant_contract import effect, spell
from pipeline.transforms.strategy.tests.test_wc_target_eligibility import property_card


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def test_beginning_of_combat_checks_only_a_proposed_window():
    graph = combat()
    (edge,) = graph.select(Selector(0, 'untap'))
    losses = RestrictionFacts(edge.source_id, edge.object_id, lost_at_trigger=2, lost_at_resolution=2)
    assert graph.check_restrictions(edge, losses).possible is True
    for turn, main, expected in [
        ('a', False, True),
        ('b', False, False),
        ('a', True, False),
        ('a', None, None),
        (None, False, None),
        ('a', False, True),
    ]:
        facts = replace(losses, controller='a', turn_player=turn, main_phase=main, turn='t')
        result = graph.check_restrictions(edge, facts)
        assert result.at_trigger is expected and result.possible is expected


def test_entry_copy_takes_no_targets_on_either_scope():
    from pipeline.transforms.strategy.tests.test_wc_target_eligibility import selection

    # The positive targeting control must address a battlefield permanent.
    entry, _ = candidate_graph('entry')
    targeted = deck(selection(), (card('Body', 'Creature'), packet()))
    for graph, event, expected in [(entry, 'creature-copied', 'absence'), (targeted, 'card-exiled', 'supported')]:
        (edge,) = graph.select(Selector(0, event))
        for action in (None, edge.action_id):
            scope = Selector(0, 'became-target', line=edge.line, action=action)
            proof = check_absence(graph, scope, required=(replace(scope, event=event),))
            assert proof.status == expected
            proof.verify()


@pytest.mark.skipif(not CANONICAL, reason='Canonical direct author')
def test_suspicion_and_untap_need_a_change_of_state():
    for event, key, start in [('creature-suspected', 'suspected', False), ('untap', 'tapped', True)]:
        slot = named(targeting=True, eligible=dict(OBJ, fragment='t:creature', zone='battlefield', controller='either'))
        text = 'Suspect target creature.' if not start else 'Untap target creature.'
        source = card('Effect', 'Instant', text)
        graph = deck(
            (source, packet(spell([slot], effect(event=event, subject=ref('chosen'))))),
            (card('Body', 'Creature'), packet()),
        )
        (edge,) = graph.select(Selector(0, event))
        for prior, expected in [(start, True), (not start, False), (None, None), (start, True)]:
            facts = {'object': '1', 'actor': 'you', 'origin': 'battlefield', key: prior}
            response = graph.replace_pending(edge, Observation(event, facts, {'1': graph.cards[1]}), [])
            assert response.permitted is True
            assert (None if response.status == 'unknown' else bool(response.observed)) is expected


@pytest.mark.skipif(not CANONICAL, reason='Canonical direct author')
def test_ward_grant_keeps_native_trigger_and_excludes_other_types():
    holder = dict(OBJ, zone='battlefield', controller='you', fragment='t:creature')
    issue = grant({'keyword': 'ward', 'amount': 1}, subject=holder)
    guide = card('Guide', 'Artifact', 'Creatures you control have ward {1}.')
    graph = deck(
        (guide, packet(dict(STATIC, effects=[issue]))),
        property_card('Warder', 'Ward {2}'),
        (card('Rock', 'Artifact'), packet()),
    )
    (source,) = graph.select(Selector(0, 'ability-granted'))
    ward = graph.select(Selector(1, 'ability-countered'))
    assert not graph.select(Selector(2, 'ability-countered'))
    assert {a.granted_by for a in ward} == {None, source.key}
    assert len({a.action_id for a in ward}) == 2


@pytest.mark.skipif(not CANONICAL, reason='Canonical direct author')
def test_ward_only_counters_its_own_unpaid_targeting_action():
    graph = deck(property_card('Warder', 'Ward {2}'))
    (edge,) = graph.select(Selector(0, 'ability-countered'))
    trigger = Observation(
        'became-target', {'object': '0', 'actor': 'opponent', 'stack_identity': 'cast'}, {}, completed=True
    )
    for obj, paid, expected in [
        ('cast', False, True),
        ('other', False, False),
        ('cast', True, False),
        ('cast', None, None),
    ]:
        facts = {
            'object': obj,
            'actor': 'opponent',
            'origin': 'stack',
            'kind': 'ability',
            'ability_kind': 'triggered',
            'stack_identity': 'ward',
            'mana_ability': False,
            'counterable': True,
            'paid': paid,
        }
        proposal = Observation('ability-countered', facts, {}, trigger=trigger)
        assert graph.replace_pending(edge, proposal, []).permitted is expected


@pytest.mark.skipif(not CANONICAL, reason='Canonical direct author')
def test_moving_selected_equipment_requires_a_new_bearer():
    from pipeline.transforms.strategy.participant_assignments import Member, ParticipantEvidence

    body = named('body', eligible=dict(OBJ, zone='battlefield', fragment='t:creature'))
    gear = named('gear', count={'kind': 'any'}, eligible=dict(OBJ, zone='battlefield', fragment='t:equipment'))
    attach = effect(event='permanent-attached', source=ref('gear'), recipient=ref('body'))
    fit = card('Fit', 'Instant', 'Choose a creature and any number of Equipment. Attach them to it.')
    graph = deck(
        (fit, packet(spell([body, gear], attach))),
        (card('Bearer', 'Creature'), packet()),
        (card('Item', 'Artifact — Equipment'), packet()),
    )
    (edge,) = graph.select(Selector(0, 'permanent-attached'))
    target = Member('body', 'object', 1, 'you', 'you', 'battlefield', False)
    facts = {
        'object': 'body',
        'attachment': 'item',
        'actor': 'you',
        'origin': 'battlefield',
        'attachment_controller': 'you',
    }
    cards = {'body': graph.cards[1], 'item': graph.cards[2]}
    for prior, moved in [('other', True), ('body', False), ('other', True)]:
        item = Member('item', 'object', 2, 'you', 'you', 'battlefield', False, facts={'attached_to': prior})
        picks = ParticipantEvidence(edge, {'gear': (item,), 'body': (target,)}, {}, 'you')
        proposal = Observation('permanent-attached', facts, cards, cards, participants=picks)
        outcome = graph.replace_pending(edge, proposal, [])
        assert outcome.permitted and bool(outcome.observed) is moved
