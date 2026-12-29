"""Consumer challenges for targeting and a later return from the same spell."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import provision_values as values
from pipeline.transforms.strategy.action_values import action_values
from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.benchmark_continuity import compare_graphs
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector, compile_graph, observe
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.tests.test_ability_compiler import TRIGGER, card, packet, ref, trigger
from pipeline.transforms.strategy.tests.test_optional_outcomes import DRAW_OFFER
from pipeline.transforms.strategy.tests.test_schedule_transfer import CAST, GROUP_ENTRY, LATER, TEXT, _group_return
from pipeline.transforms.strategy.tests.test_trigger_links import record


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def _target_graph(offer, opposing):
    clause = 'Whenever a permanent you control becomes the target of a spell or ability an opponent controls'
    guard = {
        'slot': 'object',
        'snapshot': 'objects',
        'fragment': '',
        'condition': 'event.object_controller == "you"',
    }
    match = trigger('became-target', actor='opponent', origin='battlefield', guards=[guard])
    draw = dict(DRAW_OFFER, result_id=None, conditions=[offer])
    listener = dict(TRIGGER, moves_library=True, triggers=[dict(match, role='target')], effects=[draw])
    cards = [card('Lookout', 'Creature', f'{clause}, you may draw a card.'), card('Delay', 'Instant', TEXT)]
    docs = [packet(listener), packet(CAST, LATER)]
    return compile_graph(
        cards,
        {c['oracle_id']: record(c, doc) for c, doc in zip(cards, docs, strict=True)},
        set(load_assets().events),
        opposing_targeters=frozenset({1}) if opposing else frozenset(),
    )


def test_optional_draw_requires_targeting_by_an_opponent_and_preserves_the_offer():
    traversals = []
    for offer in ('may draw a card', 'you may draw a card.'):
        for opposing in (True, False, True):
            graph = _target_graph(offer, opposing)
            assert not graph.gaps
            (draw,) = graph.select(Selector(0, 'draw-a-card', trigger='became-target', actor='you', optional=True))
            assert draw.quantity == 1 and draw.printed_result and draw.printed_result.conditions == [offer]
            proof = observe(graph, Selector(1, 'became-target'), Selector(0, 'draw-a-card'), participant=0)
            proof.verify()
            assert proof.status == ('supported' if opposing else 'unknown')
            assert len(proof.witnesses) == int(opposing)
        traversals.append(graph.traverse())
    delta = compare_graphs(*traversals)
    assert not delta.abilities.lost and not delta.abilities.gained
    assert not delta.paths.lost and not delta.paths.gained


def test_delayed_return_needs_the_same_exile_but_cannot_use_a_local_success_from_another_action():
    broken = _group_return(result={'after': [ref('gone', 'action')]})
    assert broken.gaps and not broken.select(Selector(0, GROUP_ENTRY))
    assert broken.select(Selector(0, 'card-exiled')) and broken.select(Selector(0, 'token-created'))
    graph = _group_return()
    assert not graph.gaps
    (exile,) = graph.select(Selector(0, 'card-exiled'))
    (entry,) = graph.select(Selector(0, GROUP_ENTRY, kind='delayed'))
    assert graph.dependency_roles(entry) == {'subject': (exile,)}
    assert entry.action_id != exile.action_id
    action = action_values(graph, exile, identity='cast', actor='you', chosen_x=2)
    context = values.ValueContext(exile.source_id, action=action, resolves=True)
    members = tuple(Member(key, 'object', 1, zone='battlefield') for key in ('a', 'b'))
    proposal = values.propose(graph, exile, context, {'body': members})
    assert proposal.possible is True and proposal.values[0].amount == 2
    objects: dict[str, dict] = dict.fromkeys(('a', 'b', 'unselected'), graph.cards[1])
    facts = {'actor': 'you', 'object': 'a', 'cast_id': 'cast', 'origin': 'battlefield', 'token': False}
    pending = Observation(
        'card-exiled', facts, objects, resolution=objects, announcement=action, participants=proposal.selection.evidence
    )
    for change, expected in (
        ({}, True),
        ({'origin': 'hand'}, False),
        ({'origin': None}, None),
        ({'object': 'unselected'}, False),
        ({'cast_id': 'stale'}, None),
        ({'object': 'b'}, True),
    ):
        assert graph.bind_pending(exile, replace(pending, facts=facts | change))[0] is expected
    assert graph.bind_pending(exile, replace(pending, participants=None))[0] is None
    assert graph.bind_pending(exile, pending)[0] is True
