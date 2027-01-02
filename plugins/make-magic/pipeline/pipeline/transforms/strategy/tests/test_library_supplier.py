"""The targeted move and the ordered choice share a supplier, not a completion."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import CandidatePool, Member, ParticipantEvidence
from pipeline.transforms.strategy.tests import test_linked_library_move as linked
from pipeline.transforms.strategy.tests.test_ability_compiler import ref
from pipeline.transforms.strategy.tests.test_library_participants import built

proposal = linked.proposal


@pytest.fixture
def moves(proposal):
    graph, manifest, entry = proposal
    (exile,) = graph.select(Selector(0, 'card-exiled'))
    facts = {
        'object': 'victim',
        'actor': 'B',
        'object_owner': 'C',
        'origin': 'battlefield',
        'destination': 'exile',
        'token': False,
    }
    proof = replace(entry.participants, edge=exile)
    move = Observation(
        'card-exiled', facts, entry.objects, entry.resolution, action=exile.source_id, participants=proof
    )
    return graph, exile, move, manifest, entry


@pytest.mark.skipif(not CANONICAL, reason='Canonical pending participant evidence')
def test_move_can_precede_the_library_choice(moves):
    graph, exile, move, manifest, entry = moves
    body = {'body': move.participants.assignments['body']}
    proof = ParticipantEvidence(exile, body, {}, 'A')
    pending = replace(move, participants=proof)
    assert graph.participants(exile, body, actor='A').possible is None
    no_use = {(exile.result_index, 'subject'): ()}
    assert graph.participants(exile, body, actor='A', uses=no_use).possible is None
    assert graph.replace_pending(exile, pending, ()).permitted is True
    partial = replace(proof, pools=move.participants.pools)
    assert graph.replace_pending(exile, replace(pending, participants=partial), ()).permitted is None
    assert graph.replace_pending(exile, replace(pending, facts=move.facts | {'object': 'first'}), ()).permitted is False
    assert graph.replace_pending(exile, replace(pending, resolution={'victim': {}}), ()).permitted is None
    artifact = {'victim': dict(move.objects['victim'], type_line='Artifact')}
    assert graph.replace_pending(exile, replace(pending, resolution=artifact), ()).permitted is False
    missing = replace(entry, participants=replace(proof, edge=manifest))
    assert graph.replace_pending(manifest, missing, ()).permitted is None


@pytest.mark.skipif(not CANONICAL, reason='Canonical pending participant evidence')
def test_supplied_library_evidence_is_still_checked(moves):
    graph, exile, move, _, _ = moves
    proof = move.participants
    (first,) = proof.assignments['prefix']

    def check(**changes):
        return graph.replace_pending(exile, replace(move, participants=replace(proof, **changes)), ()).permitted

    assert check() is True
    assert check(assignments=dict(proof.assignments, prefix=())) is False
    assert check(assignments=dict(proof.assignments, prefix=(replace(first, owner='C'),))) is False
    assert check(assignments=dict(proof.assignments, prefix=(replace(first, facts={}),))) is None
    assert check(pools={'prefix': CandidatePool((), complete=True, groups=('B',))}) is False
    assert check(assignments={'body': ()}, pools={}) is False
    assert check(assignments={'prefix': (first,)}) is None


@pytest.mark.skipif(not CANONICAL, reason='Canonical pending participant evidence')
def test_both_moves_depend_on_the_original_target_only(moves):
    graph, exile, move, manifest, entry = moves
    (target,) = graph.dependency_roles(manifest)['controller-before-move']

    def without(edge):
        return replace(
            graph,
            abilities=tuple(e for e in graph.abilities if e is not edge),
            _ordinary=tuple(pair for pair in graph._ordinary if pair[0] is not edge),
        )

    for edge, pending, sibling in ((exile, move, manifest), (manifest, entry, exile)):
        assert without(sibling).replace_pending(edge, pending, ()).permitted is True
        missing = without(target)
        assert missing.replace_pending(edge, pending, ()).permitted is None
        proof = pending.participants
        assert missing.participants(edge, proof.assignments, pools=proof.pools, actor=proof.actor).possible is None
        changed = replace(pending, facts=pending.facts | {'object': 'second'})
        assert missing.replace_pending(edge, changed, ()).permitted is False


@pytest.mark.skipif(CANONICAL, reason='Default declaration')
def test_default_linked_assignment_needs_both_members(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    graph, edge = built(owner=ref('target_1', via='controller-before-move'))
    body = Member('creature', 'object', 2, 'B', 'C', 'battlefield', False)
    top = Member('first', 'object', 3, owner='B', zone='library', token=False, facts={'library_rank': 1})
    groups = {'target_1': (body,), 'selected': (top,)}
    assert graph.participants(edge, groups, actor='A').possible is True
    assert graph.participants(edge, {'target_1': (body,)}, actor='A').possible is None
