"""Controller-linked top cards on a real spell, including incomplete and crossed evidence."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import CandidatePool, Member, ParticipantEvidence
from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ, card, packet, ref
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, effect

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical participant declaration')


@pytest.fixture
def proposal(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    source = card(
        'Reality Shift', 'Instant', 'Exile target creature. Its controller manifests the top card of their library.'
    )
    top = named(
        'prefix',
        count={'kind': 'library', 'top': 1, 'owner': ref('body', via='controller-before-move')},
        eligible=dict(OBJ, zone='library', destination='battlefield', token=False),
    )
    spell = dict(
        ACTION,
        kind='spell',
        additional=None,
        participants=[
            named(
                'body',
                targeting=True,
                eligible=dict(OBJ, zone='battlefield', controller='either', fragment='t:creature'),
            ),
            top,
        ],
        effects=[
            effect(event='card-exiled', subject=ref('body')),
            effect(event='card-manifested', subject=ref('prefix')),
        ],
    )
    graph = deck(
        (source, packet(spell)),
        (card('Spellskite', 'Artifact Creature — Phyrexian Horror'), packet()),
        (card('Fiend Hunter', 'Creature — Human Cleric'), packet()),
        (source, packet(spell)),
    )
    (edge,) = graph.select(Selector(0, 'card-manifested'))
    body = Member('victim', 'object', 1, 'B', 'C', 'battlefield', False)
    first = Member('first', 'object', 2, owner='B', zone='library', token=False, facts={'library_rank': 1})
    second = replace(first, identity='second', facts={'library_rank': 2})
    pool = CandidatePool((first, second), complete=True, groups=('B',))
    proof = ParticipantEvidence(edge, {'body': (body,), 'prefix': (first,)}, {'prefix': pool}, 'A')
    facts = {
        'object': 'first',
        'actor': 'B',
        'object_owner': 'B',
        'token': False,
        'origin': 'library',
        'destination': 'battlefield',
        'library_rank': 1,
    }
    cards = {'victim': graph.cards[1], 'first': graph.cards[2], 'second': graph.cards[2]}
    assert edge.output
    return graph, edge, Observation(edge.output.event, facts, cards, cards, action=edge.source_id, participants=proof)


def test_same_controller_and_rank_without_a_successful_exile(proposal):
    graph, edge, p = proposal
    assert edge.output.position_matches(1) is None
    assert p.check(edge.output, holder='0', producer=True) is True
    assert graph.replace_pending(edge, p, ()).observed.completed
    assert graph.replace_pending(edge, replace(p, participants=None), ()).permitted is None
    assert graph.replace_pending(edge, replace(p, resolution={}), ()).permitted is None


@pytest.mark.parametrize(
    'case, expected',
    [
        ('second', False),
        ('actor', False),
        ('other_owner', False),
        ('lower', False),
        ('missing_rank', None),
        ('lost_type', False),
        ('lost_zone', False),
        ('absent', None),
        ('foreign', False),
        ('empty', False),
        ('token', False),
        ('destination', False),
        ('wrong_controller', False),
        ('unknown_controller', None),
    ],
)
def test_pending_prefix_is_bound_to_this_target_and_this_move(proposal, case, expected):
    graph, edge, p = proposal
    proof = p.participants
    (body,) = proof.assignments['body']
    changes = {
        'second': {'object': 'second'},
        'actor': {'actor': 'A'},
        'other_owner': {'actor': 'C', 'object_owner': 'C'},
        'lower': {'library_rank': 2},
        'missing_rank': {'library_rank': None},
        'token': {'token': True},
        'destination': {'destination': 'hand'},
    }
    if case == 'lost_type':
        p = replace(p, resolution=dict(p.objects, victim=dict(p.objects['victim'], type_line='Artifact')))
    if case == 'lost_zone':
        p = replace(p, resolution=dict(p.objects, victim=dict(p.objects['victim'], zone='graveyard')))
    if case == 'absent':
        proof = replace(proof, assignments={'body': (body,)})
    if case == 'empty':
        proof = replace(proof, pools={'prefix': CandidatePool((), complete=True, groups=('B',))})
    if case == 'foreign':
        (other,) = graph.select(Selector(3, 'card-manifested'))
        proof = replace(proof, edge=other)
    if case in ('wrong_controller', 'unknown_controller'):
        body = replace(body, controller='C' if case == 'wrong_controller' else None)
        proof = replace(proof, assignments=dict(proof.assignments, body=(body,)))
    changed = replace(p, participants=proof, facts=p.facts | changes.get(case, {}))
    assert graph.replace_pending(edge, changed, ()).permitted is expected


def test_current_supplier_and_prefix_cannot_be_borrowed(proposal):
    graph, edge, p = proposal
    proof = p.participants
    (body,) = proof.assignments['body']
    (first,) = proof.assignments['prefix']

    def result(target=body, top=first, current=p.resolution, **facts):
        evidence = replace(proof, assignments={'body': (target,), 'prefix': (top,)}, pools={})
        pending = replace(p, facts=p.facts | facts, resolution=current, participants=evidence)
        return graph.replace_pending(edge, pending, ()).permitted

    assert result() is True
    assert result(top=replace(first, facts={})) is None
    assert result(top=replace(first, owner=None)) is None
    assert result(top=replace(first, zone='graveyard')) is False
    assert result(top=replace(first, token=True)) is False
    assert result(target=replace(body, identity='first')) is False
    assert result(target=replace(body, resolution={'type_line': 'Artifact'})) is False
    assert result(object_controller='A') is False
    changed = dict(p.resolution, victim=dict(p.resolution['victim'], controller='C'))
    assert result(current=changed) is False
    assert result(current=changed, top=replace(first, owner='C'), actor='C', object_owner='C') is True


def test_no_implicit_assignment_or_authority(proposal):
    graph, edge, p = proposal

    def check(pending):
        return pending.check(edge.output, holder='0', producer=True)

    assert check(replace(p, action=None)) is None
    assert check(replace(p, producer_key=(3, 1, 'foreign'))) is False
    invalid = replace(p.participants, pools={'body': CandidatePool((), complete=True)})
    assert graph.replace_pending(edge, replace(p, participants=invalid), ()).permitted is None


def test_manifest_rechecks_shroud_on_the_target_at_resolution(proposal):
    graph, edge, pending = proposal
    for identity, keywords, expected in [
        ('first', ['Shroud'], True),
        ('victim', ['Shroud'], False),
        ('victim', None, None),
        ('victim', [], True),
    ]:
        current = dict(pending.objects)
        current[identity] = dict(current[identity], keywords=keywords)
        outcome = graph.replace_pending(edge, replace(pending, resolution=current), ())
        assert outcome.permitted is expected
        assert bool(outcome.observed) is (expected is True)
