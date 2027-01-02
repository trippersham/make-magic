"""Resolution counts and replay must agree on teams and pool completeness."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.participant_assignments import CandidatePool, Member, ParticipantEvidence, Population
from pipeline.transforms.strategy.regulations import Source
from pipeline.transforms.strategy.tests import test_wc_population as p

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical population declarations')


@pytest.fixture
def geyser():
    source = p.card('Mana Geyser', 'Sorcery', 'Add {R} for each tapped land your opponents control.')
    lands = dict(
        p.OBJ,
        zone='battlefield',
        controller='opponent',
        fragment='t:land',
        snapshot='resolution',
        guards=[p.guard('event.tapped')],
    )
    graph = p.build(source, p.SPELL, p.mana('R', p.SIZE), lands)
    assert not graph.gaps
    (edge,) = [a for a in graph.abilities if a.output and a.output.event == 'mana-produced']
    ally = Member(
        'ally', 'object', controller='b', zone='battlefield', facts={'tapped': True}, resolution={'type_line': 'Land'}
    )
    return graph, edge, ally


def pending(graph, edge, evidence, symbol, amount):
    event = Observation(
        'mana-produced',
        {'object': edge.object_id, 'actor': 'you', 'amount': amount, 'mana_symbol': symbol},
        {},
        participants=evidence,
    )
    return graph.replace_pending(edge, event, ()).permitted


def test_unknown_opposition_cannot_prove_a_count(geyser):
    graph, edge, ally = geyser
    pool = CandidatePool((ally,), True)
    assert p.read(graph, edge, ally).amount is None
    evidence = ParticipantEvidence(edge, {'team': (ally,)}, {'team': pool}, 'a')
    assert pending(graph, edge, evidence, 'R', 1) is None
    assert pending(graph, edge, replace(evidence, assignments={'team': ()}), 'R', 1) is None
    assert graph.participants(edge, evidence.assignments, pools=evidence.pools, actor='a').possible is None


def test_only_opposing_lands_supply_mana(geyser):
    graph, edge, ally = geyser
    enemy = replace(ally, identity='enemy', controller='c')
    source = Source(holder=edge.object_id, controller='a', active=True, opponents=('c',))
    proof = Population(edge, 'team', 'a', 'resolution', CandidatePool((ally,), True), affiliations=source)
    assert graph.population_value(edge, proof, actor='a').amount == 0
    pool = CandidatePool((ally, enemy), True)
    counted = graph.population_value(edge, replace(proof, pool=pool), actor='a')
    assert (counted.members, counted.amount) == (('enemy',), 1)
    evidence = ParticipantEvidence(edge, {'team': (enemy,)}, {'team': pool}, 'a', affiliations=source)
    assert pending(graph, edge, evidence, 'R', 1) is True
    assert pending(graph, edge, evidence, 'R', 2) is False
    assert pending(graph, edge, replace(evidence, assignments={'team': (ally,)}), 'R', 1) is False
    for change in (
        {'holder': 'other'},
        {'controller': 'b'},
        {'opponents': ('c', 'c')},
        {'opponents': ('a',)},
        {'opponents': None},
        {'opponents': ('either',)},
    ):
        invalid = source.model_copy(update=change)
        assert graph.population_value(edge, replace(proof, affiliations=invalid), actor='a').amount is None


@pytest.mark.parametrize('complete', ['false', 1, False, None])
def test_only_boolean_true_proves_a_complete_graveyard(complete):
    graph = p.songs(p.graveyard())
    (edge,) = [a for a in graph.abilities if a.output and a.output.event == 'mana-produced']
    own = p.creature('one')
    assert p.read(graph, edge, own, complete=complete).amount is None
    evidence = ParticipantEvidence(edge, {'team': (own,)}, {'team': CandidatePool((own,), complete)}, 'a')
    assert pending(graph, edge, evidence, 'B', 1) is None
