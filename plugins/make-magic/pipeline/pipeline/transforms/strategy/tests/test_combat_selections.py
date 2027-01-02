"""Bind the actual attacking entrant to its selection on the triggering attack."""

from dataclasses import replace

from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import CandidatePool, Member, ParticipantEvidence
from pipeline.transforms.strategy.tests.test_ability_compiler import card, packet
from pipeline.transforms.strategy.tests.test_combat_entry import entry, placement, scout
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_default_roles import declaration


def test_attacking_entry_uses_the_offered_selection(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    graph = deck(
        (scout(), declaration(placement())),
        (card('Master of Cruelties', 'Creature — Demon'), packet()),
        (card('Other', 'Creature — Demon'), packet()),
    )
    (edge,) = graph.select(Selector(0, 'creature-enters-battlefield'))
    first, second = (
        Member(str(i), 'object', i, owner='you', token=False, zone='hand', resolution=graph.cards[i]) for i in (1, 2)
    )
    pools = {'chosen': CandidatePool((first, second), complete=True)}
    proof = ParticipantEvidence(edge, {'chosen': (first,)}, pools, 'you')
    for supplied, expected in [
        (proof, True),
        (replace(proof, assignments={'chosen': ()}), False),
        (replace(proof, assignments={'chosen': (second,)}), False),
        (replace(proof, assignments={}), None),
        (replace(proof, edge=replace(edge)), False),
        (replace(proof, actor='opponent'), False),
        (replace(proof, assignments={'chosen': (replace(second, identity='1'),)}), False),
        (proof, True),
    ]:
        observed = replace(entry(), participants=supplied)
        result = graph.attacking_entry(edge, first, entry=observed)
        assert result.enters is expected and result.attacking is expected
        assert observed.trigger
        assert len(graph.combat_triggers(edge, [observed.trigger]).triggers) == 1
    assert graph.attacking_entry(edge, first, entry=entry()).attacking is True
    assert graph.attacking_entry(edge, first).attacking is True
