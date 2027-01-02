"""An implicit token choice still identifies one original at resolution."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import ParticipantEvidence
from pipeline.transforms.strategy.tests.test_ability_compiler import TOKEN, watcher
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_populate import COPY, SOURCE, document, supplier


@pytest.fixture
def copying(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    implicit = document(None, dict(COPY, subject=TOKEN))
    graph = deck((SOURCE, implicit), supplier('One'), supplier('Two'), watcher('token-created'))
    assert not graph.gaps and not graph.incomplete
    first, second = graph.select(Selector(0, 'token-created'))
    (listener,) = graph.select(Selector(3, trigger='token-created'))
    assert first.template != second.template
    evidence = ParticipantEvidence(first, {}, {}, 'A')
    facts = {
        'actor': 'you',
        'object_controller': 'A',
        'token': True,
        'object': 'new',
        'original': f'token:{first.template}',
    }
    pending = Observation('token-created', facts, {'new': {'type_line': 'Creature — Spirit'}}, participants=evidence)
    return graph, first, second, listener, pending


def test_same_characteristics_do_not_identify_the_selected_maker(copying):
    graph, first, second, listener, pending = copying
    other = f'token:{second.template}'

    def check(proposal, expected):
        outcome = graph.replace_pending(first, proposal, ())
        assert outcome.permitted is expected
        assert graph.matches_outcome(listener, outcome) is expected
        assert (outcome.observed is not None) is (expected is True)
        return outcome

    facts = pending.facts
    check(pending, True)
    for change in (
        {'original': other},
        {'object': facts['original']},
        {'source': str(second.template[0])},
        {'actor': 'opponent'},
        {'object_controller': 'B'},
        {'token': False},
    ):
        check(replace(pending, facts=facts | change), False)
    check(replace(pending, producer_key=second.key), False)
    crossed = replace(pending.participants, edge=second)
    check(replace(pending, participants=crossed, facts=facts | {'object_controller': None}), False)
    check(replace(pending, participants=None), None)
    check(replace(pending, facts={k: v for k, v in facts.items() if k != 'original'}), None)
    check(replace(pending, facts=facts | {'original': None}), None)

    outcome = check(pending, True)
    seen = outcome.observed
    assert seen and seen.completed and not outcome.proposed.completed
    check(seen, False)
    crossed = replace(seen, facts=seen.facts | {'original': other})
    assert graph.matches_outcome(listener, replace(outcome, observed=crossed)) is False
    assert graph.matches_outcome(listener, outcome) is True


@pytest.mark.parametrize(
    'change,expected',
    [
        ({'type_line': 'Land'}, False),
        ({'controller': 'B'}, False),
        ({'controller': 'opponent'}, False),
        ({'zone': 'graveyard'}, False),
        ({'token': False}, False),
        ({'type_line': None}, None),
        ({'controller': None}, None),
        ({'controller': 'either'}, None),
        ({'controller': 'you'}, True),
        ({'zone': None}, None),
        ({'token': None}, None),
    ],
)
def test_only_the_original_can_supply_current_eligibility(copying, change, expected):
    graph, first, second, listener, pending = copying
    spirit = {'type_line': 'Creature — Spirit', 'controller': 'A', 'zone': 'battlefield', 'token': True}
    original = pending.facts['original']
    other = f'token:{second.template}'
    for snapshot, want in ((spirit, True), (spirit | change, expected), (spirit, True)):
        proposal = replace(pending, resolution={original: snapshot, other: spirit})
        outcome = graph.replace_pending(first, proposal, ())
        assert outcome.permitted is want
        assert graph.matches_outcome(listener, outcome) is want
