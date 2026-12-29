"""Payment restrictions govern all origin grants and do not authorize casting."""

import pytest
from pydantic import ValidationError

from pipeline.transforms.strategy.provision_regulation import CastRule
from pipeline.transforms.strategy.regulations import resolve
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_regulate_routes import cast, grant, issuer, source

NO_MANA = "You can't spend mana to cast this spell."
RULE = {
    'operation': 'cast',
    'eligibility': 'subject == holder',
    'timing': None,
    'duration': 'while-source-applies',
    'consequence': {'kind': 'prohibit-mana'},
    'limit': None,
}


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


@pytest.mark.parametrize('origin', ['hand', 'graveyard'])
def test_a_mana_prohibition_still_applies_under_an_independent_grant(origin):
    graph = deck(issuer('Prohibited', NO_MANA, RULE, type_line='Creature'), grant('Enabler', scope=None))
    assert not graph.gaps

    def permitted(paid, *, subject='0', timing=True, enabled=True):
        proposal = cast(origin=origin, subject=subject)
        decisions = [
            r.bind(graph, proposal, source(r, active=r.edge.position == 0 or enabled))
            for r in graph.regulations_for(proposal)
        ]
        assert len(decisions) == 2
        return resolve(graph, proposal, decisions, ordinary=origin == 'hand', timing=timing, mana_spent=paid)

    assert permitted(0) is True
    assert permitted(1) is False
    assert permitted(None) is None
    assert permitted(1, subject='ally') is True
    assert permitted(0, timing=False) is False
    assert permitted(0, enabled=False) is (origin == 'hand')
    for illegal in (True, -1, 0.5):
        with pytest.raises(ValueError):
            permitted(illegal)


def test_identity_comparisons_are_typed_and_spending_is_not_a_limited_grant():
    for changes in ({'eligibility': 'subject == actor'}, {'limit': {'scope': 'grant', 'maximum': 1, 'reset': 'turn'}}):
        with pytest.raises(ValidationError):
            CastRule.model_validate(dict(RULE, kind='regulate', clause=NO_MANA) | changes)
