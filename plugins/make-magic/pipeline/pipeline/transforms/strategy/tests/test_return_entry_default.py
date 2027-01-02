"""An ordinary return proposes untapped entry before other effects modify it."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ, RESULT, TRIGGER, card, packet, ref, trigger
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.tests.test_wc_default_roles import declaration
from pipeline.transforms.strategy.tests.test_wc_return_continuity import proposal


@pytest.mark.skipif(not CANONICAL, reason='Canonical return evidence')
def test_return_default_respects_explicit_entry_evidence():
    event = 'recursion-from-graveyard'
    move = dict(
        RESULT,
        event=event,
        subject=ref('chosen'),
        destination='battlefield',
        entry_controller='you',
        tapped=None,
        optional=False,
    )
    target = named(
        'chosen', targeting=True, eligible=dict(OBJ, zone='graveyard', controller='either', fragment='t:creature')
    )
    action = dict(TRIGGER, triggers=[trigger('spell-cast', subject='self')], targets=[target], effects=[move])
    caster = card(
        'Caller',
        'Creature',
        'When you cast this spell, return target creature card from your graveyard to the battlefield.',
    )
    graph = deck((caster, declaration(action)), (card('Scout', 'Creature — Human'), packet()))
    (edge,) = graph.select(Selector(0, event))
    member = Member('selected', 'object', 1, owner='Ada', zone='graveyard', token=False)
    pending = proposal(graph, edge, member)
    for changes, expected in [
        ({}, False),
        ({'tapped': False}, False),
    ]:
        result = graph.replace_pending(edge, replace(pending, facts=pending.facts | changes), ())
        assert result.observed and result.observed.facts.get('tapped') is expected
    # The unmodified entry has no tapped instruction. Test a contradiction
    # separately from unspecified entry state and the absence of an override.
    invalid = graph.replace_pending(edge, replace(pending, facts=pending.facts | {'tapped': True}), ())
    assert invalid.permitted is False and invalid.observed is None
    unspecified = graph.replace_pending(edge, replace(pending, facts=pending.facts | {'tapped': None}), ())
    assert unspecified.observed and unspecified.observed.facts.get('tapped') is False
    assert edge.tapped is None and 'tapped' not in pending.facts
