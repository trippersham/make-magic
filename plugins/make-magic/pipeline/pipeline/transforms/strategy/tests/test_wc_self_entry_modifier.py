"""Temporary prevention recognizes the same self entry as an ordinary trigger."""

import pytest

from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.tests.test_ability_compiler import card, packet, trigger
from pipeline.transforms.strategy.tests.test_damage_rules import damage, proposed, shield
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_prevention import ENTRY
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, effect

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical entry triggers')


def prevention(event, **scope):
    source = card('Selfless Squire', 'Creature — Human Soldier', ENTRY)
    claim = {'kind': 'pending', 'match': damage('you', 'player'), 'clause': ENTRY, 'disposition': shield()}
    action = dict(
        ACTION,
        kind='triggered',
        participants=[],
        triggers=[trigger(event, **{'subject': 'self', **scope})],
        missing_trigger=None,
        created_by=None,
        effects=[effect(replace=claim, conditions=['this turn'])],
    )
    return deck((source, packet(action)))


@pytest.mark.parametrize('event', ['permanent-enters-battlefield', 'creature-enters-battlefield'])
def test_entry_prevention_binds_the_printed_creature(event):
    graph = prevention(event)
    assert not graph.gaps
    (rule,) = graph.modifiers
    assert rule.trigger and rule.trigger.event == 'creature-enters-battlefield'
    assert graph.external_damage(proposed(player=True, actor='you'), [rule]).prevented == 3
    assert graph.external_damage(proposed(player=True, actor='opponent'), [rule]).prevented == 0


@pytest.mark.parametrize('scope', [{'subject': 'other'}, {'actor': 'opponent'}, {'fragment': 't:artifact'}])
def test_normalization_does_not_drop_a_restriction(scope):
    graph = prevention('permanent-enters-battlefield', **scope)
    assert graph.gaps and not graph.modifiers
