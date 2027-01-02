"""A reference preserves identity but cannot select a land grant or a continuous display."""

from copy import deepcopy

import pytest

from pipeline.transforms.strategy.ability_migration import migrate_land, migrate_requirements
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.tests.test_ability_compiler import EMPTY, RESULT, SPELL, ref

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Requires the canonical migration boundary')


def test_referenced_play_retains_the_event_only_without_permission_terms():
    # Adapted from Tempered in Solitude. Isolate the result after dependency migration.
    lines = ['You may play that card this turn.']
    play = dict(RESULT, event='card-played', actor='you', subject=ref('exiled'), conditions=lines)
    old = dict(play, attribute=None, additional_plays=None, from_top=None, until='end-of-turn')
    raw = migrate_requirements(dict(EMPTY, abilities=[dict(SPELL, effects=[old])]))
    saved = deepcopy(raw)
    with pytest.raises(ValueError, match=r'/abilities/0/effects/0: .*reference.*land'):
        migrate_land(raw, lines)
    assert raw == saved

    # An actual play can have its own payment, result name and unknown actor.
    effect = raw['abilities'][0]['effects'][0]
    effect.update(until=None, conditions=[], payment='fee', result_id='used', actor=None)
    expected = dict(effect)
    for key in ('attribute', 'additional_plays', 'from_top', 'until'):
        del expected[key]
    wire = migrate_land(raw, ['Play that card.'])
    assert wire['abilities'][0]['effects'] == [expected]
    assert migrate_land(wire, ['Play that card.']) == wire


def test_static_self_reveal_is_not_a_library_display():
    reveal = dict(RESULT, event='card-revealed', subject=ref('self'), from_top=None)
    raw = migrate_requirements(
        dict(EMPTY, abilities=[{'kind': 'static', 'line': 1, 'source_clause': None, 'effects': [reveal]}])
    )
    with pytest.raises(ValueError, match=r'/abilities/0/effects/0: .*reference.*display'):
        migrate_land(raw, ['Reveal Blightsteel Colossus.'])
