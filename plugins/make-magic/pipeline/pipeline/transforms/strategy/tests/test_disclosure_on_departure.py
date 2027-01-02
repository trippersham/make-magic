"""The departing object's supplied face and the destination's visibility are independent."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.replacement_rules import apply_pending

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical move consequences')


@pytest.mark.parametrize(
    ('event', 'destination'),
    [('card-exiled', 'exile'), ('permanent-returned', 'hand'), ('permanent-sacrificed', 'graveyard')],
)
def test_pre_move_face_on_the_departing_object_only(event, destination):
    # A manifested card may have turned face up since it was chosen.
    facts = {
        'origin': 'battlefield',
        'destination': destination,
        'actor': 'you',
        'object': 'stolen',
        'object_owner': 'opponent',
        'face_up': True,
    }
    before = {'stolen': {'face_up': False}, 'other': {'face_up': False}}
    move = Observation(event, facts, before)
    outcome = apply_pending(None, move, ())
    (reveal,) = outcome.consequences
    assert reveal.event == 'card-revealed' and reveal.completed
    assert reveal.facts['actor'] == 'opponent' and reveal.facts['object'] == 'stolen'
    assert 'destination' not in reveal.facts
    assert outcome.observed and outcome.observed.facts == facts
    for current in ({'face_up': True}, {'face_up': 0}, {}):
        assert not apply_pending(None, replace(move, resolution={'stolen': current}), ()).consequences
    assert not apply_pending(None, replace(move, facts=dict(facts, origin='library', face_up=False)), ()).consequences
    assert not apply_pending(None, replace(move, event='became-tapped'), ()).consequences
