"""An ordinary discard has the same direct destination with either spelling of the selection."""

import pytest

from pipeline.transforms.strategy.ability_resolution import Supply
from pipeline.transforms.strategy.graph_builder import CANONICAL

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical result projection')


def test_ordinary_discard_uses_the_operation_destination_only_for_its_own_result():
    base = {'origin': 'hand', 'subject': 'deck', 'token': False}
    implicit = Supply('object', base, selection=True)
    explicit = Supply('object', dict(base, destination='graveyard'), selection=True)
    assert implicit.transferred('discard') == explicit.transferred('discard')
    assert 'destination' not in implicit.fields
    assert not implicit.transferred('card-revealed').get('destination')
    with pytest.raises(ValueError, match='contradicts'):
        Supply('object', dict(base, destination='exile'), selection=True).transferred('discard')
