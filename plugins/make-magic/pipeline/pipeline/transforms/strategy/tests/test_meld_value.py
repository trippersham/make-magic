"""Only the two linked fronts can supply missing mana value on a meld result."""

import pytest

from pipeline.transforms.strategy.fragments import compile_fragment
from pipeline.transforms.strategy.meld_rules import meld_pair
from pipeline.transforms.strategy.tests.test_meld import catalog


@pytest.mark.parametrize(('left', 'right', 'total'), [(4.0, 7.0, 11), (0, 3, 3), (6, 2, 8)])
def test_missing_meld_value_uses_both_printed_fronts(left, right, total):
    first, second, face = catalog()
    first['cmc'], second['cmc'] = left, right
    del face['cmc']
    rows = [first, second, face]
    for a, b in ((first, second), (second, first)):
        linked, subject = meld_pair(a, b, rows)
        assert linked and subject
        assert compile_fragment(f'mv={total}')(subject) is True
        assert compile_fragment(f'mv={total + 1}')(subject) is False
    assert 'cmc' not in face and first['cmc'] == left and second['cmc'] == right
    assert meld_pair(first, dict(second, id=first['id']), rows) == (False, None)
    assert meld_pair(first, second, rows[:2]) == (None, None)


@pytest.mark.parametrize('value', [None, True, -1, '4', 1.5, float('inf')])
def test_unusable_component_leaves_missing_meld_value_unknown(value):
    first, second, face = catalog()
    first['cmc'], second['cmc'] = value, 7
    del face['cmc']
    linked, subject = meld_pair(first, second, [first, second, face])
    assert linked and subject and subject.get('cmc') is None
    face['cmc'] = 11
    assert meld_pair(first, second, [first, second, face]) == (True, face)
