"""The comparison panel must be fixed before inspecting any model output."""

import json
from dataclasses import asdict
from uuid import UUID

import pytest

from tools.mechanical_panel import draw_panel, freeze_panel


def population(n=1664):
    return [str(UUID(int=i)) for i in range(n)]


def test_rotate_without_weighting_by_input_order_or_deck_frequency():
    ids = population()
    first = draw_panel(ids, round_number=1)
    assert len(set(first)) == len(first) == 256
    assert set(first) <= set(ids)
    assert draw_panel(list(reversed(ids)), round_number=1) == first
    assert draw_panel(ids, round_number=2) != first
    assert draw_panel(first, round_number=1) == first


@pytest.mark.parametrize('ids', [population(255), population() + population(1), [*population(), '']])
def test_invalid_sampling_frames_fail_loudly(ids):
    with pytest.raises(ValueError):
        draw_panel(ids, round_number=1)


def test_freeze_has_one_membership_for_every_arm_and_cannot_overwrite(tmp_path):
    ids = population()
    dest = tmp_path / 'panel.json'
    freeze_panel(ids, round_number=1, destination=dest)
    before = dest.read_bytes()
    panel = json.loads(before)
    assert panel['population'] == 1664
    assert panel['oracle_ids'] == draw_panel(ids, round_number=1)
    with pytest.raises(FileExistsError):
        freeze_panel(ids, round_number=2, destination=dest)
    assert dest.read_bytes() == before


def test_pooled_totals_include_rejections_and_keep_conditional_results_separate():
    from pipeline.transforms.strategy.benchmark_contract import score
    from tools.mechanical_panel import compare_panel

    def row(state, got, expected):
        def facts(amount):
            return frozenset((i + 1, 'out', 'draw-a-card') for i in range(amount))

        return state, score(facts(got), facts(expected), reviewed=lambda _: True)

    ids = population(3)
    older = dict(zip(ids, [row('admitted', 3, 3), row('partial', 0, 1), row('rejected', 0, 1)], strict=True))
    newer = dict(zip(ids, [row('partial', 2, 3), row('rejected', 0, 1), row('admitted', 1, 1)], strict=True))
    result = compare_panel(ids, older, newer)
    assert (result.expected, result.shared, result.lost, result.gained) == (5, 2, 1, 1)
    assert (result.mutual_cards, result.mutual_expected, result.mutual_shared, result.mutual_lost) == (1, 3, 2, 1)
    assert result.candidate['partial'] == result.candidate['rejected'] == 1
    assert json.loads(json.dumps(asdict(result)))['candidate'] == result.candidate
    with pytest.raises(ValueError, match='membership'):
        compare_panel(ids, older, {})
    with pytest.raises(ValueError, match='expectations'):
        compare_panel(ids, older, newer | {ids[1]: row('rejected', 0, 0)})
    with pytest.raises(ValueError, match='rejected'):
        compare_panel(ids, older, newer | {ids[1]: row('rejected', 1, 1)})
