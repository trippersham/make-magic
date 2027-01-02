"""The comparison panel must be fixed before inspecting any model output."""

import json
from hashlib import sha256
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
    # Pin the ordered draw so replay cannot silently select a different cohort.
    digest = sha256('\n'.join(first).encode()).hexdigest()
    assert digest == '857066abf426656a1dd3907a396910840fea043548a0b63c597e44b3d7e259e0'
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
    assert panel['namespace'] == 'make-magic/comparison/v1'
    assert panel['round'] == 1 and panel['population'] == 1664
    assert panel['frame_sha256'] == sha256('\n'.join(sorted(ids)).encode()).hexdigest()
    assert panel['oracle_ids'] == draw_panel(ids, round_number=1)
    with pytest.raises(FileExistsError):
        freeze_panel(ids, round_number=2, destination=dest)
    assert dest.read_bytes() == before
