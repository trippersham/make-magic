"""An explicit declaration image can constrain its tap without changing what a listener hears."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.card_rules import Endpoint
from pipeline.transforms.strategy.tests.test_combat_entry import attack
from pipeline.transforms.strategy.tests.test_wc_flying_block import BRUNA, GISELA

PORT = Endpoint(event='creature-attacks', subject='self', actor='you', fragment='')


def proposal(card, tapped):
    declared = attack(source='0', attacking=True, tapped=tapped)
    return replace(
        declared,
        objects={'0': dict(card, tapped=False)},
        resolution={'0': dict(card, attacking=True, tapped=tapped)},
    )


@pytest.mark.parametrize(
    'card,after,expected',
    [
        (BRUNA, False, True),
        (BRUNA, True, False),
        (dict(BRUNA, keywords=['flying']), False, False),
        (GISELA, True, True),
        (GISELA, False, False),
        (dict(GISELA, keywords=['Vigilance']), False, True),
        (dict(GISELA, keywords=None), False, None),
        (BRUNA, None, None),
    ],
)
def test_attacker_tap_is_checked_on_the_proposed_declaration_only(card, after, expected):
    observed = proposal(card, after)
    assert observed.check(PORT, holder='0', producer=True) is expected
    assert observed.check(PORT, holder='0') is True
    assert replace(observed, completed=True).check(PORT, holder='0', producer=True) is True


def test_only_the_same_attackers_before_image_supplies_vigilance():
    observed = proposal(GISELA, False)
    later = {'0': dict(BRUNA, attacking=True, tapped=False)}
    other = {'1': dict(BRUNA, tapped=False)}
    assert (
        replace(observed, objects=observed.objects | other, resolution=later).check(PORT, holder='0', producer=True)
        is False
    )
    assert replace(observed, objects=other).check(PORT, holder='0', producer=True) is None
    vigilant = proposal(BRUNA, False)
    wrong = replace(vigilant, facts=dict(vigilant.facts, tapped=True))
    assert wrong.check(PORT, holder='0', producer=True) is False
    assert attack(source='0').check(PORT, holder='0', producer=True) is True
