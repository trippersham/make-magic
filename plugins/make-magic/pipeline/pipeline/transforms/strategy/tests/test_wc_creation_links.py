"""A named token is evidence of its own creation, independent of the author's spelling."""

import pytest

from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import MAKE, SPIRIT, card, packet, ref, trigger
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, effect

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical result dependencies')


def blade(*, requires, recipient='piece'):
    source = card(
        'Ancestral Blade',
        'Artifact — Equipment',
        'When this Equipment enters, create a 1/1 white Soldier creature token, then attach this Equipment to it.',
    )
    token = dict(SPIRIT, type_line='Creature — Soldier', colors=['W'])
    maker = effect(MAKE, definition='soldier', quantity=1, result_id='piece')
    link = effect(event='permanent-attached', recipient=ref(recipient), source=ref('self'), requires=requires)
    entry = dict(
        ACTION,
        kind='triggered',
        participants=[],
        triggers=[trigger('permanent-enters-battlefield', subject='self')],
        missing_trigger=None,
        created_by=None,
        effects=[maker, link],
    )
    return deck((source, packet(entry, tokens=[{'definition': 'soldier', 'token': token}])))


@pytest.mark.parametrize('requires', [[], [{'succeeded': 'piece'}]])
def test_creation_receipt_proves_both_participant_and_success_once(requires):
    graph = blade(requires=requires)
    assert not graph.gaps
    (make,) = graph.select(Selector(0, 'token-created'))
    (attach,) = graph.select(Selector(0, 'permanent-attached'))
    assert graph.dependency_roles(attach) == {'subject': (make,), 'after': (make,)}
    assert graph.requires(attach) == graph.dependencies(attach) == (make,)


def test_an_unresolved_reference_cannot_use_a_neighboring_creation():
    graph = blade(requires=[], recipient='unknown')
    assert graph.gaps and graph.select(Selector(0, 'token-created'))
    assert not graph.select(Selector(0, 'permanent-attached'))
