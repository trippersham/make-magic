"""A price can enable a later trigger without making that trigger an activation."""

import pytest

from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.keyword_rules import KeywordUse
from pipeline.transforms.strategy.participant_assignments import stack_ability
from pipeline.transforms.strategy.tests.test_ability_compiler import BASE, card, packet
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_specialized_discovery import foundry

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical direct author')


def test_delayed_triggers_are_stack_abilities_unless_mana():
    assert stack_ability({'ability_kind': 'delayed', 'mana_ability': False})
    assert not stack_ability({'ability_kind': 'delayed', 'mana_ability': True})
    assert not stack_ability({'ability_kind': 'static', 'mana_ability': False})


def test_delayed_replacement_and_its_mana_source_have_distinct_actions():
    graph = deck(foundry())
    store, release = graph.provisions
    (mana,) = graph.select(Selector(0, 'mana-produced'))
    delayed = store.edge
    assert graph.dependencies(delayed) == (mana,)
    assert delayed.kind == 'delayed' and delayed.is_mana_ability is False
    assert mana.kind == 'activated' and mana.is_mana_ability is True
    assert delayed.payment_id == mana.payment_id and delayed.action_id != mana.action_id
    assert release.edge.kind == 'activated' and release.edge.is_mana_ability is False
    assert release.edge.payment_id != delayed.payment_id


@pytest.mark.parametrize(('name', 'mana'), [('Cityscape Leveler', '{8}'), ('Dregscape Zombie', '{B}')])
def test_only_the_unearthed_permanents_exile_is_delayed(name, mana):
    clause = 'Unearth ' + mana
    keyword = KeywordUse(name='unearth', clause=clause)
    source = card(name, 'Creature', clause)
    graph = deck((source, packet(keywords=[dict(BASE, keyword=keyword.model_dump(exclude_none=True))])))
    assert not graph.gaps
    (entry,) = graph.select(Selector(0, 'recursion-from-graveyard'))
    (haste,) = graph.select(Selector(0, 'ability-granted'))
    (exile,) = graph.select(Selector(0, 'card-exiled'))
    (activation,) = graph.select(Selector(0, 'ability-activated'))
    assert entry.action_id == haste.action_id == activation.action_id
    assert entry.kind == haste.kind == activation.kind == 'activated'
    assert exile.kind == 'delayed' and exile.is_mana_ability is False
    assert exile.action_id != activation.action_id and exile.payment_id == entry.payment_id
    assert graph.dependencies(exile) == (entry,)
