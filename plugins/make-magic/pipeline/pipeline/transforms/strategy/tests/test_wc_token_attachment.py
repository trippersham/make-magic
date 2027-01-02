"""A new bearer is identified by the creation result, even among identical tokens."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector, observe
from pipeline.transforms.strategy.tests.test_ability_compiler import MAKE, SPIRIT, card, packet, ref, trigger, watcher
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_participant_contract import ACTION, effect

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical direct author')


def sword(recipient='made'):
    """Use the entry ability of Ancestral Blade."""
    source = card(
        'Ancestral Blade',
        'Artifact — Equipment',
        'When this Equipment enters, create a 1/1 white Soldier creature token, then attach this Equipment to it.',
    )
    make = effect(MAKE, result_id='made', definition='soldier', quantity=1, optional=False)
    attach = effect(
        event='permanent-attached',
        source=ref('self'),
        recipient=ref(recipient),
        requires=[{'succeeded': 'made'}],
        optional=False,
    )
    action = dict(
        ACTION,
        kind='triggered',
        participants=[],
        created_by=None,
        missing_trigger=None,
        triggers=[trigger('permanent-enters-battlefield', subject='self')],
        effects=[make, attach],
    )
    soldier = dict(SPIRIT, type_line='Creature — Soldier', colors=['W'])
    return source, packet(action, tokens=[{'definition': 'soldier', 'token': soldier}])


def test_attach_only_to_own_creation():
    graph = deck(
        sword(),
        sword(),
        (card('Elite Vanguard', 'Creature — Human Soldier'), packet()),
        watcher('permanent-attached', fragment='t:soldier'),
    )
    assert not graph.gaps
    (made,) = graph.select(Selector(0, 'token-created'))
    (other,) = graph.select(Selector(1, 'token-created'))
    selector = Selector(0, 'permanent-attached')
    (attach,) = graph.select(selector)
    assert graph.dependency_roles(attach) == {'subject': (made,), 'after': (made,)}
    assert not graph.select(Selector(0, 'became-target'))
    assert not attach.targets and not attach.cost

    def route(who):
        return observe(graph, selector, Selector(3, 'draw-a-card'), participant=who)

    (path,) = route(('token', made.key)).witnesses
    assert path.linked and path.linked.object_id == attach.object_id
    assert route(('token', other.key)).status == 'incompatible'
    assert route(2).status == 'incompatible'

    def allowed(view=graph, **changes):
        facts = {
            'actor': 'you',
            'object': f'token:{made.key}',
            'origin': 'battlefield',
            'source': attach.object_id,
            'attachment': attach.object_id,
            **changes,
        }
        return view.bind_pending(attach, Observation('permanent-attached', facts, {}))[0]

    assert allowed() is True
    assert allowed(object=f'token:{other.key}') is False
    assert allowed(object='2', token=False) is False
    assert allowed(attachment='1') is False
    assert allowed(object='unknown', token=True) is None
    assert allowed(object=None) is None
    missing = replace(graph, abilities=tuple(edge for edge in graph.abilities if edge is not made))
    assert allowed(missing) is None
    assert allowed() is True


def test_success_alone_cannot_supply_a_missing_recipient():
    graph = deck(sword('missing'))
    assert graph.gaps
    assert graph.select(Selector(0, 'token-created'))
    assert not graph.select(Selector(0, 'permanent-attached'))
