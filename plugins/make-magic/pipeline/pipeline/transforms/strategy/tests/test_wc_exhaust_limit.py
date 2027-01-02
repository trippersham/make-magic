"""CR 702.177a binds a single allowance to the activated ability on this holder."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import ability_restrictions as restrictions
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.provision_regulation import ActivationLimit
from pipeline.transforms.strategy.regulations import Activate, compatible_uses
from pipeline.transforms.strategy.tests.test_ability_compiler import ACT, RESULT, archived_packet, card, ref
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_restrictions import facts
from pipeline.transforms.strategy.tests.test_wc_limits import bind

pytestmark = pytest.mark.skipif(not CANONICAL, reason='canonical shared Exhaust limit')


def example(*, exhaust=True, limit=None):
    line = 'Put three +1/+1 counters on this creature.'
    text = ('Exhaust — ' if exhaust else '') + '{3}{G}: ' + line
    creature = card('Greenbelt Guardian', 'Creature — Elf Ranger', text)
    place = dict(RESULT, event='counter-placed', subject=ref('self'), quantity=3, counter_kind='+1/+1', placer=None)
    cost = {'mana': '{3}{G}', 'events': [], 'loyalty': None, 'additional': None}
    ability = dict(ACT, cost=cost, effects=[place], requires=[] if limit is None else [limit])
    return deck((creature, archived_packet(ability)))


def test_limit_is_inherited_and_does_not_reset_with_the_turn():
    graph = example()
    assert not graph.gaps
    (limit,) = graph.regulations
    assert isinstance(limit.rule, ActivationLimit)
    assert limit.rule.reset == 'holder' and limit.rule.maximum == 1
    edge = limit.edge
    base = facts(edge, turn='next', turn_player='p', priority='p')

    def allowed(uses):
        return graph.check_restrictions(edge, replace(base, uses=uses)).possible

    assert allowed(None) is None
    assert allowed(restrictions.TurnUses(edge.source_id, 'next', 0)) is not True
    prior = restrictions.HolderUses(edge.source_id, edge.object_id, 0)
    assert allowed(prior) is True
    assert allowed(replace(prior, count=1)) is False
    assert allowed(replace(prior, holder='other')) is False
    a = Activate(kind='activate', actor='a', subject=edge.object_id, ability=edge.source_id, mana_ability=False)
    first = bind(graph, limit, a)
    assert compatible_uses(graph, [first, first]) is True
    assert compatible_uses(graph, [first, bind(graph, limit, a.model_copy())]) is False
    assert not example(exhaust=False).regulations
