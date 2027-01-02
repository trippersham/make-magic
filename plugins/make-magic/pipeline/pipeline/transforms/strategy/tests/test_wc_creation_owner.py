"""An ordinary new token belongs to its creator, even if a different player controls the spell."""

import pytest

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import MAKE, OBJ, card, packet
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_participant_contract import effect, spell


@pytest.mark.skipif(not CANONICAL, reason='Canonical direct author')
def test_creation_ownership_is_bound_independently_of_controller():
    subject = dict(OBJ, token=True, controller='you')
    create = effect(MAKE, definition=None, rule='treasure', quantity=1, subject=subject)
    source = card('Strike It Rich', 'Sorcery', 'Create a Treasure token.', mana_cost='{R}')
    graph = deck((source, packet(spell([], create))))
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, 'token-created'))

    def allowed(**extra):
        fields = {'actor': 'you', 'object': 'T', 'token': True, 'source': '0', **extra}
        proposed = Observation('token-created', fields, {})
        return graph.bind_pending(edge, proposed)[0]

    assert allowed(object_owner='you') is True
    assert allowed(object_owner='opponent') is False
    assert allowed(object_controller='you', object_owner='opponent') is False
    assert allowed(object_controller='opponent', object_owner='you') is False
    assert allowed() is True
    assert allowed(tapped=False) is True
    assert allowed(tapped=True) is False
    assert allowed(owner='opponent') is False
    assert allowed(owner='opponent', object_owner='you') is False
    assert allowed(attacking=True) is False
