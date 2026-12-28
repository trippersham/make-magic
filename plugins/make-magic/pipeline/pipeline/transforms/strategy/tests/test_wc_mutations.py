"""Check the token that a creation event supplies to the direct graph."""

import pytest

from pipeline.transforms.strategy.tests.test_ability_compiler import MAKE, SPELL, SPIRIT, TOKEN, card, graph, packet


@pytest.mark.parametrize(('quantity', 'controller'), [(1, 'you'), (2, 'opponent')])
def test_same_creation_event_can_lose_quantity_or_controller(monkeypatch, quantity, controller):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    source = card('Maker', 'Sorcery', 'Create two 1/1 Spirit creature tokens.')

    def inspect(count, actor):
        creation = dict(MAKE, quantity=count, subject=dict(TOKEN, controller=actor))
        doc = packet(dict(SPELL, effects=[creation]), tokens=[{'definition': 'spirit', 'token': SPIRIT}])
        result = graph((source, doc))
        assert not result.incomplete
        (token,) = result.tokens
        (maker,) = (a for a in result.abilities if a.key == token.maker)
        assert maker.output and maker.output.event == 'token-created'
        assert (maker.quantity, maker.output.actor) == (token.quantity, token.actor)
        events = [(a.line, a.output.event) for a in result.abilities if a.output]
        return events, (token.quantity, token.actor)

    original = inspect(2, 'you')
    changed = inspect(quantity, controller)
    assert original[1] == (2, 'you')
    assert changed[0] == original[0]
    assert changed[1] == (quantity, controller)
    assert inspect(2, 'you') == original
