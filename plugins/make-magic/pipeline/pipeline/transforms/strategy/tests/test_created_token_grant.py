"""A named creation supplies one token holder independently of the token face."""

from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import HASTE, MAKE, SPELL, SPIRIT, card, packet
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_default_roles import declaration


def test_grant_uses_the_named_maker_even_when_a_second_maker_has_the_same_face(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    source = card('Rush', 'Sorcery', 'Create two Spirit tokens. They gain haste until end of turn.')
    doc = declaration(dict(SPELL, effects=[MAKE, HASTE]))
    tokens = packet(tokens=[{'definition': 'spirit', 'token': SPIRIT}]).tokens
    maker = source, doc.model_copy(update={'tokens': tokens})
    graph = deck(maker, maker)
    (grant,) = graph.select(Selector(0, 'ability-granted'))
    first, second = sorted(graph.tokens, key=lambda t: t.maker)
    assert first.subject() == second.subject()

    def proposed(key, token=True):
        obj = f'token:{key}' if key else None
        facts = {'object': obj, 'actor': 'you', 'origin': 'battlefield', 'source': '0', 'token': token}
        event = Observation('ability-granted', facts, {obj: first.subject()} if obj else {})
        return graph.bind_pending(grant, event)[0]

    assert proposed(first.maker) is True
    assert proposed(second.maker) is False
    assert proposed(first.maker, False) is False
    assert proposed(None) is None
    assert proposed(first.maker) is True
