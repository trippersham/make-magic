"""Check token evidence through the graph with the instruction reader disabled."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy import ability_contract as ac
from pipeline.transforms.strategy.conditional_edges import _token_abilities
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACT,
    ACTION,
    DRAW,
    MAKE,
    SPELL,
    SPIRIT,
    card,
    graph,
    packet,
    ref,
    watcher,
)
from pipeline.transforms.strategy.tests.test_direct_graph import disable_reader
from pipeline.transforms.strategy.tests.test_token_cards import maker
from pipeline.transforms.strategy.token_derivation import expand_tokens
from pipeline.transforms.strategy.token_rules import Cost, TokenSpec, definitions


def direct(patch):
    patch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    disable_reader(patch)
    patch.setattr(TokenSpec, 'compiled', property(lambda _: pytest.fail('Compiled a token instruction')))


def predefined():
    """Exercise every pinned row, including partial definitions and modal mana."""
    result = {}
    for key, rule in definitions().items():
        if not rule.type_line:
            continue
        ref = maker(3, rule=key)
        assert ref.output
        ref = replace(ref, output=ref.output.model_copy(update={'token_type': rule.type_line}))
        catalog = {}
        (source,), (token,), gaps = expand_tokens([ref], [], None, token_cards=catalog)
        definition = catalog[token.card_id]
        edges = tuple(_token_abilities(token, definition, source, {'name': 'Maker'}, gaps))
        assert gaps == ({3} if rule.partial else set())
        assert bool(edges) == bool(rule.instruction or rule.life or rule.mana)
        for edge in edges:
            assert edge.holder == ref.key and edge.action_id == edge.payment_id == (ref.key, 1)
        result[key] = definition.card_id, definition.subject(), definition.rules, definition.unsupported, edges
    return result


def test_cold_predefined_graph_and_reader_keep_separate_catalogs(monkeypatch):
    definitions.cache_clear()
    with monkeypatch.context() as patch:
        direct(patch)
        actual = predefined()
        assert not definitions()['clue'].token_card.instructions
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'reader')
    assert definitions()['clue'].token_card.compiled
    assert actual == predefined()
    direct(monkeypatch)
    assert actual == predefined()


TEXT = '{T}: Draw a card.'
USE = dict(ACT, cost=Cost(tap=True).model_dump(), effects=[DRAW])


def test_two_makers_share_the_definition_and_pay_separately(monkeypatch):
    token = dict(SPIRIT, lines=[TEXT], abilities=[USE])
    doc = packet(dict(SPELL, effects=[MAKE]), tokens=[{'definition': 'spirit', 'token': token}])
    sources = [(card(name, 'Sorcery', f'Create two Spirit creature tokens with "{TEXT}"'), doc) for name in ('A', 'B')]
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'reader')
    (control,) = graph(*sources).token_cards
    direct(monkeypatch)
    result = graph(*sources, watcher('draw-a-card', subject='player'))
    assert not result.incomplete
    (definition,) = result.token_cards
    assert definition.card_id == control.card_id
    assert not definition.instructions and not definition.unsupported
    draws = [path.source for path in result.paths if path.source.holder and path.event == 'draw-a-card']
    assert len(draws) == 2 and {a.holder for a in draws} == {t.maker for t in result.tokens}
    for edge in draws:
        assert edge.card == sources[edge.position][0]['name'] and edge.evidence == TEXT
        assert edge.cost == Cost(tap=True) and edge.action_id == edge.payment_id == (edge.holder, 1)


@pytest.mark.parametrize(
    'change',
    [
        {'captures': [{'id': 'recipient', 'binding': ref('other')}]},
        {'abilities': [dict(SPELL, effects=[DRAW])]},
        {'abilities': [dict(ACTION, kind='static', modifies=None, effects=[DRAW])]},
        {'abilities': [dict(USE, effects=[dict(MAKE, definition=None, rule='clue')])]},
        {'abilities': [dict(USE, cost=Cost(exile_self_from_hand=True).model_dump())]},
        {'abilities': [dict(USE, line=2)]},
    ],
)
def test_invalid_holder_cannot_supply_a_creation(monkeypatch, change):
    direct(monkeypatch)
    from pipeline.transforms.strategy.direct_tokens import custom

    token = ac.TokenDefinition.model_validate(dict(SPIRIT, lines=[TEXT], **change))
    with pytest.raises(ValueError):
        custom(token)


@pytest.mark.parametrize('builder', ['reader', 'direct'])
def test_token_mill_reaches_the_same_library_listener_as_printed_mill(monkeypatch, builder):
    from pipeline.transforms.strategy.graph_observation import Selector
    from pipeline.transforms.strategy.tests.test_ability_compiler import RESULT, TRIGGER, trigger
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', builder)
    text = 'When this creature dies, mill two cards.'
    mill = dict(RESULT, event='mill', quantity=2, subject=ref('you'))
    action = dict(TRIGGER, triggers=[trigger('permanent-dies', subject='self')], effects=[mill], moves_library=True)
    token = dict(SPIRIT, lines=[text], abilities=[action])
    doc = packet(dict(SPELL, effects=[MAKE]), tokens=[{'definition': 'spirit', 'token': token}])
    source = card('Maker', 'Sorcery', f'Create two 1/1 Spirit creature tokens with "{text}"')
    graph = deck(
        (source, doc),
        (card('Printed', 'Creature', text), packet(action)),
        watcher('card-enters-graveyard', origin='library', fragment='t:land'),
        (card('Forest', 'Basic Land — Forest'), packet()),
    )
    assert not graph.gaps
    (maker,) = graph.select(Selector(0, 'token-created'))
    paths = [p for p in graph.traverse().paths if p.target.position == 2 and p.event == 'card-enters-graveyard']
    assert {(p.source.position, p.source.holder, p.position) for p in paths} == {(1, None, 3), (0, maker.key, 3)}
    for path in paths:
        cause = graph.derived_from(path.source)
        assert cause and cause.result_port('mill') and cause.holder == path.source.holder
