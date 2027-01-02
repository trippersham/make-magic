"""A single printed Split second ability governs casts and nonmana activations."""

import pytest

from pipeline.transforms.strategy.direct_graph import compile_card
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.keyword_rules import KeywordUse
from pipeline.transforms.strategy.provision_regulation import ActivationRule, CastRule
from pipeline.transforms.strategy.regulations import Activate, Regulation, resolve
from pipeline.transforms.strategy.tests.test_ability_compiler import BASE, DRAW, card, packet
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_direct_siblings import ACTIVATE, ADD, MANA
from pipeline.transforms.strategy.tests.test_wc_exchange import STACK, run, sudden
from pipeline.transforms.strategy.tests.test_wc_regulate_routes import cast, source


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def citation(clause='Split second', **fields):
    return dict(BASE, keyword=KeywordUse(name='split-second', clause=clause).model_dump(), **fields)


def printed():
    spell, document = sudden()
    (trade,) = [ability for ability in document.abilities if ability.line == 2]
    return spell, packet(trade, keywords=[citation()])


def test_one_printed_source_retains_the_exchange_and_both_prohibitions():
    graph = deck(printed(), (card('Spell', 'Instant'), packet()), (card('Body', 'Creature'), packet()))
    assert not graph.gaps
    assert run(graph, STACK).controllers == (('first', 'C'), ('second', 'B'))
    (prop,) = graph.traverse().with_property('split-second')
    assert (prop.position, prop.line, prop.keyword_rule, prop.source_clause) == (0, 1, 'split-second', 'Split second')
    rules = graph.discover_regulations(source=prop)
    operations = []
    for rule in rules:
        assert isinstance(rule, Regulation) and isinstance(rule.rule, (ActivationRule, CastRule))
        operations.append(rule.rule.operation)
        assert rule.edge.source_id == prop.source_id and rule.edge.keyword_rule == prop.keyword_rule
        assert rule.rule.duration == 'while-on-stack' and rule.rule.clause == prop.source_clause
        assert not (rule.edge.output or rule.edge.trigger or rule.edge.requires)
    assert sorted(operations) == ['activate', 'cast']
    for actor in ('a', 'b'):
        action = cast(origin='hand', actor=actor)
        (ban,) = graph.regulations_for(action)
        assert ban in rules
        for active, expected in [(True, False), (None, None), (False, True), (True, False)]:
            decision = ban.bind(graph, action, source(ban, active=active))
            assert resolve(graph, action, [decision], ordinary=True) is expected


@pytest.mark.parametrize(('event', 'allowed'), [('draw-a-card', False), ('mana-produced', True)])
def test_selected_activation_on_one_holder(event, allowed):
    supplier = card('Supplier', 'Artifact', '{T}: Draw a card.\n' + ADD)
    doc = packet(dict(ACTIVATE, moves_library=True, effects=[DRAW]), dict(ACTIVATE, line=2, effects=[MANA]))
    spell = card('Interruption', 'Instant', 'Split second')
    graph = deck((supplier, doc), (spell, packet(keywords=[citation()])))
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, event))
    assert edge.is_mana_ability is allowed
    action = Activate(
        kind='activate', actor='b', subject=edge.object_id, ability=edge.source_id, mana_ability=edge.is_mana_ability
    )
    (ban,) = graph.regulations_for(action)
    with pytest.raises(ValueError):
        ban.bind(graph, action, source(ban, holder=edge.object_id))
    for active, expected in [(True, allowed), (False, True)]:
        decision = ban.bind(graph, action, source(ban, active=active))
        assert resolve(graph, action, [decision], ordinary=True) is expected
    unknown = action.model_copy(update={'mana_ability': None})
    decision = ban.bind(graph, unknown, source(ban))
    assert resolve(graph, unknown, [decision], ordinary=True) is None


def test_repeated_printed_occurrences_keep_separate_sources():
    spell = card('Repeat', 'Instant', 'Split second, split second')
    graph = deck((spell, packet(keywords=[citation()])))
    assert not graph.gaps
    properties = graph.traverse().with_property('split-second')
    assert sorted(prop.occurrence for prop in properties) == [1, 2]
    for prop in properties:
        for action in (cast(), Activate(kind='activate', actor='a', subject='other', mana_ability=False)):
            (rule,) = graph.discover_regulations(action, source=prop)
            assert rule.edge.source_id == prop.source_id


@pytest.mark.parametrize(
    ('cited', 'code'),
    [(citation('Flash'), 'keyword'), (citation(occurrence=2), 'keyword-occurrence')],
)
def test_a_false_receipt_cannot_borrow_the_tag_or_remove_the_exchange(cited, code):
    spell, doc = printed()
    bad = packet(*doc.abilities, keywords=[cited])
    result = compile_card(bad, spell['oracle_text'].splitlines(), spell, 0)
    assert result.gaps == {1} and any(d.code == code for d in result.diagnostics)
    graph = deck((spell, bad), (card('Spell', 'Instant'), packet()), (card('Body', 'Creature'), packet()))
    assert not graph.regulations and not graph.traverse().with_property('split-second')
    assert run(graph, STACK).controllers == (('first', 'C'), ('second', 'B'))
    assert len(deck(printed()).regulations) == 2


def test_explicit_prohibitions_cannot_duplicate_a_printed_citation():
    spell, explicit = sudden()
    both = packet(*explicit.abilities, keywords=[citation()])
    result = compile_card(both, spell['oracle_text'].splitlines(), spell, 0)
    assert result.gaps == {1}
    assert any(d.code == 'keyword' and d.pointer == '/keywords/0' for d in result.diagnostics)
    assert not deck((spell, explicit)).traverse().with_property('split-second')
