"""Apply the cited enchant restriction to the proposed spell target and the deck walk."""

import pytest

from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_observation import compile_graph
from pipeline.transforms.strategy.tests.test_ability_compiler import card, packet, watcher
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_trigger_links import record
from pipeline.transforms.strategy.tests.test_wc_myriad import keyword

GRAVE = 'Enchant creature card in a graveyard'


def cast_graph(*clauses, missing=False):
    aura = card('Bond', 'Enchantment — Aura', '\n'.join(clauses))
    rules = [keyword('enchant', clause, n) for n, clause in enumerate(clauses, 1)]
    gaps = [{'line': len(rules), 'reason': 'Missing restriction'}] if missing else []
    graph = deck(
        (aura, packet(keywords=rules[:-1] if missing else rules, unsupported=gaps)),
        watcher('became-target', origin='graveyard'),
        (card('Body', 'Creature'), packet()),
        (card('Decoy', 'Land'), packet()),
    )
    assert bool(graph.gaps) == missing
    return graph


def selected(graph):
    return [
        p.position
        for p in graph.traverse().paths
        if p.source.position == 0 and p.target.position == 1 and p.event == 'became-target'
    ]


@pytest.mark.parametrize('builder', ['direct', 'reader'])
def test_enchant_graveyard_candidate(monkeypatch, builder):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', builder)
    graph = cast_graph(GRAVE)
    (port,) = [p for a, p in graph.supplies if a.position == 0 and p.event == 'became-target']
    assert port.origin == 'graveyard'

    def proposed(row, **changes):
        facts = {'actor': 'you', 'object': 'chosen', 'object_owner': 'opponent', 'origin': 'graveyard', 'token': False}
        obs = Observation('became-target', facts | changes, {'chosen': row})
        return obs.check(port, holder=None, producer=True)

    body = graph.cards[2]
    assert proposed(body) is True
    assert proposed(body, object_owner='you') is True
    assert proposed(graph.cards[3]) is False
    assert proposed(body, origin='battlefield') is False
    assert proposed(body, token=True) is False
    assert proposed(body, origin=None) is None
    assert proposed(body, token=None) is None
    assert proposed({}) is None
    assert proposed(body) is True
    assert selected(graph) == [2]


@pytest.mark.parametrize('builder', ['direct', 'reader'])
def test_enchant_clauses_constrain_one_recipient(monkeypatch, builder):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', builder)
    for clauses in [('Enchant creature',), (GRAVE, 'Enchant creature'), ('Enchant creature', GRAVE)]:
        assert selected(cast_graph(*clauses)) == []
    assert selected(cast_graph(GRAVE)) == [2]


@pytest.mark.parametrize('builder', ['direct', 'reader'])
def test_missing_enchant_clause_keeps_selection_unresolved(monkeypatch, builder):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', builder)
    graph = cast_graph(GRAVE, 'Enchant creature', missing=True)
    assert selected(graph) == []
    assert [p.position for p in graph.traverse().unresolved if p.event == 'became-target'] == [2]


@pytest.mark.parametrize('builder', ['direct', 'reader'])
@pytest.mark.parametrize('opposing', [False, True])
def test_graveyard_spell_keeps_the_caster_and_leaves_the_card_without_a_controller(monkeypatch, builder, opposing):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', builder)
    actor = 'opponent' if opposing else 'you'

    def observe(condition, who=actor):
        guard = {'fragment': '', 'slot': 'object', 'snapshot': 'objects', 'condition': condition}
        pairs = [
            (card('Bond', 'Enchantment — Aura', GRAVE), packet(keywords=[keyword('enchant', GRAVE, 1)])),
            watcher('became-target', actor=who, origin='graveyard', guards=[guard]),
            (card('Body', 'Creature'), packet()),
        ]
        graph = compile_graph(
            [c for c, _ in pairs],
            {c['oracle_id']: record(c, doc) for c, doc in pairs},
            set(load_assets().events),
            opposing_targeters=frozenset({0}) if opposing else frozenset(),
        )
        assert not graph.gaps
        return graph.traverse()

    cast = 'event.targeting_cast && event.targeting_controller == event.actor && event.targeting_kind == "spell"'
    (hit,) = observe(cast).paths
    assert hit.position == 2 and hit.targeting and hit.targeting.controller == actor
    assert hit.targeting.object_controller is None
    assert not observe(cast, 'you' if opposing else 'opponent').paths
    ability = observe('event.targeting_kind == "ability"')
    assert not ability.paths and not ability.unresolved
    unknown = observe('event.object_controller == "you"')
    assert not unknown.paths and [p.position for p in unknown.unresolved] == [2]
    assert [p.position for p in observe(cast).paths] == [2]
