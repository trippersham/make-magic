"""Compare scoped evidence on direct graphs across both author contracts."""

import pytest

from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.ability_migration import (
    migrate_evidence,
    migrate_land,
    migrate_operations,
    migrate_requirements,
)
from pipeline.transforms.strategy.benchmark_continuity import compare_graphs, snapshot
from pipeline.transforms.strategy.conditional_edges import ConditionalGraph
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, EMPTY, RESULT, SPELL, card, ref
from pipeline.transforms.strategy.tests.test_ability_permissions import ALLOW, LINES, STATIC
from pipeline.transforms.strategy.tests.test_damage_rules import VIGOR, counters, damage, shield
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_pending_replacement import static
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named


@pytest.fixture
def direct(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def build(source: dict, action: dict) -> ConditionalGraph:
    doc = dict(EMPTY, abilities=[action])
    packet = Extraction.model_validate(
        migrate_evidence(
            migrate_land(migrate_operations(migrate_requirements(doc)), source['oracle_text'].splitlines())
        )[0]
        if CANONICAL
        else doc
    )
    graph = deck((source, packet))
    assert not graph.gaps
    return graph.traverse()


def study(
    *,
    consumer: int = 1,
    origin: str = 'other',
    operand: str = 'body',
    guard: str = 't:artifact',
    supplier: str | None = 'tap',
) -> ConditionalGraph:
    """Two targets, a checked destruction and a separate success-dependent draw."""
    source = card(
        'Study',
        'Instant',
        "Tap target creature. If it's an artifact, destroy it. Untap a second target creature. Draw a card.",
    )
    slots = [named(name, targeting=True) for name in ('body', 'other')]
    test = {
        'participant': ref(operand),
        'guard': {'slot': 'object', 'fragment': guard, 'snapshot': 'resolution', 'condition': None},
    }
    effects = [
        dict(RESULT, event='became-tapped', subject=ref('body'), result_id='tap', requires=[]),
        dict(RESULT, event='permanent-destroyed', subject=ref(operand), after=[ref('tap', 'action')], requires=[]),
        dict(RESULT, event='untap', subject=ref(origin), result_id='untap', requires=[]),
        dict(DRAW, after=[ref(supplier, 'action')] if supplier else [], requires=[]),
    ]
    effects[consumer]['check'] = [test]
    return build(source, dict(SPELL, targets=slots, effects=effects))


def test_check_is_numbered_within_its_own_domain_even_after_success(direct: None) -> None:
    graph = study()
    (destroy,) = [row for row in snapshot(graph)['refs'] if row['output']['event'] == 'permanent-destroyed']
    assert destroy['after']
    assert destroy['selections']['uses'] == [['check/0/participant/', '@selection/0'], ['subject/', '@selection/0']]


@pytest.mark.parametrize(
    ('change', 'affected'),
    [
        ({'consumer': 0}, 'became-tapped'),
        ({'origin': 'body'}, 'untap'),
        ({'operand': 'other'}, 'permanent-destroyed'),
        ({'guard': 't:land'}, 'permanent-destroyed'),
        ({'supplier': 'untap'}, 'draw-a-card'),
        ({'supplier': None}, 'draw-a-card'),
    ],
)
def test_moving_or_removing_evidence_loses_its_consumer(direct: None, change: dict, affected: str) -> None:
    before, after = study(), study(**change)
    delta = compare_graphs(before, after).abilities
    assert delta == compare_graphs(snapshot(before), snapshot(after)).abilities
    assert delta.lost == delta.gained
    assert any((port := before.abilities[i].output) and port.event == affected for i in delta.lost)
    assert any((port := before.abilities[i].output) and port.event == 'became-target' for i, _ in delta.matched)
    assert snapshot(before) == snapshot(study())


def test_permission_keeps_its_allowance_and_empty_evidence_domains(direct: None) -> None:
    action = dict(STATIC, effects=[ALLOW], conditions=['on each of your turns'])
    graph = build(card('Guide', 'Enchantment', LINES[0]), action)
    (row,) = snapshot(graph)['refs']
    if CANONICAL:
        assert row['permission'] is row['output'] is None
        assert row['provision']['operation'] == 'play-land'
        assert row['provision']['consequence'] == {'kind': 'additional-plays', 'count': 1}
        assert row['requires'] == row['after'] == []
        (edge,) = graph.abilities
        assert edge.printed_result is not None and not edge.printed_result.check
        return
    permission = row['permission']
    assert permission['additional_plays'] == 1
    assert permission['requires'] == permission['check'] == permission['after'] == []


def test_pending_result_and_its_parent_have_independent_evidence_domains(direct: None) -> None:
    match = damage('you', 'other', fragment='t:creature')
    graph = build(card('Vigor', 'Creature', VIGOR), static(VIGOR, match, shield(counters('+1/+1'))))
    (row,) = snapshot(graph)['refs']
    declaration = row['replacement']['declaration']
    result = declaration['replace']['disposition']['result']
    assert result['subject'] == ref('trigger', 'recipient')
    assert result['quantity'] == {'from': 'trigger', 'property': 'amount'}
    for evidence in (declaration, result):
        assert evidence['requires'] == evidence['check'] == evidence['after'] == []
