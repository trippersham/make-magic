"""A complete, cited upkeep command can supply the window for its own draw."""

import json
import os
import subprocess
import sys
from dataclasses import replace

import pytest

from pipeline.transforms.strategy.ability_compiler import resolve_card
from pipeline.transforms.strategy.ability_contract import Extraction
from pipeline.transforms.strategy.benchmark_continuity import compare_graphs
from pipeline.transforms.strategy.card_extraction import card_input
from pipeline.transforms.strategy.delayed_draws import Upkeep
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.tests.test_ability_compiler import EMPTY, card, packet, ref, trigger, watcher
from pipeline.transforms.strategy.tests.test_delayed_diagnostics import OFFERED, OWN, actions
from pipeline.transforms.strategy.tests.test_delayed_draws import OFFER, WHEN
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def schedule(*, offer_change=None, result_change=None, conditions=()):
    """Keep the two amounts distinct and expose both recipients to a listener."""
    cast, offer, own = actions()
    offer['conditions'] = list(conditions)
    own['conditions'] = list(conditions)
    offer.update(offer_change or {})
    offer['effects'][0].update(result_change or {})
    source = card('Suspend Judgment', 'Instant', f'Counter target spell. {OFFERED}\n{OWN}')
    return deck((source, packet(cast, offer, own)), watcher('draw-a-card', subject='player', actor='either'))


def resolution(graph):
    (creator,) = graph.select(Selector(0, 'spell-countered'))
    target = Member('chosen', 'spell', controller='opponent', owner='you', zone='stack')
    return Upkeep(creator, 1, 1, True, target, True, stack_identity='creator')


@pytest.mark.parametrize('conditions', [(), (WHEN,)])
def test_complete_window_binds_both_draws_and_preserves_the_offer(conditions):
    graph = schedule(conditions=conditions)
    upkeep = resolution(graph)
    offered, fixed = graph.delayed_draws(upkeep)
    assert not graph.gaps
    assert offered.matches('opponent') is True and offered.matches('you') is False
    assert fixed.matches('you') is True and fixed.matches('opponent') is False
    for receipt in (offered, fixed):
        assert graph.dependency_roles(receipt.ability) == {'created-by': (upkeep.creator,)}
        declaration = receipt.ability.declaration
        assert declaration and declaration.conditions == list(conditions)
    draw = offered.ability
    assert draw.optional and not fixed.ability.optional
    accepted = graph.propose_counts((draw, True, 2))
    assert accepted.possible is True and tuple(accepted.draws[draw.key]) == (1, 2)
    assert graph.propose_counts((draw, True, 3)).possible is False
    assert graph.propose_counts((draw, False, 0)).possible is True
    assert graph.propose_counts((fixed.ability, True, 3)).possible is True
    assert graph.propose_counts((fixed.ability, False, 0)).possible is False
    paths = [path for path in graph.traverse(upkeep=upkeep).paths if not path.source.position]
    assert [p.delayed_draw for p in paths] == [offered, fixed]
    assert [p.participant for p in paths] == [('player', 'opponent'), ('player', 'you')]


@pytest.mark.parametrize(
    'action, effect',
    [
        ({'conditions': ['upkeep']}, {}),
        ({'source_clause': None}, {}),
        ({'source_clause': f'Its controller {OFFER}'}, {}),
        ({'created_by': None}, {}),
        ({'created_by': ref('elsewhere', 'action')}, {}),
        ({'occurrence': 1}, {}),
        ({'triggers': [trigger('upkeep-begins', actor='you', subject='player')]}, {}),
        ({}, {'subject': ref('pending', via='owner')}),
        ({}, {'subject': ref('another', via='controller-before-move')}),
        ({}, {'conditions': ['may draw']}),
        ({}, {'quantity': 2}),
        ({}, {'optional': False}),
    ],
)
def test_bad_window_or_offer_leaves_only_the_casters_draw(action, effect):
    graph = schedule(offer_change=action, result_change=effect)
    assert graph.gaps
    assert not graph.select(Selector(0, 'draw-a-card', line=1))
    (fixed,) = graph.delayed_draws(resolution(graph))
    assert fixed.ability.line == 2 and fixed.matches('you') is True


def test_missing_or_hostile_upkeep_evidence_cannot_supply_a_draw():
    graph = schedule()
    good = resolution(graph)
    for changes, expected in (
        ({'number': 2}, False),
        ({'turn_offset': 0}, False),
        ({'legal': False}, False),
        ({'resolved': False}, False),
        ({'stack_identity': 'chosen'}, False),
        ({'number': None}, None),
        ({'target': None}, None),
        ({'stack_identity': None}, None),
        ({'legal': None}, None),
    ):
        bad = replace(good, **changes)
        assert [d.possible for d in graph.delayed_draws(bad)] == [expected, expected]
        assert not [p for p in graph.traverse(upkeep=bad).paths if not p.source.position]

    (alias,) = graph.select(Selector(0, 'spell-or-ability-countered'))
    assert not graph.delayed_draws(replace(good, creator=alias))
    assert good.target is not None
    missing = replace(good, target=replace(good.target, controller=None))
    offered, fixed = graph.delayed_draws(missing)
    assert offered.matches('opponent') is None and fixed.matches('you') is True
    assert [d.possible for d in graph.delayed_draws(good)] == [True, True]


@pytest.mark.parametrize('conditions, citation', [((), f'{OFFER} {WHEN}.'), ((WHEN,), OFFER)])
def test_same_upkeep_proof_retains_the_submitted_citations(conditions, citation):
    repeated = schedule(conditions=(WHEN,))
    other = schedule(conditions=conditions, result_change={'conditions': [citation]})
    before = repeated.traverse(upkeep=resolution(repeated))
    after = other.traverse(upkeep=resolution(other))
    report = compare_graphs(before, after)
    assert not report.abilities.lost and not report.abilities.gained
    assert not report.paths.lost and not report.paths.gained and not report.changed_evidence
    for graph, submitted, offer in ((before, (WHEN,), f'{OFFER} {WHEN}.'), (after, conditions, citation)):
        draws = [path for path in graph.paths if path.delayed_draw]
        assert len(draws) == 2
        for path in draws:
            assert sum(clause.count(WHEN) for clause in path.conditions) == 1
            edge = path.source
            assert edge.declaration and edge.declaration.conditions == list(submitted)
            assert edge.declaration.source_clause == (OFFERED if edge.optional else OWN)
            assert edge.printed_result and edge.printed_result.conditions == ([offer] if edge.optional else [])


def test_equivalent_timing_cannot_hide_a_different_controller():
    graph = schedule()
    upkeep = resolution(graph)
    assert upkeep.target
    before = graph.traverse(upkeep=upkeep)
    other = replace(upkeep, target=replace(upkeep.target, controller='you'))
    changed = graph.traverse(upkeep=other)
    report = compare_graphs(before, changed)
    assert [before.paths[i].participant for i in report.assignments.lost] == [('player', 'opponent')]
    assert [changed.paths[i].participant for i in report.assignments.gained] == [('player', 'you')]
    restored = compare_graphs(before, graph.traverse(upkeep=upkeep))
    assert not restored.paths.lost and not restored.paths.gained


def _offer(citation):
    from tools.whole_card_migration import _upgrade

    caster = f'You draw a card {WHEN}.'
    source = card('Arcane Denial', 'Instant', f'Counter target spell. {OFFERED}\n{caster}')
    cast, later, own = actions()
    own.update(source_clause=caster)
    own['effects'][0]['quantity'] = 1
    later['effects'][0]['conditions'] = [citation]
    lines = card_input(source)['lines']
    wire = dict(EMPTY, abilities=[cast, later, own])
    if CANONICAL:
        wire, _ = _upgrade(wire, lines)
    doc = Extraction.model_validate_json(json.dumps(wire))
    return source, doc


def _canonical_offers():
    assert CANONICAL
    for clause in [OFFERED.removeprefix('Its controller '), OFFERED]:
        graph = deck(_offer(clause))
        assert not graph.gaps
        offered, fixed = graph.delayed_draws(resolution(graph))
        assert offered.matches('opponent') is True and offered.matches('you') is False
        assert fixed.matches('you') is True
        assert offered.ability.printed_result and offered.ability.printed_result.conditions == [clause]
        assert graph.propose_counts((offered.ability, True, 2)).possible is True
        assert graph.propose_counts((offered.ability, True, 3)).possible is False


def test_full_offer_belongs_only_to_the_canonical_contract():
    if CANONICAL:
        _canonical_offers()
        return
    source, doc = _offer(OFFERED)
    reader = resolve_card(doc, card_input(source)['lines'], source_name=source['name'])
    assert [issue.reason for issue in reader.diagnostics] == ['Invalid delayed draw effects/0/conditions']
    assert [e.line for e in deck((source, doc)).select(Selector(0, 'draw-a-card'))] == [2]
    short = deck(_offer(OFFERED.removeprefix('Its controller ')))
    assert [e.line for e in short.select(Selector(0, 'draw-a-card'))] == [1, 2]
    env = dict(os.environ, MAKE_MAGIC_AUTHOR_CONTRACT='canonical', MAKE_MAGIC_GRAPH_BUILDER='direct')
    env['PYTHONPATH'] = os.pathsep.join(sys.path)
    subprocess.run([sys.executable, '-B', __file__], env=env, check=True, timeout=60)


if __name__ == '__main__':
    _canonical_offers()
