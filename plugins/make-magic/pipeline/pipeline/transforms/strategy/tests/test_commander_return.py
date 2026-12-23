"""Separate positive-length catalog paths from returns through the commander's abilities."""

from collections import defaultdict
from pathlib import Path

import pytest

from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.engine_report import identify_engines
from pipeline.transforms.strategy.strategy_graph import elect_engine_units
from pipeline.transforms.strategy.tests.test_conditional_edges import Recorded, branch, card, end, hydrate

A, B, C = 'repeatable-proliferate', 'counters-matter', 'counter-fuel'
AB = (A, B, 'proliferate')
BC = (B, C, 'counter-placed')
CA = (C, A, 'counter-placed')


@pytest.mark.parametrize(
    ('edges', 'tags', 'expected'),
    [
        ([AB, BC], [B], []),  # The middle vertex is both a producer and a consumer.
        ([AB, BC, CA], [B], [B]),
        ([(B, B, 'counter-placed')], [B], [B]),
        ([AB, BC], [A, B], [B]),  # One seed can reach a different seed.
        ([AB, BC], [A, C], [C]),
    ],
)
def test_return_requires_at_least_one_edge(edges, tags, expected):
    commander = {'name': 'Middle', 'role': 'commander', 'otags': tags}
    weights = defaultdict(float, {A: 1.0, B: 2.0, C: 1.0})
    probe = elect_engine_units({A, B, C}, edges, weights, load_assets(), [commander])['commander_loop']
    assert probe is not None
    assert probe['reaches_back_to'] == expected
    assert probe['closes'] is bool(expected)


def test_derived_commander_consumer_can_receive_an_actual_edge():
    commander = {'name': 'Land', 'role': 'commander', 'otags': ['recursion-land']}
    edge = ('recursion-land', 'landfall', 'land-enters-battlefield')
    weights = defaultdict(float, {'recursion-land': 1.0, 'landfall': 1.0})
    probe = elect_engine_units(set(weights), [edge], weights, load_assets(), [commander])['commander_loop']
    assert probe is not None
    assert probe['reaches_back_to'] == ['landfall']
    assert probe['closes']


def test_tapping_kilo_does_not_witness_a_return(tmp_path: Path):
    kilo = card('Kilo', 'Legendary Artifact Creature', 'Whenever Kilo becomes tapped, proliferate.', role='commander')
    kilo['otags'] = [A, B]
    tap = card('Tap', 'Enchantment', 'Tap enchanted creature.')
    backend = Recorded(
        Kilo=[branch('grow', end('became-tapped', 'self'), end('proliferate', 'player'))],
        Tap=[branch('tap', None, end('became-tapped', 'deck', 't:creature'))],
    )
    hydrate(tmp_path, [kilo, tap], backend)
    for cards, sources in [([kilo], []), ([kilo, tap], ['Tap'])]:
        report = identify_engines({'cards': cards}, store_dir=tmp_path)
        assert [p.source.card for p in report.conditional.paths] == sources
        probe = report.commander_loop
        assert probe is not None
        assert B in probe['reaches_back_to']
        assert not probe['closes']


def test_return_must_include_the_commander_branch(tmp_path: Path):
    cards = [
        card('Gain', 'Creature', 'Whenever you draw a card, you gain life.', role='commander'),
        card('Draw', 'Creature', 'Whenever you gain life, draw a card.'),
        card('Watch', 'Creature', 'Whenever you draw a card, proliferate.'),
    ]
    backend = Recorded(
        Gain=[branch('gain', end('draw-a-card', 'player'), end('lifegain', 'player'))],
        Draw=[branch('draw', end('lifegain', 'player'), end('draw-a-card', 'player'))],
        Watch=[branch('watch', end('draw-a-card', 'player'), end('proliferate', 'player'))],
    )
    hydrate(tmp_path, cards, backend)
    for commander, expected in [('Gain', True), ('Watch', False)]:
        for c in cards:
            c['role'] = 'commander' if c['name'] == commander else 'main'
        report = identify_engines({'cards': cards}, store_dir=tmp_path)
        assert {(p.source.card, p.target.card) for p in report.conditional.paths} == {
            ('Draw', 'Gain'),
            ('Gain', 'Draw'),
            ('Draw', 'Watch'),
        }
        assert report.commander_loop is not None
        assert report.commander_loop['closes'] is expected


@pytest.mark.parametrize(('kind', 'expected'), [('sorcery', False), ('instant', True)])
def test_relay_requires_a_compatible_copy(tmp_path: Path, kind: str, expected: bool):
    cards = [
        card('Copy', 'Creature', 'Whenever you cast an instant spell, copy it.', role='commander'),
        card('Cast', 'Creature', f'Whenever you copy a spell of type {kind}, cast an instant spell.'),
        card('I', 'Instant'),
        card('S', 'Sorcery'),
    ]
    backend = Recorded(
        Copy=[branch('copy', end('spell-cast', 'any', 't:instant'), end('spell-copied', 'deck'))],
        Cast=[branch('cast', end('spell-copied', 'any', f't:{kind}'), end('spell-cast', 'deck', 't:instant'))],
    )
    hydrate(tmp_path, cards[:2], backend)
    report = identify_engines({'cards': cards}, store_dir=tmp_path)
    recursive = {e['event'] for e in report.raw_isolation['engines'] if e['kind'] == 'recursive-engine'}
    assert recursive == ({'spell-cast', 'spell-copied'} if expected else set())
    assert report.commander_loop is not None
    assert report.commander_loop['closes'] is expected
