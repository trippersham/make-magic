"""Separate positive-length catalog paths from returns through the commander's abilities."""

from collections import defaultdict
from pathlib import Path

import pytest

from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.engine_report import identify_engines
from pipeline.transforms.strategy.machine_vocab import empty_store
from pipeline.transforms.strategy.strategy_graph import elect_engine_units
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    DRAW,
    RESULT,
    SPELL,
    TRIGGER,
    archived_packet,
    ref,
    trigger,
)
from pipeline.transforms.strategy.tests.test_conditional_edges import Recorded, branch, card, end, hydrate
from pipeline.transforms.strategy.tests.test_trigger_links import record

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


@pytest.mark.parametrize('with_ability', [True, False])
def test_unrelated_record_preserves_missing_commanders_catalog_path(with_ability: bool):
    kilo = card('Kilo', 'Legendary Artifact Creature', 'Whenever Kilo becomes tapped, proliferate.', role='commander')
    kilo['otags'] = [A, B]
    study = card('Study', 'Sorcery', 'Draw a card.')
    bear = card('Bear', 'Creature')
    deck = {'cards': [kilo, study, bear]}
    store = empty_store()
    catalog = identify_engines(deck, store=store).commander_loop
    assert catalog and catalog['closes']

    if with_ability:
        store.cards['Study'] = record(study, archived_packet(dict(SPELL, effects=[DRAW])))
    else:
        store.cards['Bear'] = record(bear, archived_packet())
    report = identify_engines(deck, store=store)
    assert report.conditional.incomplete == ((0, 2) if with_ability else (0, 1))
    assert not report.conditional.paths
    assert report.commander_loop == catalog
    assert 'requires a catalog path' in report.raw_isolation['note']


@pytest.mark.parametrize('extra', ['', '\nFlying'])
def test_tapping_kilo_does_not_witness_a_return(tmp_path: Path, extra: str):
    kilo = card('Kilo', 'Legendary Artifact Creature', 'Whenever Kilo becomes tapped, proliferate.', role='commander')
    kilo['otags'] = [A, B]
    kilo['oracle_text'] += extra  # An uncovered sibling cannot turn this ability into a return.
    tap = card('Tap', 'Enchantment', 'Tap enchanted creature.')
    backend = Recorded(
        Kilo=[branch('grow', end('became-tapped', 'self'), end('proliferate', 'player'))],
        Tap=[branch('tap', None, end('became-tapped', 'deck', 't:creature'))],
    )
    hydrate(tmp_path, [kilo, tap], backend)
    for cards, sources in [([kilo], []), ([kilo, tap], ['Tap'])]:
        report = identify_engines({'cards': cards}, store_dir=tmp_path)
        assert report.conditional.incomplete == ((0,) if extra else ())
        assert [p.source.card for p in report.conditional.paths] == sources
        probe = report.commander_loop
        assert probe is not None
        assert B in probe['reaches_back_to']
        assert not probe['closes']


@pytest.mark.parametrize(('face', 'closes'), [('Gain', True), ('Back', False)])
def test_return_uses_only_the_selected_commander_face(face: str, closes: bool):
    commander = card(
        'Gain // Back',
        'Creature // Creature',
        role='commander',
        selected_face=face,
        card_faces=[
            card('Gain', 'Creature', 'Whenever you draw a card, you gain 1 life.'),
            card('Back', 'Creature'),
        ],
    )
    draw = card('Draw', 'Creature', 'Whenever you gain life, draw a card.')
    gain = dict(RESULT, event='lifegain', subject=ref('you'), quantity=1)
    store = empty_store()
    for source, event, result in [(commander, 'draw-a-card', gain), (draw, 'lifegain', DRAW)]:
        action = dict(TRIGGER, triggers=[trigger(event, subject='player')], effects=[result])
        store.cards[source['oracle_id']] = record(source, archived_packet(action))

    report = identify_engines({'cards': [commander, draw]}, store=store)
    assert not report.conditional.incomplete
    assert {p.event for p in report.conditional.paths} == ({'lifegain', 'draw-a-card'} if closes else set())
    assert report.commander_loop and report.commander_loop['closes'] is closes
    recursive = {e['event'] for e in report.raw_isolation['engines'] if e['kind'] == 'recursive-engine'}
    assert recursive == ({'lifegain', 'draw-a-card'} if closes else set())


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
