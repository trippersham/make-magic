"""A printed keyword list can supply multiple receipts for a single shared expansion."""

import pytest

from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.tests.test_ability_compiler import BASE, card, packet
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical standalone keyword receipts')


def receipt(position, text):
    return dict(BASE, occurrence=position, keyword={'name': text.lower(), 'clause': text})


@pytest.mark.parametrize(
    ('name', 'types', 'line', 'term', 'copies'),
    [
        ('Apex Devastator', 'Creature — Chimera Hydra', 'Cascade, cascade, cascade, cascade', 'cascade', 4),
        ('Thor Odinson', 'Legendary Creature — God Warrior Hero', 'Flying, vigilance, prowess, prowess', 'prowess', 2),
        ('Maelstrom Wanderer', 'Legendary Creature — Elemental', 'Cascade, cascade', 'cascade', 2),
        ('Scurry of Squirrels', 'Creature — Squirrel Scout', 'Myriad, myriad', 'myriad', 2),
    ],
)
def test_one_or_all_receipts_expand_each_actual_occurrence_once(name, types, line, term, copies):
    src = card(name, types, line)
    every = [receipt(i, text) for i, text in enumerate(line.split(', '), 1)]
    full = deck((src, packet(keywords=every)))
    concise = deck((src, packet(keywords=every[: 1 - copies])))
    assert not concise.gaps and not full.gaps
    assert full.abilities == concise.abilities
    repeated = [e for e in full.abilities if e.keyword_rule == term]
    assert len({e.source_id for e in repeated}) == copies
    actions = {e.action_id for e in repeated if e.kind == 'triggered'}
    assert None not in actions and len(actions) == copies
    for delayed in (e for e in repeated if e.kind == 'delayed'):
        assert any(e.key == delayed.created_by and e.source_id == delayed.source_id for e in repeated)


@pytest.mark.parametrize(
    'position,clause', [(1, 'prowess'), (2, 'prowess'), (4, 'flying'), (3, 'prowess'), (5, 'prowess')]
)
def test_only_a_distinct_matching_printed_position_can_repeat_a_claim(position, clause):
    src = card('Thor Odinson', 'Legendary Creature — God Warrior Hero', 'Flying, vigilance, prowess, prowess')
    claims = [receipt(1, 'Flying'), receipt(2, 'vigilance'), receipt(3, 'prowess'), receipt(position, clause)]
    assert deck((src, packet(keywords=claims))).gaps


def test_a_shared_keyword_supplies_its_fixed_delta_without_an_authored_declaration():
    from dataclasses import replace

    from pipeline.transforms.strategy.graph_observation import Selector

    source = card('Monastery Swiftspear', 'Creature — Human Monk', 'Haste, prowess')
    graph = deck((source, packet(keywords=[receipt(1, 'Haste'), receipt(2, 'prowess')])))
    assert not graph.gaps
    (edge,) = graph.select(Selector(0, 'power-toughness-changed'))
    delta = graph.population_value(edge)
    assert (delta.power, delta.toughness) == (1, 1)
    with pytest.raises(ValueError):
        graph.population_value(replace(edge))
