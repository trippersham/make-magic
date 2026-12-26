"""A protection rule can spell out the complete union of permanent types."""

import pytest

from pipeline.transforms.strategy.fragments import PERMANENT
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    CREATURE,
    RESULT,
    SLOT,
    SPELL,
    card,
    packet,
    ref,
)
from pipeline.transforms.strategy.tests.test_direct_graph import disable_reader
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

ANY = '(t:artifact or t:battle or t:creature or t:enchantment or t:land or t:planeswalker)'


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    disable_reader(monkeypatch)


def compile_response(controlled, side='you', noun='permanent'):
    clause = f'Counter target spell that targets a {noun} you control.'
    target = dict(SLOT, id='original', kind='spell', zone='stack', fragment='', controller='either', guards=[])
    rule = {
        'operation': 'counter',
        'kind': 'spell',
        'clause': clause,
        'single_only': False,
        'protects_you': False,
        'controlled': controlled,
    }
    effect = dict(RESULT, response=rule, action=ref('original'), replacement=None)
    protect = card('Protect', 'Instant', clause), packet(dict(SPELL, targets=[target], effects=[effect]))
    aim = dict(CREATURE, fragment='', controller=side)
    tap = dict(RESULT, event='became-tapped', subject=ref('body'))
    spell = card('Tap', 'Instant', 'Tap target permanent.'), packet(dict(SPELL, targets=[aim], effects=[tap]))
    return deck(protect, spell, (card('Trinket', 'Artifact'), packet()))


@pytest.mark.parametrize('controlled', ['', ANY, PERMANENT, ANY[1:-1]])
@pytest.mark.parametrize('side', ['you', 'opponent'])
def test_permanent_equivalence_keeps_the_controller_and_action(controlled, side):
    g = compile_response(controlled, side)
    assert not g.gaps
    rule = next(a for a in g.abilities if a.response)
    assert rule.response and rule.response.controlled == controlled
    action = next(a for a in g.abilities if a.position == 1 and a.output and a.output.event == 'became-target')
    assert g.traverse().response(rule, action, target=2).possible is (side == 'you')


@pytest.mark.parametrize(
    'controlled',
    [
        ANY.replace(' or t:battle', ''),
        ANY + ' or t:instant',
        ANY + ' t:creature',
        ANY.replace('t:land', '-t:land'),
        ANY.replace(' or t:battle', ' t:battle'),
    ],
)
def test_malformed_scope_cannot_rewrite_the_protected_set(controlled):
    assert compile_response(controlled).gaps


def test_full_union_cannot_expand_creature_only_protection():
    assert compile_response(ANY, noun='creature').gaps
