"""One trigger can have mutually exclusive results in a single printed instruction."""

import pytest

from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    MAKE,
    OBJ,
    TRIGGER,
    card,
    packet,
    trigger,
)
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

LAND = 'Landfall — Whenever a land you control enters, '
FOOD = 'create a Food token or a Treasure token.'
REMINDER = (
    ' (Food is an artifact with "{2}, {T}, Sacrifice this token: You gain 3 life." Treasure '
    'is an artifact with "{T}, Sacrifice this token: Add one mana of any color.")'
)


def _alternatives(*rules, text=FOOD, modes=('one', 'two'), actor='you', triggers=None, **bounds):
    options = [{'id': name, 'line': 1, 'cost': None} for name in modes]
    effects = [
        dict(
            MAKE,
            rule=rule,
            subject=dict(OBJ, token=True, controller='you'),
            line=1,
            mode=name,
            definition=None,
            quantity=1,
            result_id=None,
        )
        for name, rule in zip(modes, rules, strict=True)
    ]
    choice = {'options': options, 'minimum': 1, 'maximum': 1, 'repeatable': False} | bounds
    action = dict(
        TRIGGER,
        choices=choice,
        triggers=triggers or [trigger('land-enters-battlefield', fragment='t:land', actor=actor)],
        effects=effects,
    )
    return deck((card('Supplier', 'Creature', LAND + text), packet(action)))


@pytest.mark.parametrize('builder', ['reader', 'direct'])
@pytest.mark.parametrize(
    'a,b,text',
    [('food', 'treasure', FOOD + REMINDER), ('treasure', 'clue', 'create a Treasure token or a Clue token.')],
)
def test_inline_choices_keep_distinct_token_abilities_on_one_trigger(monkeypatch, builder, a, b, text):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', builder)
    graph = _alternatives(a, b, text=text)
    assert not graph.gaps
    edges = graph.select(Selector(0, 'token-created'))
    assert {e.mode: e.rule for e in edges} == {'one': a, 'two': b}
    assert len({e.action_id for e in edges}) == 1
    assert all(e.trigger and e.trigger.event == 'land-enters-battlefield' for e in edges)
    assert {e.output.event for e in graph.abilities if e.holder and e.output} >= {
        'mana-produced',
        'lifegain' if a == 'food' else 'draw-a-card',
    }


@pytest.mark.parametrize(
    'changes',
    [
        {'triggers': [trigger('creature-enters-battlefield', fragment='t:creature')]},
        {
            'triggers': [
                trigger('land-enters-battlefield', fragment='t:land'),
                trigger('creature-enters-battlefield', fragment='t:creature'),
            ]
        },
        {'triggers': [trigger('land-enters-battlefield', fragment='t:creature')]},
        {'modes': ('duplicate', 'duplicate')},
        {'actor': 'opponent'},
        {'actor': 'either'},
        {'maximum': 2},
        {'repeatable': True},
        {'minimum': 0},
        {'text': 'create a Food token and a Treasure token.'},
        {'text': 'create a Food token. (Create a Food token or a Treasure token.)'},
        {'text': 'create a Food token or a Clue token.'},
    ],
)
def test_invalid_choice_cannot_supply_a_token(monkeypatch, changes):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    graph = _alternatives('food', 'treasure', **changes)
    assert graph.gaps and not graph.select(Selector(0, 'token-created')) and not graph.tokens
