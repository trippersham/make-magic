"""A replacement supplied by the ability is not a choice of any legal target."""

import pytest

from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACT,
    OBJ,
    RESULT,
    SLOT,
    SPELL,
    graph,
    packet,
    ref,
)
from pipeline.transforms.strategy.tests.test_conditional_edges import card
from pipeline.transforms.strategy.token_rules import Cost

CHANGE = 'Change a target of target spell or ability to this creature.'


def interaction(*, replacement='self', body=CHANGE, clause=CHANGE, aim='t:creature'):
    creature = dict(OBJ, zone='battlefield', fragment=aim, controller='either', id='original', **SLOT)
    tap = dict(RESULT, event='became-tapped', subject=ref('original'))
    original = packet(dict(SPELL, targets=[creature], effects=[tap]))
    kind = {'controller': 'either', 'guards': [], 'fragment': ''}
    action = dict(SLOT, id='selected', one_of=[dict(kind, kind='spell', zone='stack'), dict(kind, kind='ability')])
    rule = {
        'operation': 'change',
        'kind': 'either',
        'clause': clause,
        'single_only': False,
        'protects_you': False,
        'controlled': None,
    }
    redirect = dict(
        RESULT, response=rule, action=ref('selected'), replacement=ref(replacement) if replacement else None
    )
    reply = packet(dict(ACT, cost=Cost(mana='{U/P}').model_dump(), targets=[action], effects=[redirect]))
    return graph(
        (card('Aim', 'Instant', 'Tap target creature.'), original),
        (card('Redirect', 'Creature', '{U/P}: ' + body), reply),
        (card('First', 'Artifact Creature', ''), packet()),
        (card('Third', 'Creature', ''), packet()),
    )


def test_source_restriction_and_original_selection_must_both_hold():
    g = interaction()
    [rule] = [a for a in g.abilities if a.response]
    assert rule.output and rule.output.subject == 'self' and rule.output.event == 'became-target'
    [action] = [a for a in g.abilities if a.position == 0 and a.output and a.output.event == 'became-target']
    assert g.response(rule, action, target=2, replacement=1).possible is True
    assert g.response(rule, action, target=2, replacement=3).possible is False
    assert g.response(rule, action, target=1, replacement=1).possible is False


@pytest.mark.parametrize(
    'kwargs',
    [
        {'replacement': None},
        {'replacement': 'action'},
        {'body': 'Change a target of target spell or ability.'},
        {'clause': 'Change a target of target spell or ability.'},
    ],
)
def test_unproved_replacement_never_becomes_an_open_choice(kwargs):
    g = interaction(**kwargs)
    assert g.incomplete and not any(a.response for a in g.abilities)
