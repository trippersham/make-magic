"""A replacement supplied by the ability is not a choice of any legal target."""

import pytest

from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACT,
    DRAW,
    OBJ,
    RESULT,
    SLOT,
    SPELL,
    graph,
    packet,
    ref,
)
from pipeline.transforms.strategy.tests.test_ability_selection import DAMAGE, PERMANENT, PLAYER
from pipeline.transforms.strategy.tests.test_conditional_edges import card
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named
from pipeline.transforms.strategy.token_rules import Cost

CHANGE = 'Change a target of target spell or ability to this creature.'


def redirector(*, replacement='self', body=CHANGE, clause=CHANGE):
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
    return card('Redirect', 'Creature', '{U/P}: ' + body), reply


def interaction(*, replacement='self', body=CHANGE, clause=CHANGE, aim='t:creature'):
    creature = dict(OBJ, zone='battlefield', fragment=aim, controller='either', id='original', **SLOT)
    tap = dict(RESULT, event='became-tapped', subject=ref('original'))
    original = packet(dict(SPELL, targets=[creature], effects=[tap]))
    return graph(
        (card('Aim', 'Instant', 'Tap target creature.'), original),
        redirector(replacement=replacement, body=body, clause=clause),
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


@pytest.mark.parametrize('activated', [False, True])
def test_player_only_target_allows_selection_but_rejects_a_creature(monkeypatch, activated):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    slot = named('reader', targeting=True, eligible=PLAYER) if activated else dict(SLOT, id='reader', **PLAYER)
    action = dict(ACT, cost=Cost(mana='{1}').model_dump()) if activated else SPELL
    draw = packet(dict(action, targets=[slot], effects=[dict(DRAW, subject=ref('reader'))]))
    text = ('{1}: ' if activated else '') + 'Target player draws a card.'
    g = deck(redirector(), (card('Study', 'Artifact' if activated else 'Instant', text), draw))
    assert not g.gaps
    (rule,) = g.select(Selector(0, 'became-target'))
    (original,) = g.select(Selector(1, 'draw-a-card'))
    player = Member('B', 'player')
    creature = Member('body', 'object', 0, zone='battlefield')
    assert g.participants(original, {'reader': (player,)}, actor='A').possible is True
    assert g.participants(original, {'reader': (creature,)}, actor='A').possible is False
    view = g.traverse()
    assert view.response(rule, original, replacement=0).possible is None
    assert view.response(rule, original, target='opponent').possible is None
    result = view.response(rule, original, target='opponent', replacement=0)
    assert result.selected is True
    assert result.possible is False
    assert not result.paths


def test_player_result_of_a_mixed_target_does_not_exclude_a_creature(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    slot = named('hit', targeting=True, eligible={'one_of': {'player': PLAYER, 'permanent': PERMANENT}})
    damage = dict(DAMAGE, recipient=ref('hit'), amount=1)
    spell = packet(dict(SPELL, targets=[slot], effects=[damage]))
    g = deck(redirector(), (card('Spark', 'Instant', 'Spark deals 1 damage to any target.'), spell))
    assert not g.gaps
    (rule,) = g.select(Selector(0, 'became-target'))
    (original,) = g.select(Selector(1, 'damage-dealt', subject='player'))
    creature = Member('body', 'object', 0, zone='battlefield')
    (permanent,) = g.select(Selector(1, 'damage-dealt', subject='deck'))
    assert g.participants(original, {'hit': (Member('A', 'player'),)}, actor='A').possible is True
    assert g.participants(permanent, {'hit': (creature,)}, actor='A').possible is True
    result = g.traverse().response(rule, original, target='you', replacement=0)
    assert result.selected is True
    assert result.possible is None
