"""A proposed life payment must occupy a Phyrexian slot on this activation."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.ability_restrictions import RestrictionFacts
from pipeline.transforms.strategy.casting_payments import assess_activation
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_activation_allocation import tome
from pipeline.transforms.strategy.tests.test_face_continuity import FLIP, etali

pytestmark = pytest.mark.skipif(not CANONICAL, reason='Canonical activation prices')


def debit(edge, **changes):
    facts = {'object': 'you', 'actor': 'you', 'source': edge.object_id, 'amount': 2, 'activation_id': 'use'}
    return Observation('life-loss-drain', facts | changes, {}, action=edge.source_id)


def quote(graph, edge, units, *payments, route: str | None = 'life', priority: str | None = 'you', **facts):
    use = {'object': edge.object_id, 'actor': 'you', 'choice': route, 'activation_id': 'use'}
    proposal = Observation('ability-activated', use | facts, {}, action=edge.source_id)
    window = RestrictionFacts(edge.source_id, edge.object_id, 'you', 'you', priority, True, True)
    return assess_activation(graph, edge, proposal, units, window=window, payments=payments)


def test_life_is_a_proposal_on_the_same_use_and_never_a_mana_unit():
    graph = etali()
    (flip,) = graph.select(Selector(0, FLIP))
    generic = ('C',) * 9
    life = debit(flip)
    elected = (*generic, life)
    assert quote(graph, flip, elected, mana_spent=9) is True
    assert quote(graph, flip, elected, mana_spent=10) is False
    assert quote(graph, flip, elected[1:]) is False
    assert quote(graph, flip, (life, *generic)) is False
    assert quote(graph, flip, generic) is None
    assert quote(graph, flip, None) is None
    assert quote(graph, flip, elected, route='mana') is False
    assert quote(graph, flip, elected, route=None) is None
    assert quote(graph, flip, elected, priority='opponent') is False
    assert quote(graph, flip, elected, priority=None) is None
    assert quote(graph, flip, (*generic, 'G'), route='mana') is True
    assert quote(graph, flip, (*generic, 'R'), route='mana') is False
    assert quote(graph, flip, (*generic, replace(life, action=None))) is None
    for field in ('amount', 'source', 'actor', 'object', 'activation_id'):
        assert quote(graph, flip, (*generic, debit(flip, **{field: None}))) is None
    for bad in (
        debit(flip, amount=1),
        debit(flip, amount=4),
        debit(flip, actor='opponent'),
        debit(flip, object='opponent'),
        debit(flip, source='another'),
        debit(flip, activation_id='prior'),
        debit(flip, cast_id='other'),
        debit(flip, mana_symbol='W/P'),
        debit(flip, source_controller='opponent'),
        debit(flip, choice='mana'),
        debit(flip, quantity=3),
        replace(life, producer_key=(0, 1, 'other')),
        replace(life, completed=True),
        replace(life, action=flip.source_id._replace(line=42)),
        replace(life, event='lifegain'),
    ):
        assert quote(graph, flip, (*generic, bad)) is False
    assert quote(graph, flip, elected) is True


def test_mixed_elections_preserve_other_symbols_and_declared_payments():
    graph, draw, tap = tome('{1}{G/P}{W/P}')
    life = debit(draw)
    mixed = ('C', life, 'W')
    assert quote(graph, draw, mixed, tap) is True
    green, white = (debit(draw, mana_symbol=s) for s in ('G/P', 'W/P'))
    assert quote(graph, draw, ('C', green, white), tap, mana_spent=1) is True
    assert quote(graph, draw, ('C', white, green), tap, mana_spent=1) is False
    assert quote(graph, draw, ('C', 'G', life), tap) is True
    assert quote(graph, draw, ('C', 'W', life), tap) is False
    assert quote(graph, draw, ('C', life, 'G'), tap) is False
    assert quote(graph, draw, ('C', life, life), tap) is False
    assert quote(graph, draw, mixed) is False
    assert quote(graph, draw, mixed, replace(tap, facts=dict(tap.facts, activation_id='prior'))) is False
    assert quote(graph, draw, mixed, tap) is True
    other, ordinary, fee = tome('{1}{G}{W}')
    assert quote(other, ordinary, ('C', debit(ordinary), 'W'), fee) is False
    assert quote(other, ordinary, 'CGW', fee, route='mana') is True
