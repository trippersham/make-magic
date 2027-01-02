"""Redirect to a created holder through the same selector as a printed permanent."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.graph_builder import CANONICAL
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    MAKE,
    SPELL,
    SPIRIT,
    archived_packet,
    card,
    packet,
    watcher,
)
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_directed_response import redirector
from pipeline.transforms.strategy.tests.test_linked_token_controller import CREATOR, LEVELER, leveler
from pipeline.transforms.strategy.tests.test_wc_participant_contract import effect, spell
from pipeline.transforms.strategy.tests.test_wc_response_shapes import DIRECTED, SOURCE, responding
from pipeline.transforms.strategy.tests.test_wc_target_eligibility import selection


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def build(*, shroud=False):
    """Supply Spellskite's ability on a Food directly, independently of copy expansion."""
    redirect = packet(responding(DIRECTED)) if CANONICAL else redirector()[1]
    text = SOURCE['oracle_text']
    listen = 'Whenever this token becomes a target, draw a card.'
    _, listener = watcher('became-target', subject='self', actor='either')
    draw = listener.abilities[0].model_copy(update={'line': 2})
    food = dict(
        SPIRIT,
        type_line='Artifact — Food',
        power=None,
        toughness=None,
        keywords=['Shroud'] if shroud else [],
        lines=[text, listen],
        abilities=[*redirect.abilities, draw],
    )
    make = dict(MAKE, quantity=1, definition='food')
    create = spell([], effect(make)) if CANONICAL else dict(SPELL, effects=[make])
    maker = packet(create, tokens=[{'definition': 'food', 'token': food}])
    quality = 'shroud and ' if shroud else ''
    create_text = f'Create a Food token with {quality}"{text}" and "{listen}"'
    level = leveler(CREATOR)
    return deck(
        (card('Maker', 'Sorcery', create_text), maker),
        (SOURCE, redirect),
        (card('First', 'Creature'), packet()),
        (card('Other', 'Sorcery', create_text), maker),
        selection(),
        (LEVELER, archived_packet(*level.pop('abilities'), **level)),
        watcher('became-target', actor='either', fragment='t:artifact', token=True),
    )


def test_redirect_keeps_the_original_selector_and_reports_the_token_to_listeners():
    graph = replace(build(), _opposing=frozenset({5}))
    view = graph.traverse()
    (printed,) = graph.select(Selector(1, 'became-target'))
    (holder,) = graph.select(Selector(0, 'became-target'))
    (other,) = graph.select(Selector(3, 'became-target'))
    member = Member(holder.object_id, 'object', controller='you', token=True)
    (exile,) = graph.select(Selector(4, 'became-target'))
    assert view.response(printed, exile, target=2, replacement=1).possible is True
    for proposal in (member, replace(member, resolution={'type_line': 'Artifact Creature — Food'})):
        rejected = view.response(holder, exile, target=2, replacement=proposal)
        assert rejected.selected is True and rejected.possible is False and not rejected.paths
    cast, attack = graph.select(Selector(5, 'became-target'))
    for action in (cast, attack):
        assert view.response(printed, action, target=2, replacement=1).possible is True
        decision = view.response(holder, action, target=2, replacement=member)
        assert decision.selected is True and decision.possible is True
        assert sorted(p.target.position for p in decision.paths) == [0, 6]
        for path in decision.paths:
            assert path.source is action and path.position is None
            assert path.participant == ('token', holder.holder)
            assert path.targeting and path.targeting.redirected and not path.targeting.cast
            assert path.targeting.controller == 'opponent' and path.targeting.object_controller == 'you'
            assert path.targeting.kind == 'ability' and not path.targeting.external
        assert view.response(other, action, target=2, replacement=member).possible is False
        assert view.response(holder, action, target=0, replacement=member).possible is False


def test_only_the_bound_token_can_replace_the_target():
    graph = build()
    view = graph.traverse()
    (holder,) = graph.select(Selector(0, 'became-target'))
    action, _ = graph.select(Selector(5, 'became-target'))
    member = Member(holder.object_id, 'object', controller='you', token=True)
    for responder, source in ((replace(holder), action), (holder, replace(action))):
        with pytest.raises(ValueError, match='belong to this graph'):
            view.response(responder, source, target=2, replacement=member)
    for wrong in (
        holder.position,
        replace(member, identity='1'),
        replace(member, position=holder.position),
        replace(member, kind='spell'),
        replace(member, token=False),
        replace(member, controller='opponent'),
        replace(member, zone='graveyard'),
    ):
        result = view.response(holder, action, target=2, replacement=wrong)
        assert result.selected is True and result.possible is False and not result.paths
    for missing in (
        None,
        replace(member, identity=None),
        replace(member, token=None),
        replace(member, controller=None),
    ):
        result = view.response(holder, action, target=2, replacement=missing)
        assert result.selected is True and result.possible is None and not result.paths
    assert view.response(holder, action, target=2, replacement=member).possible is True


@pytest.mark.parametrize('shroud', [False, True])
def test_token_target_needs_its_own_creator_characteristics_and_permissions(shroud):
    graph = build(shroud=shroud)
    view = graph.traverse()
    (holder,) = graph.select(Selector(0, 'became-target'))
    action, _ = graph.select(Selector(5, 'became-target'))
    member = Member(holder.object_id, 'object', controller='you', token=True)
    assert view.response(holder, action, target=2, replacement=member).possible is (not shroud)
    for incomplete in (
        replace(view, abilities=tuple(a for a in view.abilities if a.key != holder.holder)),
        replace(view, _subjects={key: face for key, face in view._subjects.items() if key != holder.holder}),
        replace(view, _rules=None),
        replace(view, _receipts=None),
    ):
        result = incomplete.response(holder, action, target=2, replacement=member)
        assert result.selected is True and result.possible is None and not result.paths
    assert view.response(holder, action, target=2, replacement=member).possible is (not shroud)
