"""Prove which player can use a self trigger through the card and graph readers."""

import pytest

from pipeline.transforms.strategy.ability_contract import StaticAbility, TriggeredAbility
from pipeline.transforms.strategy.ability_resolution import qualified_trigger
from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.benchmark_contract import project
from pipeline.transforms.strategy.graph_observation import inspect_card
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACTION,
    DRAW,
    MAKE,
    OBJ,
    RESULT,
    SPELL,
    SPIRIT,
    TOKEN,
    TRIGGER,
    card,
    graph,
    packet,
    ref,
    trigger,
)
from pipeline.transforms.strategy.tests.test_trigger_links import record


def _draw(*routes):
    return dict(TRIGGER, triggers=list(routes), effects=[DRAW])


@pytest.mark.parametrize(
    ('event', 'action', 'zone', 'verb'),
    [
        ('creature-enters-battlefield', 'creature-enters-battlefield', 'hand', 'enters'),
        ('permanent-dies', 'permanent-destroyed', 'battlefield', 'dies'),
    ],
)
def test_controller_of_entrant_or_departing_permanent_gets_its_draw(event, action, zone, verb):
    doc = packet(_draw(trigger(event, subject='self', actor='either')))
    source = card('Observer', 'Creature', f'When this creature {verb}, draw a card.')
    for controller in ('you', 'opponent'):
        obj = dict(OBJ, zone=zone, controller=controller)
        if zone == 'hand':
            effect = dict(RESULT, event=action, subject=obj, tapped=None)
            who = 'your' if controller == 'you' else "an opponent's"
            text = f'Put a creature card from your hand onto the battlefield under {who} control.'
        else:
            effect = dict(RESULT, event=action, subject=obj)
            who = 'you control' if controller == 'you' else 'your opponents control'
            text = f'Destroy all creatures {who}.'
        producer = card('Move', 'Sorcery', text), packet(dict(SPELL, effects=[effect]))
        result = graph(producer, (source, doc))
        assert not result.incomplete
        paths = [p for p in result.paths if p.source.position == 0 and p.target.position == 1]
        assert len(paths) == (1 if controller == 'you' else 0)
        assert not result.unresolved


def test_equivalent_answers_converge_without_overwriting_the_cited_declaration():
    source = card('Observer', 'Creature', 'Whenever this creature enters or attacks, draw a card.')
    projections = []
    for actor in ('you', 'either'):
        routes = [
            trigger(event, subject='self', actor=actor) for event in ('creature-enters-battlefield', 'creature-attacks')
        ]
        doc = packet(_draw(*routes))
        snapshot = inspect_card(source, record(source, doc), set(load_assets().events))
        assert not snapshot.gaps
        draws = [a for a in snapshot.abilities if a.output and a.output.event == 'draw-a-card']
        assert len(draws) == 2
        assert all(a.trigger and a.trigger.actor == 'you' and a.declaration == doc.abilities[0] for a in draws)
        assert doc.model_dump(by_alias=True)['abilities'][0]['triggers'][0]['match']['actor'] == actor
        projections.append(project(snapshot))
    assert projections[0] == projections[1]


def test_self_attack_and_external_draw_keep_separate_actors():
    source = card('Observer', 'Creature', 'Whenever this creature attacks or an opponent draws a card, draw a card.')
    attack = trigger('creature-attacks', subject='self', actor='either')
    other = trigger('draw-a-card', subject='player', actor='opponent')
    result = graph((source, packet(_draw(attack, other))))
    assert not result.incomplete
    assert {(a.trigger.event, a.trigger.actor) for a in result.abilities if a.trigger} == {
        ('creature-attacks', 'you'),
        ('draw-a-card', 'opponent'),
    }


@pytest.mark.parametrize(
    ('event', 'subject', 'actor'),
    [
        ('became-target', 'self', 'opponent'),
        ('counter-placed', 'self', 'either'),
        ('card-exiled', 'self', 'either'),
        ('creature-enters-battlefield', 'other', 'either'),
    ],
)
def test_independent_actors_survive_qualification(event, subject, actor):
    source = card('Observer', 'Creature', 'Whenever this happens, draw a card.')
    result = graph((source, packet(_draw(trigger(event, subject=subject, actor=actor)))))
    assert not result.incomplete
    assert [a.trigger.actor for a in result.abilities if a.trigger] == [actor]


def test_opposing_self_trigger_is_withheld_without_losing_its_sibling():
    source = card('Observer', 'Creature', 'Whenever this creature enters or attacks, draw a card.')
    bad = trigger('creature-enters-battlefield', subject='self', actor='opponent')
    good = trigger('creature-attacks', subject='self')
    result = graph((source, packet(_draw(bad, good))))
    assert result.incomplete
    assert [a.trigger.event for a in result.abilities if a.trigger] == ['creature-attacks']


@pytest.mark.parametrize(
    ('action', 'event', 'verb', 'instruction', 'origin'),
    [
        ('became-tapped', 'became-tapped', 'becomes tapped', 'Tap', None),
        ('untap', 'untap', 'becomes untapped', 'Untap', None),
        ('permanent-destroyed', 'permanent-destroyed', 'is destroyed', 'Destroy', None),
        ('permanent-destroyed', 'permanent-leaves-battlefield', 'leaves the battlefield', 'Destroy', None),
        ('permanent-destroyed', 'card-enters-graveyard', 'dies', 'Destroy', 'battlefield'),
        ('card-exiled', 'card-exiled', 'is exiled from the battlefield', 'Exile', 'battlefield'),
    ],
)
def test_action_controller_does_not_take_the_permanents_trigger(action, event, verb, instruction, origin):
    source = card('Observer', 'Creature', f'When this creature {verb}, draw a card.')
    listener = packet(_draw(trigger(event, subject='self', actor='either', origin=origin)))
    for side, who in [('you', 'you control'), ('opponent', 'your opponents control')]:
        effect = dict(
            RESULT, event=action, subject=dict(OBJ, zone='battlefield', controller=side, fragment='t:creature')
        )
        producer = card('Move', 'Sorcery', f'{instruction} all creatures {who}.'), packet(dict(SPELL, effects=[effect]))
        result = graph(producer, (source, listener), (card('Other', 'Creature'), packet()))
        assert not result.incomplete and not result.unresolved
        assert [(p.position, p.listener.actor) for p in result.paths if p.source.position == 0] == (
            [(1, 'you')] if side == 'you' else []
        )


@pytest.mark.parametrize(('creator', 'link'), [(None, ref('prior')), (ref('first'), None)])
def test_separately_bound_trigger_keeps_its_actor(creator, link):
    entry = dict(trigger('creature-enters-battlefield', subject='self', actor='either'), same_as=link)
    ability = packet(dict(_draw(entry), created_by=creator)).abilities[0]
    assert isinstance(ability, TriggeredAbility)
    port = qualified_trigger(ability.triggers[0], ability)
    assert port and port.actor == 'either'


def test_replacement_and_nonbattlefield_movement_are_not_self_triggers_on_the_battlefield():
    entry = trigger('creature-enters-battlefield', subject='self', actor='either')
    ability = packet(dict(ACTION, kind='static', modifies=entry, effects=[DRAW])).abilities[0]
    assert isinstance(ability, StaticAbility)
    port = qualified_trigger(ability.modifies, ability)
    assert port and port.actor == 'either'
    for zone in ('hand', 'library', None):
        move = trigger('card-enters-graveyard', subject='self', actor='either', origin=zone)
        action = packet(_draw(move)).abilities[0]
        assert isinstance(action, TriggeredAbility)
        port = qualified_trigger(action.triggers[0], action)
        assert port and port.actor == 'either'


def test_token_definition_is_stable_and_each_creation_binds_its_own_controller():
    def maker(controller):
        text = 'When this token enters, draw a card.'
        use = _draw(trigger('creature-enters-battlefield', subject='self', actor='either'))
        token = dict(SPIRIT, lines=[text], abilities=[use])
        creation = dict(MAKE, subject=dict(TOKEN, controller=controller))
        doc = packet(dict(SPELL, effects=[creation]), tokens=[{'definition': 'spirit', 'token': token}])
        who = 'You create' if controller == 'you' else 'An opponent creates'
        source = card(controller, 'Sorcery', f'{who} two 1/1 Spirit creature tokens with "{text}"')
        return source, doc

    result = graph(maker('you'), maker('opponent'))
    assert not result.incomplete
    [definition] = result.token_cards
    # A saved reference names the definition independent of either maker.
    assert definition.card_id == 'token-31ccdae9908d6b51680a950f732ddabfe923c196eab628953a40bf230520c920'
    assert {
        (p.source.position, p.target.position, p.listener.actor, p.target.output.actor)
        for p in result.paths
        if p.target.holder and p.target.output
    } == {(0, 0, 'you', 'you'), (1, 1, 'opponent', 'opponent')}


def test_bad_token_trigger_leaves_the_maker_sibling_and_external_listener_visible():
    text = 'Whenever this token enters or attacks, draw a card.'
    entry = trigger('creature-enters-battlefield', subject='self')
    attack = trigger('creature-attacks', subject='self', actor='opponent')
    token = dict(SPIRIT, lines=[text], abilities=[_draw(entry, attack)])
    doc = packet(dict(SPELL, effects=[MAKE]), tokens=[{'definition': 'spirit', 'token': token}])
    source = card('Maker', 'Sorcery', f'Create two 1/1 Spirit creature tokens with "{text}"')
    watcher = card('Observer', 'Enchantment', 'Whenever a creature enters, draw a card.')
    listener = packet(_draw(trigger('creature-enters-battlefield', actor='either')))
    result = graph((source, doc), (watcher, listener))
    assert result.incomplete == (0,)
    assert len(result.tokens) == 1
    assert sorted((p.source.position, p.target.position) for p in result.paths) == [(0, 0), (0, 1)]
    assert [a.trigger.event for a in result.abilities if a.holder and a.trigger] == ['creature-enters-battlefield']
