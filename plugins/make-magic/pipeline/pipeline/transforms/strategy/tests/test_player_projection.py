"""A player group can receive a benefit independently of the action's controller."""

import pytest

from pipeline.transforms.strategy.ability_compiler import compile_abilities
from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.participant_assignments import CandidatePool, Member
from pipeline.transforms.strategy.tests.test_ability_bindings import SOURCE
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    DRAW,
    MAKE,
    TOKEN,
    TRIGGER,
    card,
    packet,
    ref,
    trigger,
    watcher,
)
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named

ATTACK = 'Whenever enchanted player is attacked'
REWARD = 'Each opponent attacking that player does the same.'
PLAYER = {'kind': 'player', 'player': 'opponent', 'guards': []}
DESTINATION = dict(
    SOURCE,
    slot='object',
    fragment='',
    bind=[
        {'fact': 'attack_target_kind', 'op': 'eq', 'value': 'player'},
        {'fact': 'attached_to', 'op': 'eq', 'value': '$attack_target'},
    ],
)
MEMBERSHIP = dict(
    DESTINATION,
    snapshot='resolution',
    bind=[{'fact': 'attack_target', 'op': 'eq', 'value': '$trigger_destination'}],
)


@pytest.fixture(params=['reader', 'direct'], autouse=True)
def builder(monkeypatch, request):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', request.param)
    return request.param


def rewards(event, *, link=None, **selection):
    """Keep the player reference on the printed result, apart from the token's own filters."""
    group = named('others', eligible=PLAYER, count={'kind': 'each'}) | selection
    link = link or ref(group['id'])
    token = event == 'token-created'
    if token:
        command = 'create a Gold token'
        own = dict(
            MAKE, subject=dict(TOKEN, controller='you'), rule='gold', definition=None, quantity=1, result_id=None
        )
        other = dict(own, subject=dict(TOKEN, controller=link))
    else:
        command = 'you draw a card'
        own = dict(DRAW, subject=dict(PLAYER, player='you'))
        other = dict(own, subject=link)
    source = card('Reward', 'Enchantment — Aura Curse', f'{ATTACK}, {command}. {REWARD}')
    action = dict(
        TRIGGER,
        triggers=[trigger('creature-attacks', actor='either', guards=[DESTINATION])],
        conditions=[ATTACK],
        moves_library=not token,
        targets=[group],
        effects=[own, dict(other, conditions=[REWARD])],
    )
    return source, packet(action)


@pytest.mark.parametrize('event', ['token-created', 'draw-a-card'])
def test_each_player_keeps_their_own_reward_and_source(event):
    source, doc = rewards(event, id='beneficiaries')
    graph = deck((source, doc), watcher(event, actor='either', subject='player' if event == 'draw-a-card' else 'any'))
    assert not graph.gaps
    own, others = graph.select(Selector(0, event))
    assert own.key != others.key and own.action_id == others.action_id and own.source_id == others.source_id
    assert (
        own.trigger == others.trigger
        and own.trigger
        and own.trigger.guards[0].bind == {'attack_target_kind': 'player', 'attached_to': '$attack_target'}
    )
    assert own.conditions == (ATTACK,) and others.conditions == (ATTACK, REWARD)
    assert not graph.select(Selector(0, 'became-target'))
    for index, edge in enumerate((own, others)):
        assert edge.declaration == doc.abilities[0] and edge.result_index == index
        assert edge.printed_result == doc.abilities[0].effects[index]
        assert edge.targets is False and edge.target_player is None and edge.quantity == 1
        assert edge.output and edge.output.actor == ('you', 'opponent')[index]
        assert not edge.output.guards and not graph.dependencies(edge)
    paths = graph.traverse().paths
    assert {p.source.key for p in paths if p.source.position == 0 and p.target.position == 1} == {own.key, others.key}
    if event == 'token-created':
        assert {(t.maker, t.actor) for t in graph.tokens} == {(own.key, 'you'), (others.key, 'opponent')}
    player = Member('attacking', 'player')
    pool = CandidatePool((player,), complete=True)
    role = 'controller' if event == 'token-created' else 'subject'

    def assigned(identity):
        return graph.participants(
            others,
            {'beneficiaries': (player,)},
            pools={'beneficiaries': pool},
            actor='me',
            uses={(1, role): (identity,)},
        ).possible

    assert assigned('attacking') is True
    assert assigned('me') is False
    assert graph.participants(others, {}, actor='me').possible is None


@pytest.mark.parametrize('event', ['token-created', 'draw-a-card'])
@pytest.mark.parametrize('link', [ref('absent'), ref('others', 'recipient'), ref('others', via='owner')])
def test_invalid_player_ref_cannot_use_the_other_reward(event, link):
    source, doc = rewards(event, link=link)
    raw = compile_abilities(doc, [source['oracle_text']], source_name=source['name'])
    assert raw.diagnostics
    (own,) = raw.compile().branches
    assert own.output and own.output.actor == 'you'
    assert raw.evidence[own.branch].effect == 0
    graph = deck((source, doc))
    assert graph.gaps and not graph.select(Selector(0, event, actor='opponent'))


@pytest.mark.parametrize('changes', [{'count': {'kind': 'any'}}, {'group_by': 'owner'}, {'targeting': True}])
def test_optional_group_or_target_cannot_supply_each_creator(changes):
    graph = deck(rewards('token-created', **changes))
    assert graph.gaps and not graph.select(Selector(0, 'token-created', actor='opponent'))


@pytest.mark.parametrize('event', ['token-created', 'draw-a-card'])
def test_traversal_without_membership_cannot_certify_the_opponent_reward(event):
    pair = rewards(event, eligible=dict(PLAYER, guards=[MEMBERSHIP]))
    graph = deck(pair, watcher(event, actor='either', subject='player' if event == 'draw-a-card' else 'any'))
    own, other = graph.select(Selector(0, event))
    assert other.declaration == pair[1].abilities[0]
    assert not own.unresolved_actor and other.unresolved_actor
    assert other.output and not other.output.guards
    assert graph.participants(other, {}, actor='me').possible is None
    traversal = graph.traverse()
    assert [p.source for p in traversal.paths if p.source.position == 0 and p.target.position == 1] == [own]
    assert [p.source for p in traversal.unresolved if p.target.position == 1] == [other]


def test_guarded_creation_cannot_supply_the_tokens_own_activation():
    pair = rewards('token-created', eligible=dict(PLAYER, guards=[MEMBERSHIP]))
    graph = deck(pair, watcher('mana-produced', actor='either'))
    own, other = graph.select(Selector(0, 'token-created'))
    assert {token.maker for token in graph.tokens} == {own.key, other.key}
    assert [p.source.holder for p in graph.traverse().paths if p.target.position == 1] == [own.key]


def test_token_filter_is_independent_of_controller_membership():
    source, doc = rewards('token-created', eligible=dict(PLAYER, guards=[MEMBERSHIP]))
    token_guard = dict(DESTINATION, bind=[{'fact': 'token', 'op': 'eq', 'value': True}])
    action = doc.abilities[0].model_dump(by_alias=True)
    action['effects'][1]['subject']['guards'] = [token_guard]
    graph = deck((source, packet(action)))
    own, other = graph.select(Selector(0, 'token-created'))
    assert own.output and not own.output.guards
    assert other.output and [g.bind for g in other.output.guards] == [{'token': True}]
    assert other.unresolved_actor


def test_token_modifier_cannot_treat_an_unbound_opponent_as_an_established_creator(builder):
    from pipeline.transforms.strategy.event_evidence import Observation
    from pipeline.transforms.strategy.tests.test_ability_compiler import ACTION, RESULT

    line = 'If one or more tokens would be created, twice that many of those tokens are created instead.'
    change = {
        'kind': 'multiply-tokens',
        'match': trigger('token-created', actor='either')['match'],
        'factor': 2,
        'clause': line,
    }
    static = packet(dict(ACTION, kind='static', modifies=None, effects=[dict(RESULT, replace=change)]))
    group = rewards('token-created', eligible=dict(PLAYER, guards=[MEMBERSHIP]))
    graph = deck(group, (card('Scale', 'Enchantment', line), static))
    own, other = graph.select(Selector(0, 'token-created'))
    pending = Observation('token-created', {'object': 'x', 'token': True, 'actor': 'opponent'}, {})
    if builder == 'reader':
        # The archived reader withholds replacement instructions entirely.
        assert not graph.modifiers and graph.gaps
        return
    assert graph.matches_replacement(graph.modifiers[0], other, pending) is None
    assert graph.modified_creation(other, pending, graph.modifiers) is None
    pending = Observation('token-created', {'object': 'y', 'token': True, 'actor': 'you'}, {})
    doubled = graph.modified_creation(own, pending, graph.modifiers)
    assert doubled and doubled.result.quantity == 2
