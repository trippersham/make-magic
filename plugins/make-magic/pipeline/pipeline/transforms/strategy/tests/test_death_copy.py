"""The original, damage recipient and dying creature must be one occurrence."""

import pytest

from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.conditional_edges import compile_graph
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACT,
    CREATURE,
    DRAW,
    MAKE,
    RESULT,
    SPIRIT,
    TOKEN,
    TRIGGER,
    card,
    packet,
    ref,
    trigger,
    watcher,
)
from pipeline.transforms.strategy.tests.test_trigger_links import record
from pipeline.transforms.strategy.token_derivation import Death
from pipeline.transforms.strategy.token_rules import Cost

PRICE = Cost(mana='{2}', tap=True, sacrifice_self=True)
LINE = '{2}, {T}, Sacrifice this token: You gain 3 life'
FACTS = {'victim': 1, 'damaged': 1, 'dealer': 2, 'dealer_controller': 'you', 'this_turn': True, 'actor': 'you'}


pytestmark = pytest.mark.usefixtures('use_direct_builder')


@pytest.fixture
def use_direct_builder(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def declaration(subtype, artifact):
    line = LINE if artifact == 'Food' else '{2}, Sacrifice this token: Draw a card'
    clause = f'another creature dealt damage this turn by a {subtype} you controlled'
    text = (
        f"Whenever {clause} dies, create a token that's a copy of that creature, "
        f'except it\'s a {artifact} artifact with "{line}," and it loses all other card types.'
    )
    guard = {
        'slot': 'dealer',
        'fragment': f't:{subtype.lower()}',
        'snapshot': 'objects',
        'condition': 'event.damaged == event.object && event.this_turn && event.dealer_controller == "you"',
    }
    death = trigger('permanent-dies', subject='other', actor='either', fragment='t:creature', guards=[guard])
    hit = {
        'event': 'damage-dealt',
        'subject': 'other',
        'actor': 'either',
        'fragment': '',
        'origin': None,
        'token': None,
    }
    prior = {'endpoint': hit, 'window': 'this-turn', 'clause': clause}
    make = dict(MAKE, subject=dict(TOKEN, controller='you'), definition='meal', quantity=1, optional=False)
    copy = dict(
        RESULT, event='creature-copied', original=ref('trigger'), copy=ref('group'), conditions=[text], optional=False
    )
    action = dict(
        TRIGGER, moves_library=False, triggers=[death], requires=[prior], conditions=[clause], effects=[make, copy]
    )
    player = {'kind': 'player', 'player': 'you', 'guards': []}
    gain = dict(RESULT, event='lifegain', quantity=3, subject=player, optional=False)
    use = dict(ACT, cost=PRICE.model_dump(), effects=[gain])
    if artifact == 'Clue':
        use = dict(
            ACT,
            cost=Cost(mana='{2}', sacrifice_self=True).model_dump(),
            moves_library=True,
            effects=[dict(DRAW, optional=False)],
        )
    token = dict(
        SPIRIT,
        type_line=f'Artifact — {artifact}',
        power=None,
        toughness=None,
        colors=None,
        lines=[line],
        abilities=[use],
    )
    return text, action, token


def build(facts=None, *, subtype='Spider', artifact='Food', edit=None):
    text, action, token = declaration(subtype, artifact)
    if edit:
        edit(action, token)
    owner = card('Source', f'Creature — {subtype}', text)
    offer = card('Twin', 'Creature — Cat', 'Sacrifice this creature: Draw a card.', colors=['G'])

    sacrifice = dict(ACT, cost=Cost(sacrifice_self=True).model_dump(), effects=[DRAW])
    ping = dict(RESULT, event='damage-dealt', source=ref('self'), recipient=ref('body'), amount=1)
    damage = packet(dict(ACT, cost=Cost(tap=True).model_dump(), targets=[CREATURE], effects=[ping]))
    pairs = [
        (owner, packet(action, tokens=[{'definition': 'meal', 'token': token}])),
        (offer, packet(sacrifice)),
        (card('Dealer', f'Creature — {subtype}', '{T}: Dealer deals 1 damage to target creature.'), damage),
        (offer, packet(sacrifice)),
        (card('Wrong', 'Creature — Cat', '{T}: Wrong deals 1 damage to target creature.'), damage),
        watcher('lifegain', subject='player'),
        (card('Impostor', f'Kindred Enchantment — {subtype}'), packet()),
        (card('Second', f'Creature — {subtype}', '{T}: Second deals 1 damage to target creature.'), damage),
    ]
    return compile_graph(
        [c for c, _ in pairs],
        {c['oracle_id']: record(c, doc) for c, doc in pairs},
        set(load_assets().events),
        death=Death(**facts) if facts else None,
    )


@pytest.mark.parametrize('subtype', ['Spider', 'Wizard'])
def test_copy_keeps_one_original_and_only_the_verified_activation(subtype):
    graph = build(FACTS, subtype=subtype)
    assert not graph.gaps
    (token,) = graph.tokens
    assert token.original == 1 and token.colors == ('G',)
    assert token.type_line == 'Artifact — Food' and token.actor == 'you'
    assert token.life and token.life.cost == PRICE and token.life.gain == 3
    (maker,) = [e for e in graph.abilities if e.key == token.maker]
    (copied,) = [e for e in graph.abilities if e.output and e.output.event == 'creature-copied']
    assert copied.created_by == maker.key and copied.declaration is maker.declaration
    assert graph.dependency_roles(copied)['after'] == (maker,)
    assert copied.result_index == 1 and maker.result_index == 0
    assert maker.trigger and maker.trigger.event == 'permanent-dies'
    assert maker.requires[0].window == 'this-turn'
    walk = graph.traverse()
    deaths = [p for p in walk.paths if p.target.key == maker.key]
    assert [p.position for p in deaths] == [1]
    (support,) = [s for s in walk.requirements if s.target.key == maker.key]
    assert [(p.position, p.linked.object_id) for p in support.witnesses if p.linked] == [(1, '2')]
    uses = [e for e in graph.abilities if e.holder == maker.key and e.output]
    assert {e.output.event for e in uses if e.output} == {'became-tapped', 'permanent-sacrificed', 'lifegain'}
    assert all(e.cost == PRICE and e.payment_id == (maker.key, 1) for e in uses)
    (gain,) = [p.source for p in walk.paths if p.event == 'lifegain']
    assert gain.holder == maker.key and gain.quantity == 3


@pytest.mark.parametrize(
    'change',
    [
        {'victim': 0, 'damaged': 0},
        {'damaged': 3},
        {'this_turn': False},
        {'dealer': 4},
        {'dealer': 6},
        {'dealer_controller': 'opponent'},
    ],
)
def test_no_other_hit_can_rescue_a_contradicted_death(change):
    graph = build(FACTS | change)
    assert not graph.gaps and not graph.tokens
    assert not any(e.output and e.output.event == 'creature-copied' for e in graph.abilities)
    walk = graph.traverse()
    assert not any(p.event in ('lifegain', 'permanent-dies') for p in walk.paths)
    assert not any(s.witnesses for s in walk.requirements)


def test_control_at_damage_is_independent_of_victim_control_and_holder_identity():
    graph = build(FACTS | {'actor': 'opponent', 'dealer': 0})
    assert graph.tokens[0].original == 1
    assert not any(s.witnesses for s in graph.traverse().requirements)
    assert not any(p.event == 'permanent-dies' for p in graph.traverse().paths)
    unknown = build({'victim': 1})
    assert unknown.tokens[0].original is None
    assert not any(p.event == 'permanent-dies' for p in unknown.traverse().paths)


@pytest.mark.parametrize(
    'edit',
    [
        lambda a, t: a.update(requires=[]),
        lambda a, t: a['requires'][0]['endpoint'].update(subject='any'),
        lambda a, t: a['triggers'][0]['match']['guards'][0].update(
            condition='event.damaged == event.object && !event.this_turn && event.dealer_controller == "you"'
        ),
        lambda a, t: a['triggers'][0]['match']['guards'][0].update(
            condition='event.damaged == event.object && event.this_turn && event.dealer_controller == "opponent"'
        ),
        lambda a, t: t.update(lines=[LINE.replace('3', '4')]),
        lambda a, t: t['abilities'][0]['cost'].update(tap=False),
        lambda a, t: t.update(type_line='Artifact — Clue'),
        lambda a, t: t.update(colors=[]),
        lambda a, t: a['triggers'][0]['match'].update(subject='any'),
        lambda a, t: a['triggers'][0]['match']['guards'][0].update(fragment='t:cat'),
        lambda a, t: a['triggers'][0]['match']['guards'][0].update(
            condition='event.damaged == event.object && event.this_turn'
        ),
        lambda a, t: a['effects'][1].update(original=ref('self')),
        lambda a, t: a['effects'][1].update(copy=ref('other')),
        lambda a, t: a['effects'].pop(),
        lambda a, t: a['effects'][0]['subject'].update(controller='opponent'),
        lambda a, t: t.update(type_line='Artifact Creature — Food'),
        lambda a, t: t['abilities'][0]['effects'][0].update(quantity=4),
    ],
)
def test_contradictory_declaration_never_becomes_a_plain_token(edit):
    graph = build(FACTS, edit=edit)
    assert 0 in graph.incomplete
    assert not graph.tokens


def test_different_exception_retains_its_own_payment_and_effect():
    def cite_exception(action, token):
        action['effects'][1]['conditions'] = [f'with "{token["lines"][0]},"']

    graph = build(FACTS, subtype='Warrior', artifact='Clue', edit=cite_exception)
    assert not graph.gaps
    (token,) = graph.tokens
    assert token.type_line == 'Artifact — Clue' and token.original == 1 and token.life is None
    uses = [e for e in graph.abilities if e.holder == token.maker and e.output]
    assert [e.output.event for e in uses if e.output] == ['permanent-sacrificed', 'draw-a-card']
    assert all(e.cost == Cost(mana='{2}', sacrifice_self=True) and e.payment_id == (token.maker, 1) for e in uses)
    assert [p.position for p in graph.traverse().paths if p.target.key == token.maker] == [1]
