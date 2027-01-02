"""Change one feature of a declaration while keeping the relevant object and player fixed."""

import pytest

from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.card_extraction import materialize_card_edges
from pipeline.transforms.strategy.graph_observation import Selector, compile_graph, observe
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    ACT,
    CREATURE,
    DRAW,
    RESULT,
    SPELL,
    TRIGGER,
    Cost,
    card,
    packet,
    ref,
    trigger,
)
from pipeline.transforms.strategy.tests.test_controller_results import BODY, THEM, YOU, Saved, gains, listener


def movement(event='card-exiled', slot='body', **extra):
    return dict(RESULT, event=event, subject=ref(slot), result_id='moved', **extra)


def benefit(slot='body', power='body', **extra):
    return dict(
        RESULT,
        event='lifegain',
        subject=ref(slot, via='controller-before-move'),
        quantity={'from': ref(power), 'property': 'power'},
        **extra,
    )


def snapshot(tmp_path, source, doc):
    cards = [source, YOU, THEM, BODY]
    docs = {source['name']: doc, YOU['name']: listener('you'), THEM['name']: listener('opponent')}
    records = materialize_card_edges(cards, backend=Saved(docs), model_id='saved', store_dir=tmp_path)
    return compile_graph(cards, records, set(load_assets().events))


@pytest.mark.parametrize('event,verb', [('card-exiled', 'Exile'), ('permanent-destroyed', 'Destroy')])
@pytest.mark.parametrize('kind', ['activated', 'triggered', 'spell', 'paragraph', 'sibling'])
def test_controller_projection_is_independent_of_action_and_layout(tmp_path, kind, event, verb):
    header = ''
    sep = ' '
    base = SPELL
    extra = []
    if kind == 'activated':
        header = '{T}: '
        base = dict(ACT, cost=Cost(tap=True).model_dump())
    if kind == 'triggered':
        header = 'Whenever you cast a spell, '
        base = dict(TRIGGER, triggers=[trigger('spell-cast')])
    if kind == 'paragraph':
        sep = '\n'
    if kind == 'sibling':
        extra.append(dict(SPELL, line=2, effects=[DRAW]))
    text = f'{header}{verb} target creature.{sep}Its controller gains life equal to its power.'
    source = card('Alternative', 'Artifact' if header else 'Instant', text + ('\nDraw a card.' if extra else ''))
    move = movement(event)
    reward = benefit('moved', line=2 if kind == 'paragraph' else 1)
    doc = packet(dict(base, targets=[CREATURE], effects=[move, reward]), *extra)
    snap = snapshot(tmp_path, source, doc)
    assert not snap.gaps
    assert gains(snap) == {(1, 'you', ('printed', 3)), (2, 'opponent', ('printed', 3))}
    (selection,) = snap.select(Selector(0, 'became-target'))
    (moved,) = snap.select(Selector(0, event))
    (gain,) = snap.select(Selector(0, 'lifegain'))
    assert gain.declaration is moved.declaration is selection.declaration
    assert gain.action_id == selection.action_id == moved.action_id
    assert snap.dependencies(gain) == (selection,)
    if kind == 'activated':
        assert gain.payment_id == moved.payment_id == selection.payment_id
        assert gain.payment_id and gain.cost and gain.cost.tap
    if kind == 'paragraph':
        assert gain.line == 2 and gain.source_id.line == 1
    if extra:
        assert snap.select(Selector(0, 'draw-a-card', line=2))
    if event == 'permanent-destroyed':
        assert snap.select(Selector(0, 'permanent-dies'))


def test_another_slot_with_the_same_filter_cannot_supply_power(tmp_path):
    source = card(
        'Alternative',
        'Instant',
        'Exile target creature. Tap target creature. Its controller gains life equal to its power.',
    )
    doc = packet(
        dict(
            SPELL,
            targets=[CREATURE, dict(CREATURE, id='second')],
            effects=[
                movement(),
                dict(RESULT, event='became-tapped', subject=ref('second')),
                benefit(power='second'),
            ],
        )
    )
    snap = snapshot(tmp_path, source, doc)
    assert not gains(snap)
    assert snap.incomplete == (0,)
    assert snap.select(Selector(0, 'card-exiled'))
    assert snap.select(Selector(0, 'became-tapped'))


def test_independent_gain_cannot_certify_the_controller_link(tmp_path):
    source = card(
        'Alternative',
        'Instant',
        'Exile target creature. Its controller gains life equal to its power. You gain 2 life.',
    )
    doc = packet(
        dict(
            SPELL,
            targets=[CREATURE],
            effects=[movement(), benefit(power='gone'), dict(RESULT, event='lifegain', quantity=2, subject=ref('you'))],
        )
    )
    snap = snapshot(tmp_path, source, doc)
    query = (snap, Selector(0, 'lifegain'), Selector(1, trigger='lifegain'))
    assert observe(*query, participant='you').status == 'supported'
    assert not observe(*query, participant='you', prior_object=3).witnesses


@pytest.mark.parametrize('side', ['you', 'opponent'])
@pytest.mark.parametrize('opposing', [False, True])
def test_movement_and_reward_use_the_same_controller_perspective(tmp_path, side, opposing):
    from pipeline.transforms.strategy.tests.test_controller_results import spell

    def movement_listener(actor):
        who = 'you control' if actor == 'you' else 'an opponent controls'
        source = card(actor, 'Enchantment', f'Whenever a creature {who} is exiled, draw a card.')
        return source, packet(
            dict(TRIGGER, triggers=[trigger('card-exiled', actor=actor, fragment='t:creature')], effects=[DRAW])
        )

    you, yours = movement_listener('you')
    them, theirs = movement_listener('opponent')
    who = 'you control' if side == 'you' else 'an opponent controls'
    source = card('Return', 'Instant', f'Exile target creature {who}. Its controller gains life equal to its power.')
    cards = [source, YOU, THEM, BODY, you, them]
    docs = [spell(side), listener('you'), listener('opponent'), packet(), yours, theirs]
    backend = Saved({c['name']: doc for c, doc in zip(cards, docs, strict=True)})
    records = materialize_card_edges(cards, backend=backend, model_id='saved', store_dir=tmp_path)
    graph = compile_graph(
        cards, records, set(load_assets().events), opposing_targeters=frozenset({0}) if opposing else frozenset()
    )
    expected = 'opponent' if (side == 'opponent') != opposing else 'you'
    assert {p.listener.actor for p in graph.traverse().paths if p.event == 'card-exiled' and p.position == 3} == {
        expected
    }
    assert {player for _, player, prior in gains(graph) if prior == ('printed', 3)} == {expected}


@pytest.mark.parametrize(
    ('event', 'phrase'),
    [
        ('draw-a-card', 'draws two cards'),
        ('lifegain', 'gains 2 life'),
        ('life-loss-drain', 'loses 2 life'),
        ('mill', 'mills two cards'),
        ('scry', 'scries 2'),
    ],
)
@pytest.mark.parametrize(('role', 'actor'), [('controller', 'opponent'), ('owner', 'you')])
def test_player_result_uses_requested_role_on_the_same_selection(tmp_path, event, phrase, role, actor):
    source = card('Pause', 'Instant', f'Tap target creature an opponent controls. Its {role} {phrase}.')
    tap = dict(RESULT, event='became-tapped', subject=ref('body'))
    result = dict(RESULT, event=event, subject=ref('body', via=role), quantity=2)
    answer = packet(dict(SPELL, targets=[dict(CREATURE, controller='opponent')], effects=[tap, result]))
    docs = {source['name']: answer, BODY['name']: packet()}
    cards = [source, BODY]
    for side in ('you', 'opponent'):
        who = 'you' if side == 'you' else 'an opponent'
        verb, _, quantity = phrase.partition(' ')
        if side == 'you':
            verb = 'scry' if verb == 'scries' else verb.removesuffix('s')
        watcher = card(side, 'Enchantment', f'Whenever {who} {verb} {quantity}, draw a card.')
        docs[side] = packet(dict(TRIGGER, triggers=[trigger(event, subject='player', actor=side)], effects=[DRAW]))
        cards.append(watcher)
    graph = compile_graph(
        cards,
        materialize_card_edges(cards, backend=Saved(docs), model_id='saved', store_dir=tmp_path),
        set(load_assets().events),
    )
    assert not graph.gaps
    assert {
        (p.listener.actor, p.prior_object)
        for p in graph.traverse().paths
        if p.source.position == 0 and p.event == event
    } == {(actor, ('printed', 1))}


def test_damage_recipient_depends_on_the_exact_creature_dealing_the_damage(tmp_path):
    spell_card = card('Recoil', 'Instant', 'Target creature deals 1 damage to its controller.')
    dealer = dict(RESULT, event='damage-dealt', source=ref('body'), recipient=ref('body', via='controller'), amount=1)
    action = packet(dict(SPELL, targets=[CREATURE], effects=[dealer]))
    watch = card('Observer', 'Enchantment', 'Whenever a creature deals damage to you, draw a card.')
    hit = trigger('damage-dealt', subject='player', amount=None)
    listener_doc = packet(dict(TRIGGER, triggers=[dict(hit, role='recipient')], effects=[DRAW]))
    cards = [spell_card, watch, BODY, card('Other', 'Creature')]
    docs = [action, listener_doc, packet(), packet()]
    backend = Saved({c['name']: d for c, d in zip(cards, docs, strict=True)})
    records = materialize_card_edges(cards, backend=backend, model_id='saved', store_dir=tmp_path)
    snap = compile_graph(cards, records, set(load_assets().events))
    assert not snap.gaps
    assert {
        (p.linked.object_id, p.prior_object, p.linked.controller)
        for p in snap.traverse().paths
        if p.event == 'damage-dealt' and p.linked
    } == {('2', ('printed', 2), 'you'), ('3', ('printed', 3), 'you')}


@pytest.mark.parametrize(
    'header', ['{T}: ', 'Whenever a creature dies, ', 'As an additional cost to cast this spell, sacrifice a land. ']
)
def test_continuation_cannot_claim_an_independent_action(tmp_path, header):
    source = card('Paragraph', 'Instant', 'Exile target creature.\n' + header + 'Draw a card.')
    doc = packet(dict(SPELL, targets=[CREATURE], effects=[movement(), dict(DRAW, line=2)]))
    snap = snapshot(tmp_path, source, doc)
    assert not snap.select(Selector(0, 'draw-a-card'))
    # A shared additional cost applies to the entire spell.
    assert bool(snap.select(Selector(0, 'card-exiled'))) == (not header.startswith('As an additional cost'))
    assert 0 in snap.incomplete
