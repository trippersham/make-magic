"""A created token and the permanent that determines its controller have distinct identities."""

import pytest

from pipeline.transforms.strategy import ability_events as ev
from pipeline.transforms.strategy import ability_participants as p
from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.card_extraction import materialize_card_edges
from pipeline.transforms.strategy.graph_observation import Selector, compile_graph
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    BASE,
    CREATURE,
    DRAW,
    EMPTY,
    MAKE,
    RESULT,
    SPELL,
    SPIRIT,
    TOKEN,
    TRIGGER,
    card,
    packet,
    ref,
    trigger,
)
from pipeline.transforms.strategy.tests.test_ability_contract import accepted, rejected
from pipeline.transforms.strategy.tests.test_controller_results import Saved

CREATOR = ref('target_1', via='controller-before-move')
STONE = dict(MAKE, result_id=None, rule='powerstone', definition=None, quantity=1, tapped=True)
ROUTES = ('spell-cast', 'creature-attacks')
ARTIFACT = 'artifact-enters'
ENTER = 'creature-enters-battlefield'
LEVELER = card(
    'Cityscape Leveler',
    'Artifact Creature — Construct',
    'Trample\nWhen you cast this spell and whenever this creature attacks, destroy up to one target nonland permanent. '
    'Its controller creates a tapped Powerstone token.\nUnearth {8}',
)


def removal(side='either'):
    restriction = {'you': ' you control', 'opponent': ' an opponent controls', 'either': ''}[side]
    return card(
        'Exchange',
        'Instant',
        f'Exile target nontoken creature{restriction}. Its controller creates a 1/1 colorless Spirit creature token.',
    )


def leveler(controller):
    from pipeline.transforms.strategy.tests.test_ability_compiler import OBJ
    from pipeline.transforms.strategy.tests.test_scoped_participant_declarations import named

    slot = named(
        'target_1',
        targeting=True,
        count={'kind': 'up-to', 'amount': 1},
        eligible=dict(OBJ, zone='battlefield', controller='either', fragment='-t:land'),
    )
    ability = dict(
        TRIGGER,
        line=2,
        moves_library=False,
        targets=[slot],
        triggers=[trigger(event, subject='self') for event in ROUTES],
        effects=[
            dict(RESULT, line=2, event='permanent-destroyed', subject=ref('target_1')),
            dict(STONE, line=2, subject=dict(TOKEN, controller=controller)),
        ],
    )
    return dict(EMPTY, abilities=[ability], ignored=[1], unsupported=[{'line': 3, 'reason': 'Unearth'}])


def test_token_controller_round_trips_in_the_closed_author_contract():
    doc = accepted(leveler(CREATOR))
    creation = doc.abilities[0].effects[1]
    assert isinstance(creation, ev.TokenResult)
    assert isinstance(creation.subject, p.LinkedToken)
    assert creation.subject.controller == p.Ref.model_validate(CREATOR)


@pytest.mark.parametrize('controller', [None, 'you', 'opponent', 'either'])
def test_plain_token_controller_keeps_its_wire_shape(controller):
    creation = accepted(leveler(controller)).abilities[0].effects[1]
    assert isinstance(creation, ev.TokenResult)
    assert isinstance(creation.subject, p.Object)
    assert creation.subject.controller == controller


def test_reference_to_the_subject_stays_distinct_from_its_controller():
    doc = leveler('you')
    doc['abilities'][0]['effects'][1]['subject'] = ref('target_1')
    creation = accepted(doc).abilities[0].effects[1]
    assert isinstance(creation, ev.TokenResult)
    assert isinstance(creation.subject, p.Ref)


def test_controller_link_is_local_to_token_creation():
    for broken in ({'from': 'target_1', 'via': 'controller-before-move'}, dict(CREATOR, via='creator'), 'target_1'):
        rejected(leveler(broken))
    doc = leveler('you')
    doc['abilities'][0]['effects'][0]['subject'] = dict(TOKEN, controller=CREATOR)
    rejected(doc)


def exchange(side='either', supplier='body'):
    slot = dict(CREATURE, token=False, controller=side)
    subject = dict(TOKEN, controller=ref(supplier, via='controller-before-move'))
    effects = [
        dict(RESULT, event='card-exiled', subject=ref('body')),
        dict(MAKE, subject=subject, quantity=1, result_id=None),
    ]
    return packet(
        dict(SPELL, targets=[slot], effects=effects, moves_library=False),
        tokens=[{'definition': 'spirit', 'token': SPIRIT}],
    )


def listener(event, actor):
    noun = 'an artifact' if event == ARTIFACT else 'a creature'
    side = 'your control' if actor == 'you' else "an opponent's control"
    text = f'Whenever {noun} token enters under {side}, draw a card.'
    source = card(f'{actor} {event}', 'Land', text)
    return source, packet(dict(TRIGGER, triggers=[trigger(event, actor=actor, token=True)], effects=[DRAW]))


def deck(tmp_path, source, doc, *subjects):
    """Land listeners cannot themselves supply either target selection."""
    pairs = [(source, doc), *(listener(event, actor) for event in (ARTIFACT, ENTER) for actor in ('you', 'opponent'))]
    for obj in subjects:
        text = obj['oracle_text']
        rule = {'name': text.lower(), 'clause': text, 'value': None, 'mana': None, 'land_type': None}
        pairs.append((obj, packet(keywords=[dict(BASE, keyword=rule)]) if text else packet()))
    cards = [c for c, _ in pairs]
    backend = Saved({c['name']: answer for c, answer in pairs})
    records = materialize_card_edges(cards, backend=backend, model_id='saved', store_dir=tmp_path)
    return cards, records, set(load_assets().events)


def entries(snapshot):
    """Observe only projections of creation, excluding the source card's own entry."""
    return [
        path
        for path in snapshot.traverse().paths
        if path.source.position == 0 and path.producer.event == 'token-created' and path.event in (ARTIFACT, ENTER)
    ]


def test_plain_creation_does_not_inherit_an_unrelated_targets_controller(tmp_path):
    source = card('Forge', 'Sorcery', 'Exile target creature an opponent controls. Create a tapped Powerstone token.')
    exile = dict(RESULT, event='card-exiled', subject=ref('body'))
    make = dict(STONE, subject=dict(TOKEN, controller='you'))
    doc = packet(dict(SPELL, targets=[dict(CREATURE, controller='opponent')], effects=[exile, make]))
    snapshot = compile_graph(*deck(tmp_path, source, doc, card('Body', 'Creature')))
    assert snapshot.select(Selector(0, 'card-exiled'))
    (entry,) = entries(snapshot)
    assert (entry.event, entry.listener.actor, entry.prior_object) == (ARTIFACT, 'you', None)


def test_both_triggers_create_tapped_powerstones_for_the_selected_controller(tmp_path):
    guarded = card('Guarded', 'Artifact', 'Hexproof')
    rock = card('Rock', 'Artifact')
    snapshot = compile_graph(*deck(tmp_path, LEVELER, accepted(leveler(CREATOR)), guarded, rock))
    paths = entries(snapshot)
    assert all(path.participant == ('token', path.source.key) and path.event == ARTIFACT for path in paths)
    for route in ROUTES:
        (maker,) = snapshot.select(Selector(0, 'token-created', line=2, trigger=route))
        assert maker.output and maker.output.token_type == 'Artifact — Powerstone'
        assert maker.tapped is True and maker.quantity == 1
        (selection,) = snapshot.select(Selector(0, 'became-target', line=2, trigger=route))
        assert snapshot.dependencies(maker) == (selection,)
        # The source is also a nonland permanent. Check the two other assignments independently.
        assert {
            (path.listener.actor, path.prior_object)
            for path in paths
            if path.source.key == maker.key and path.prior_object != ('printed', 0)
        } == {('you', ('printed', 5)), ('you', ('printed', 6)), ('opponent', ('printed', 6))}


@pytest.mark.parametrize('side', ['you', 'opponent', 'either'])
def test_exile_creates_a_spirit_only_for_an_eligible_creatures_controller(tmp_path, side):
    wrong = card('Rock', 'Artifact')
    protected = card('Hidden', 'Creature', 'Shroud')
    body = card('Body', 'Creature')
    cards, records, events = deck(tmp_path, removal(side), exchange(side), wrong, protected, body)

    def heard(current):
        return {
            (path.event, path.listener.actor, path.prior_object)
            for path in entries(compile_graph(current, records, events))
        }

    expected = {(ENTER, actor, ('printed', 7)) for actor in ('you', 'opponent') if side in ('either', actor)}
    assert heard(cards) == expected
    assert not heard(cards[:-1])
    assert heard(cards) == expected


@pytest.mark.parametrize('supplier', ['missing', 'other'])
def test_unresolved_creator_withholds_only_the_dependent_token(tmp_path, supplier):
    source = removal()
    source['oracle_text'] = 'Tap target artifact. ' + source['oracle_text']
    raw = exchange(supplier=supplier).model_dump(by_alias=True)
    ability = raw['abilities'][0]
    ability['targets'].insert(0, dict(CREATURE, id='other', fragment='t:artifact'))
    ability['effects'].insert(0, dict(RESULT, event='became-tapped', subject=ref('other')))
    from pipeline.transforms.strategy.ability_migration import migrate_targets

    snapshot = compile_graph(
        *deck(tmp_path, source, accepted(migrate_targets(raw)), card('Body', 'Creature'), card('Rock', 'Artifact'))
    )
    assert snapshot.select(Selector(0, 'became-tapped'))
    assert snapshot.select(Selector(0, 'card-exiled'))
    assert snapshot.incomplete == (0,)
    assert not snapshot.select(Selector(0, 'token-created'))
    assert not entries(snapshot)


def test_token_query_preserves_creator_and_selection_independently(tmp_path):
    from pipeline.transforms.strategy.graph_observation import observe

    snap = compile_graph(
        *deck(
            tmp_path,
            LEVELER,
            accepted(leveler(CREATOR)),
            card('Rock', 'Artifact'),
            card('Hidden', 'Artifact', 'Shroud'),
        )
    )
    for route in ROUTES:
        source = Selector(0, 'token-created', trigger=route)
        (maker,) = snap.select(source)
        for target in (5, 6):
            answer = observe(
                snap, source, Selector(1, trigger=ARTIFACT), participant=('token', maker.key), prior_object=target
            )
            answer.verify()
            assert (answer.status == 'supported') == (target == 5)


@pytest.mark.parametrize('builder', ['reader', 'direct'])
@pytest.mark.parametrize('side', ['you', 'opponent', 'either'])
def test_food_activation_follows_the_verified_creator(monkeypatch, builder, side):
    from pipeline.transforms.strategy.tests.test_controller_results import BODY, THEM, YOU
    from pipeline.transforms.strategy.tests.test_controller_results import listener as reward
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', builder)
    action = exchange(side).abilities[0].model_dump(by_alias=True)
    action['effects'][1].update(rule='food', definition=None)
    source = removal(side)
    source['oracle_text'] = source['oracle_text'].replace('1/1 colorless Spirit creature', 'Food')
    graph = deck((source, packet(action)), (BODY, packet()), (YOU, reward('you')), (THEM, reward('opponent')))
    assert not graph.gaps
    (maker,) = graph.select(Selector(0, 'token-created'))
    assert {
        (p.source.holder, p.target.position, p.player_role, p.subject)
        for p in graph.traverse().paths
        if p.event == 'lifegain'
    } == {(maker.key, i, role, role) for i, role in enumerate(('you', 'opponent'), 2) if side in ('either', role)}


@pytest.mark.parametrize('builder', ['reader', 'direct'])
def test_opposing_creators_token_rewards_its_opponent_only_with_a_target_witness(monkeypatch, builder):
    from pipeline.transforms.strategy.tests.test_controller_results import THEM, YOU
    from pipeline.transforms.strategy.tests.test_controller_results import listener as reward
    from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck

    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', builder)
    text = 'When this creature dies, each opponent gains 1 life.'
    gain = dict(RESULT, event='lifegain', quantity=1, subject={'kind': 'player', 'player': 'opponent', 'guards': []})
    dies = dict(TRIGGER, triggers=[trigger('permanent-dies', subject='self')], effects=[gain])
    token = dict(SPIRIT, lines=[text], abilities=[dies])
    action = exchange('opponent').abilities[0].model_dump(by_alias=True)
    action['targets'][0]['fragment'] = 't:creature pow>=2'
    source = card(
        'Reward',
        'Instant',
        'Exile target nontoken creature with power 2 or greater an opponent controls. '
        f'Its controller creates a 1/1 Spirit creature token with "{text}"',
    )
    doc = packet(action, tokens=[{'definition': 'spirit', 'token': token}])

    def rewards(**power):
        body = card('Body', 'Creature', **power)
        graph = deck((source, doc), (body, packet()), (YOU, reward('you')), (THEM, reward('opponent')))
        assert not graph.gaps
        result = graph.traverse()
        return [
            {p.target.position for p in paths if p.event == 'lifegain'} for paths in (result.paths, result.unresolved)
        ]

    assert rewards(power='2') == [{2}, set()]
    assert rewards(power='1') == [set(), set()]
    assert rewards() == [set(), {2}]
