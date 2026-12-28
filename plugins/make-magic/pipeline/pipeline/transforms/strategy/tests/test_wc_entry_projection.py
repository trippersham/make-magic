"""All entry listeners must see the same occurrence and the same entrant."""

import pytest

from pipeline.transforms.strategy.graph_observation import Selector, observe
from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, MAKE, SPELL, SPIRIT, card, packet, watcher
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_attacking_entry import ARTIFACT, CREATURE, LAND, PERMANENT, placement_of


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def placement(event, name='Issuer'):
    source, action = placement_of(event)
    action['targets'][0]['eligible'].update(snapshot='objects', guards=[])
    return dict(source, oracle_id=name, name=name), packet(action)


def listener(event, **conditions):
    source, doc = watcher(event, **conditions)
    return dict(source, oracle_id=event, name=event), doc


@pytest.mark.parametrize(
    'line,events',
    [
        ('Artifact Creature', (ARTIFACT, CREATURE, PERMANENT)),
        ('Land Creature', (LAND, CREATURE, PERMANENT)),
        ('Artifact Land', (ARTIFACT, LAND, PERMANENT)),
        ('Artifact', (ARTIFACT, PERMANENT)),
        ('Enchantment', (PERMANENT,)),
    ],
)
def test_each_placement_and_native_entry_reaches_each_listener_once(line, events):
    listeners = [listener(e) for e in (ARTIFACT, CREATURE, LAND, PERMANENT, 'creature-attacks', 'token-created')]
    # A printed creature can attack independently of how it entered.
    native = (*events, 'creature-attacks') if CREATURE in events else events
    for event in events:
        graph = deck(placement(event), (card('Body', line), packet()), *listeners)
        assert not graph.gaps
        (edge,) = graph.select(Selector(0, event, line=1))
        paths = [p for p in graph.traverse().paths if p.participant == ('printed', 1)]
        assert sorted(p.event for p in paths if p.source is edge) == sorted(events)
        assert sorted((p.producer.event, p.event) for p in paths if p.source.position == 1) == sorted(
            (e, e) for e in native
        )
        assert all(p.producer is edge.output for p in paths if p.source is edge)


@pytest.mark.parametrize(
    'line,status',
    [('Artifact Creature', 'supported'), ('Artifact', 'incompatible'), ('Creature', 'incompatible'), ('', 'unknown')],
)
def test_rival_issuer_and_decoy_entrant_cannot_supply_a_missing_type(line, status):
    graph = deck(
        placement(ARTIFACT),
        placement(CREATURE, 'Rival'),
        (card('Body', line), packet()),
        (card('Decoy', 'Artifact Creature'), packet()),
        listener(CREATURE),
        listener(ARTIFACT),
    )
    assert not graph.gaps
    for issuer, event, target, heard in [(0, ARTIFACT, 4, CREATURE), (1, CREATURE, 5, ARTIFACT)]:
        source = Selector(issuer, event, line=1)
        target_draw = Selector(target, 'draw-a-card', trigger=heard)
        (edge,) = graph.select(source)
        for position, expected in [(3, 'supported'), (2, status), (3, 'supported')]:
            result = observe(graph, source, target_draw, participant=position)
            assert result.status == expected
            (path,) = result.witnesses + result.excluded + result.unresolved
            assert path.source is edge and path.participant == ('printed', position)
            assert path.producer.event == event and path.event == heard


def test_prior_creature_entry_keeps_one_native_and_one_placed_witness():
    clause = 'if a creature entered this turn'
    prior = {
        'window': 'this-turn',
        'clause': clause,
        'endpoint': {
            'event': CREATURE,
            'subject': 'any',
            'actor': 'you',
            'origin': None,
            'token': None,
            'fragment': '',
        },
    }
    draw = dict(DRAW, conditions=[clause], requires=[prior])
    graph = deck(
        placement(ARTIFACT),
        (card('Body', 'Artifact Creature'), packet()),
        (
            card('Reward', 'Sorcery', 'Draw a card if a creature entered this turn.'),
            packet(dict(SPELL, effects=[draw])),
        ),
    )
    assert not graph.gaps
    (support,) = graph.traverse().requirements
    assert sorted((p.source.position, p.producer.event) for p in support.witnesses if p.position == 1) == [
        (0, ARTIFACT),
        (1, CREATURE),
    ]


def test_token_entry_keeps_its_maker_and_excludes_nontoken_listener():
    token = dict(SPIRIT, type_line='Artifact Creature — Spirit')
    doc = packet(dict(SPELL, effects=[MAKE]), tokens=[{'definition': 'spirit', 'token': token}])
    graph = deck(
        (card('Maker', 'Sorcery', 'Create two 1/1 Spirit artifact creature tokens.'), doc),
        (card('Printed', 'Artifact Creature'), packet()),
        listener(ARTIFACT),
        listener(CREATURE),
        listener(PERMANENT, token=False),
        listener('token-created'),
    )
    assert not graph.gaps
    (maker,) = graph.select(Selector(0, 'token-created'))
    paths = [p for p in graph.traverse().paths if p.source is maker]
    assert sorted(p.event for p in paths) == sorted([ARTIFACT, CREATURE, 'token-created'])
    assert all(p.participant == ('token', maker.key) for p in paths)
