"""An entry can succeed even if the selected permanent cannot attack (CR 506.3 and 508.4)."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.card_extraction import materialize_card_edges
from pipeline.transforms.strategy.graph_observation import Selector, check_absence, compile_graph, observe
from pipeline.transforms.strategy.participant_assignments import Member
from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, card, live_reply, packet, ref, watcher
from pipeline.transforms.strategy.tests.test_combat_entry import entry, placement, scout
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_wc_validation import Replies

CREATURE = 'creature-enters-battlefield'
ARTIFACT = 'artifact-enters'
LAND = 'land-enters-battlefield'
PERMANENT = 'permanent-enters-battlefield'


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def placement_of(event):
    """Let the effect choose any permanent so the selection cannot prove its entry type."""
    source = scout()
    source['oracle_text'] = source['oracle_text'].replace('a Demon creature', 'a permanent')
    action = placement()
    action['targets'][0]['eligible']['fragment'] = 't:permanent'
    effect = action['effects'][0]
    effect['conditions'] = [effect['conditions'][0].replace('a Demon creature', 'a permanent')]
    effect['event'] = event
    return source, action


def witnesses(graph, event):
    assert not graph.gaps, graph.gaps
    (edge,) = graph.select(Selector(0, event))
    assert edge.tapped and edge.optional
    declaration = check_absence(graph, Selector(0, 'creature-attacks', line=1), required=(Selector(0, event, line=1),))
    assert declaration.status == 'absence'
    body = graph.cards[1]
    member = Member('1', 'object', 1, owner='you', zone='hand', token=False, resolution=body)
    observed = replace(entry(), event=event, objects={'1': body}, resolution={'1': body})
    return edge, member, observed


@pytest.mark.parametrize(
    'event,line,enters,attacks',
    [
        (CREATURE, 'Artifact Creature', True, True),
        (CREATURE, 'Land Creature', True, True),
        (CREATURE, 'Artifact', False, False),
        (CREATURE, 'Battle Creature', True, False),
        (ARTIFACT, 'Artifact Creature', True, True),
        (ARTIFACT, 'Artifact', True, False),
        (ARTIFACT, 'Land Creature', False, False),
        (LAND, 'Land Creature', True, True),
        (LAND, 'Land', True, False),
        (LAND, 'Artifact Creature', False, False),
        (PERMANENT, 'Creature', True, True),
        (PERMANENT, 'Enchantment', True, False),
        (PERMANENT, 'Battle Creature', True, False),
    ],
)
def test_entry_and_attack_require_separate_types(event, line, enters, attacks):
    source, action = placement_of(event)
    graph = deck((source, packet(action)), (card('Entrant', line), packet()))
    edge, member, observed = witnesses(graph, event)
    for supplied in (None, observed):
        result = graph.attacking_entry(edge, member, entry=supplied)
        assert (result.enters, result.attacking) == (enters, attacks)


@pytest.mark.parametrize(
    'event,line,listener',
    [
        (ARTIFACT, 'Artifact Creature', PERMANENT),
        (LAND, 'Land Creature', PERMANENT),
        (PERMANENT, 'Artifact Creature', ARTIFACT),
        (PERMANENT, 'Artifact Creature', CREATURE),
    ],
)
def test_entry_reaches_each_matching_listener_once(event, line, listener):
    source, action = placement_of(event)
    action['targets'][0]['eligible'].update(snapshot='objects', guards=[])
    graph = deck((source, packet(action)), (card('Entrant', line), packet()), watcher(listener))
    edge, member, _ = witnesses(graph, event)
    result = observe(graph, Selector(0, event), Selector(2, 'draw-a-card', trigger=listener), participant=1)
    (path,) = result.witnesses
    assert path.source is edge and path.event == listener
    assert graph.attacking_entry(edge, member).attacking is True


@pytest.mark.parametrize(
    'event,line',
    [(CREATURE, 'Creature'), (ARTIFACT, 'Artifact Creature'), (LAND, 'Land Creature'), (PERMANENT, 'Creature')],
)
def test_cold_and_warm_entry_keep_the_original_defender(tmp_path, event, line):
    source, action = placement_of(event)
    cards = [source, card('Entrant', line)]
    backend = Replies(live_reply(packet(action)))
    for _ in range(2):
        records = materialize_card_edges(cards, backend=backend, model_id='offline', store_dir=tmp_path)
        graph = compile_graph(cards, records, set(load_assets().events))
        edge, member, observed = witnesses(graph, event)
        assert graph.attacking_entry(edge, member).attacking is True
        assert graph.attacking_entry(edge, replace(member, resolution=None)).attacking is None
        for changes, expected in [
            ({}, True),
            ({'declared': True}, False),
            ({'attack_target': 'p3'}, False),
            ({'attack_target': None}, None),
            ({'defender_present': False}, False),
            ({}, True),
        ]:
            candidate = replace(observed, facts=observed.facts | changes)
            result = graph.attacking_entry(edge, member, entry=candidate)
            assert result.enters is True and result.attacking is expected
            assert (result.attacker, result.defender, result.combat) == ('1', 'p2', 'combat-a')


def test_entry_uses_only_the_entrants_current_characteristics():
    source, action = placement_of(ARTIFACT)
    action['targets'][0]['eligible']['snapshot'] = 'objects'
    graph = deck((source, packet(action)), (card('Entrant', 'Artifact Creature'), packet()))
    edge, member, observed = witnesses(graph, ARTIFACT)
    for line, enters, attacks in [
        ('Artifact Creature', True, True),
        ('Artifact', True, False),
        ('Land Creature', False, False),
        (None, None, None),
        ('Artifact Creature', True, True),
    ]:
        current = {'2': graph.cards[1]}
        if line:
            current['1'] = {'type_line': line}
        candidate = replace(observed, resolution=current)
        result = graph.attacking_entry(edge, member, entry=candidate)
        assert (result.enters, result.attacking) == (enters, attacks)
        if line:
            symbolic = graph.attacking_entry(edge, replace(member, resolution=current['1']))
            assert (symbolic.enters, symbolic.attacking) == (enters, attacks)


def test_entry_under_another_players_control_does_not_attack():
    source, action = placement_of(CREATURE)
    action['targets'][0]['eligible']['guards'] = []
    action['effects'][0]['guards'] = []
    graph = deck((source, packet(action)), (card('Entrant', 'Creature'), packet()))
    edge, member, observed = witnesses(graph, CREATURE)
    for actor, controller, expected in [
        ('you', 'you', True),
        ('opponent', 'opponent', False),
        ('you', 'opponent', False),
        ('opponent', 'you', False),
        (None, None, None),
        ('you', 'you', True),
    ]:
        candidate = replace(observed, facts=dict(observed.facts, actor=actor, object_controller=controller))
        result = graph.attacking_entry(edge, member, entry=candidate)
        assert result.enters is True and result.attacking is expected


@pytest.mark.parametrize('bad', [{'subject': ref('self')}, {'attacking': ref('trigger', 'subject')}])
def test_invalid_entry_preserves_the_independent_draw(bad):
    source, action = placement_of(LAND)
    source['oracle_text'] += ' Draw a card.'
    action['effects'][0].update(bad)
    action['effects'].append(DRAW)
    graph = deck((source, packet(action)))
    assert graph.gaps and not graph.select(Selector(0, LAND))
    (draw,) = graph.select(Selector(0, 'draw-a-card'))
    assert draw.quantity == 1
