"""A player selection can supply a token's controller without an intervening permanent."""

import pytest

from pipeline.transforms.strategy.ability_events import TokenResult
from pipeline.transforms.strategy.ability_participants import LinkedToken
from pipeline.transforms.strategy.graph_observation import Selector, compile_graph
from pipeline.transforms.strategy.tests.test_ability_compiler import (
    SLOT,
    SPELL,
    TOKEN,
    TRIGGER,
    card,
    packet,
    ref,
    trigger,
)
from pipeline.transforms.strategy.tests.test_linked_token_controller import ARTIFACT, STONE, deck, entries

FOE = dict(SLOT, id='who', kind='player', player='opponent', guards=[])


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')


def example(tmp_path, *, selection=FOE, creator=None, triggered=False, subject='Target opponent'):
    text = f'{subject} creates a tapped Powerstone token.'
    made = dict(STONE, subject=dict(TOKEN, controller=creator or ref('who')))
    action = SPELL
    if triggered:
        text = 'When this creature enters, ' + text.lower()
        action = dict(TRIGGER, triggers=[trigger('creature-enters-battlefield', subject='self')])
    source = card('Gift', 'Creature' if triggered else 'Sorcery', text)
    doc = packet(dict(action, targets=[selection], effects=[made], moves_library=False))
    return compile_graph(*deck(tmp_path, source, doc))


@pytest.mark.parametrize('triggered', [True, False])
def test_player_selection_binds_the_creator_and_keeps_the_original_reference(tmp_path, triggered):
    graph = example(tmp_path, triggered=triggered)
    (edge,) = graph.select(Selector(0, 'token-created'))
    assert edge.output and edge.output.actor == edge.target_player == 'opponent'
    assert isinstance(edge.printed_result, TokenResult) and isinstance(edge.printed_result.subject, LinkedToken)
    (path,) = entries(graph)
    assert (path.event, path.listener.actor) == (ARTIFACT, 'opponent')


@pytest.mark.parametrize(
    'changes',
    [
        {'creator': ref('unknown')},
        {'creator': ref('who', via='controller')},
        {'creator': ref('who', role='recipient')},
        {'selection': dict(FOE, minimum=0)},
        {'selection': dict(FOE, maximum=2)},
        {'selection': dict(FOE, player='you')},
        {'selection': dict(FOE, player='either')},
        {'subject': 'Each opponent'},
        {'subject': 'Target opponent draws a card. You'},
    ],
)
def test_unresolved_creator_never_becomes_a_default_player(tmp_path, changes):
    graph = example(tmp_path, **changes)
    assert graph.gaps and not graph.select(Selector(0, 'token-created'))
    assert not entries(graph)
