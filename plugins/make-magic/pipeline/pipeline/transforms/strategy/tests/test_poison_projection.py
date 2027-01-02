"""A poison counter can supply the player's poison state without proving a loss."""

from dataclasses import replace

import pytest

from pipeline.transforms.strategy.graph_observation import Selector, observe
from pipeline.transforms.strategy.named_counters import placement_alias
from pipeline.transforms.strategy.tests.test_ability_compiler import DRAW, RESULT, SPELL, card, packet, ref, watcher
from pipeline.transforms.strategy.tests.test_direct_graph import disable_reader
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_named_counters import guard, heard, placement, snapshot

OPPONENT = {'kind': 'player', 'player': 'opponent', 'guards': []}
POISON = dict(placement('poison'), subject=OPPONENT, line=1, quantity=1)


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    disable_reader(monkeypatch)


def spell(*effects):
    """Keep the printed lines and independent draw fixed when removing placement evidence."""
    source = card('Source', 'Instant', 'Each opponent gets a poison counter.\nDraw a card.')
    action = dict(SPELL, moves_library=True, effects=[*effects, dict(DRAW, line=2)])
    return deck((source, packet(action)), watcher('poisoned', subject='player', actor='either'))


def test_poison_is_a_consequence_on_the_same_placement():
    graph = spell(POISON)
    assert not graph.gaps
    (source,) = graph.select(Selector(0, 'counter-placed', line=1))
    assert source.counter_kind == 'poison' and source.quantity == 1
    assert source.output and source.output.guards
    ((owner, port),) = graph.secondary
    assert owner is source
    assert port == source.output.model_copy(update={'event': 'poisoned'})
    assert (port.actor, port.subject) == ('opponent', 'player')
    assert not any(p.event == 'game-end' for _, p in graph.supplies)


def test_cached_kind_alone_cannot_authorize_a_secondary_port():
    (source,) = spell(POISON).select(Selector(0, 'counter-placed'))
    assert placement_alias(replace(source, declaration=None)) is None
    assert placement_alias(replace(source, unresolved_actor=True)) is None
    assert placement_alias(replace(source, from_results=('missing',))) is None


def test_poison_listener_requires_the_same_player_and_kind():
    graph = spell(POISON)
    source = Selector(0, 'poisoned', line=1)
    listener = Selector(1, 'draw-a-card', trigger='poisoned')
    hit = observe(graph, source, listener, participant='opponent')
    assert hit.status == 'supported'
    (path,) = hit.witnesses
    assert path.source is graph.select(Selector(0, 'counter-placed'))[0]
    assert observe(graph, source, listener, participant='you').status == 'incompatible'
    conflict = spell(dict(POISON, guards=[guard('event.counter_kind == "rad"')]))
    assert observe(conflict, source, listener, participant='opponent').status == 'incompatible'


@pytest.mark.parametrize(
    'effects',
    [
        [],
        [dict(POISON, counter_kind=None)],
        [dict(POISON, counter_kind=None, guards=[guard('event.counter_kind == "poison"')])],
    ],
)
def test_text_and_guards_cannot_replace_a_missing_placement_or_kind(effects):
    graph = spell(*effects)
    assert graph.select(Selector(0, 'draw-a-card', line=2))
    assert bool(graph.select(Selector(0, 'counter-placed'))) == bool(effects)
    assert not any(p.event == 'poisoned' for _, p in graph.supplies)
    assert not heard(graph)
    assert graph.incomplete == (() if effects else (0,))


@pytest.mark.parametrize(
    ('text', 'effect'),
    [
        ('Put a poison counter on this spell.', dict(POISON, subject=ref('self'))),
        ('Each opponent gets a poison counter.', dict(POISON, counter_kind='poisoned')),
        ('Each opponent gets a poison counter.', dict(RESULT, event='poisoned', subject=OPPONENT)),
    ],
)
def test_object_placement_and_state_declarations_do_not_expand(text, effect):
    graph = deck((card('Source', 'Sorcery', text), packet(dict(SPELL, effects=[effect]))))
    assert not graph.gaps
    assert [p.event for a, p in graph.supplies if a.line] == [effect['event']]


def test_poison_removal_cannot_supply_a_placement_or_state():
    source = card('Source', 'Sorcery', 'Remove a poison counter from each opponent.')
    removal = dict(POISON, event='counter-removed')
    graph = deck((source, packet(dict(SPELL, effects=[removal]))))
    assert graph.gaps or graph.select(Selector(0, 'counter-removed'))
    assert not any(p.event in ('counter-placed', 'poisoned') for _, p in graph.supplies)


def test_triggered_poison_needs_a_specific_player_side():
    result = placement('poison')
    generic = [('counter-placed', 'counter-placed'), ('counter-placed', 'poison')]
    for side in ('you', 'opponent'):
        graph = snapshot(result, recipient=side)
        assert sorted(heard(graph)) == [*generic, ('poisoned', 'poisoned')]
    assert sorted(heard(snapshot(result, recipient='either'))) == generic
