"""Trace entry status through instruction admission and the deck's conditional paths."""

import pytest

from pipeline.transforms.strategy.tests.test_conditional_edges import LAND, TAP, TOKEN, card, end
from pipeline.transforms.strategy.tests.test_instructions import Author, action, read

PERMANENT = 'permanent-enters-battlefield'
ARTIFACT = 'artifact-enters'


def tapped_guard(tapped: bool) -> dict[str, str]:
    return {'condition': 'event.tapped' if tapped else '!event.tapped'}


@pytest.mark.parametrize('tapped', [True, False, None])
def test_fetch_uses_the_selected_land_and_its_status_for_both_entry_events(tmp_path, tapped):
    status = '' if tapped is None else ' tapped' if tapped else ' untapped'
    fetch = card(
        'Fetch',
        'Land',
        f'{{T}}, Sacrifice this land: Search for a Plains, put it onto the battlefield{status}, then shuffle.',
    )
    cards = [
        fetch,
        card('Plains', 'Basic Land — Plains'),
        card('Forest', 'Basic Land — Forest'),
        card('Listener', 'Enchantment', 'Whenever a land enters, draw a card.'),
        card('Tapper', 'Enchantment', 'Whenever a permanent becomes tapped, draw a card.'),
    ]
    output = end(LAND, 'deck', 't:plains', origin='library')
    move = action(output, cost={'tap': True, 'sacrifice_self': True})
    if tapped is not None:
        output['guards'] = [tapped_guard(tapped)]
        move['effects'][0]['tapped'] = tapped
    listeners = [
        action(
            end('draw-a-card', 'player'),
            trigger=end(event, 'any', fragment, origin='library', guards=[tapped_guard(state)]),
        )
        for event in (LAND, PERMANENT)
        for state in (True, False)
        for fragment in ('t:plains', 't:forest')
    ]
    tap = action(end('draw-a-card', 'player'), trigger=end(TAP, 'any'))
    graph = read(tmp_path, cards, Author(Fetch=[move], Listener=listeners, Tapper=[tap]))

    paths = [p for p in graph.paths if p.source.position == 0 and p.source.line]
    assert [(p.position, p.subject) for p in paths if p.event == TAP] == [(0, 'Fetch')]
    assert {
        (p.event, p.participant, p.listener.fragment, p.listener.guards[0].requirements['tapped'])
        for p in paths
        if p.event != TAP
    } == ({(e, ('printed', 1), 't:plains', tapped) for e in (LAND, PERMANENT)} if tapped is not None else set())
    assert {
        (p.event, p.participant, p.listener.fragment, p.listener.guards[0].requirements['tapped'])
        for p in graph.unresolved
        if p.source.position == 0 and p.source.line
    } == (
        {(e, ('printed', 1), 't:plains', state) for e in (LAND, PERMANENT) for state in (True, False)}
        if tapped is None
        else set()
    )


@pytest.mark.parametrize('event', [PERMANENT, ARTIFACT, 'recursion-from-graveyard'])
@pytest.mark.parametrize('tapped', [True, False])
def test_printed_entry_status_reaches_typed_and_general_listeners(tmp_path, event, tapped):
    status = 'tapped' if tapped else 'untapped'
    returning = event == 'recursion-from-graveyard'
    origin = 'graveyard' if returning else 'hand'
    text = f'Put an artifact card from your {origin} onto the battlefield {status}.'
    move = action(end(event, 'deck', 't:artifact', origin=origin, destination='battlefield' if returning else None))
    cards = [
        card('Move', 'Instant', text),
        card('Relic', 'Artifact'),
        card('Listener', 'Enchantment', f'Whenever an artifact enters {status}, draw a card.'),
    ]
    observers = [
        action(end('draw-a-card', 'player'), trigger=end(e, 'any', origin=origin, guards=[tapped_guard(s)]))
        for e in (PERMANENT, ARTIFACT)
        for s in (True, False)
    ]
    graph = read(tmp_path, cards, Author(Move=[move], Listener=observers))
    assert graph.abilities[0].tapped is tapped
    assert {
        (p.event, p.participant, p.listener.guards[0].requirements['tapped'])
        for p in graph.paths
        if p.source.position == 0
    } == {(e, ('printed', 1), tapped) for e in (PERMANENT, ARTIFACT)}
    assert not any(p.source.position == 0 for p in graph.unresolved)

    move['effects'][0]['tapped'] = not tapped
    with pytest.raises(ValueError, match='conflicts with the printed'):
        read(tmp_path / 'conflict', cards, Author(Move=[move], Listener=observers))


@pytest.mark.parametrize('tapped', [True, False, None])
def test_token_entry_uses_the_token_and_never_supplies_a_tap(tmp_path, tapped):
    status = '' if tapped is None else ' tapped' if tapped else ' untapped'
    cards = [
        card('Maker', 'Sorcery', f'Create a{status} Treasure token.'),
        card('Listener', 'Enchantment', 'Whenever an artifact token enters, draw a card.'),
    ]
    make = action(end(TOKEN, 'created', token_type='Artifact — Treasure'))
    make['effects'][0].update(tapped=tapped, quantity=1)
    observe = [
        action(
            end('draw-a-card', 'player'),
            trigger=end(event, 'any', 't:treasure', token=token, guards=[tapped_guard(state)]),
        )
        for event in (ARTIFACT, PERMANENT, TAP)
        for token in (True, False)
        for state in (True, False)
    ]
    graph = read(tmp_path, cards, Author(Maker=[make], Listener=observe))
    (token,) = graph.tokens
    assert token.quantity == 1 and token.tapped is tapped
    for paths, states in (
        (graph.paths, [tapped] if tapped is not None else []),
        (graph.unresolved, [True, False] if tapped is None else []),
    ):
        assert {
            (p.event, p.participant, p.listener.token, p.listener.guards[0].requirements['tapped'])
            for p in paths
            if p.source.position == 0
        } == {(e, ('token', token.maker), True, s) for e in (ARTIFACT, PERMANENT) for s in states}


@pytest.mark.parametrize(
    'output,field',
    [
        (end('draw-a-card', 'player'), {'tapped': True}),
        (end(TAP, 'self'), {'tapped': True}),
        (
            end('recursion-from-graveyard', 'deck', origin='graveyard', destination='hand'),
            {'tapped': False},
        ),
        (end(LAND, 'deck'), {'quantity': 2}),
        (end(LAND, 'deck'), {'rule': 'fabricate'}),
        (end(LAND, 'deck', token=True), {'tapped': True}),
    ],
)
def test_entry_does_not_remove_other_output_validation(tmp_path, output, field):
    move = action(output)
    move['effects'][0].update(field)
    with pytest.raises(ValueError):
        read(tmp_path, [card('Move', 'Land', 'Draw a card.')], Author(Move=[move]))
