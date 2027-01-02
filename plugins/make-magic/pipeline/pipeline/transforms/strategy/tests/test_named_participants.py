"""Keep the supplier of a named participant through real listener joins."""

import pytest

from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.card_extraction import replay_card_edges
from pipeline.transforms.strategy.graph_observation import Selector, compile_graph, observe
from pipeline.transforms.strategy.tests.test_instructions import Author, action, card, end, read
from pipeline.transforms.strategy.tests.test_result_paths import watch


def test_named_token_keeps_the_selected_route_through_a_counter_and_grant(tmp_path):
    """Only the selected token can receive the grant, even after a cache read."""
    cards = [
        card('Gift', 'Instant', 'Put a counter on target Spirit token you control. It gains haste.'),
        card('Maker', 'Sorcery', 'Create a Spirit token.'),
        card('Rival', 'Sorcery', 'An opponent creates a Spirit token.'),
        card('Body', 'Creature — Spirit'),
        card('Watch', 'Artifact', 'Whenever a Spirit gains an ability, draw a card.'),
    ]
    select = end(
        'became-target',
        'deck',
        't:spirit',
        origin='battlefield',
        guards=[{'bind': {'object_controller': 'you', 'token': True}}],
    )
    gift = action(select, kind='spell', targets=True)
    gift['effects'][0]['result_id'] = 'chosen'
    gift['effects'].extend(
        [
            {
                'output': end('counter-placed', 'deck', actor='either'),
                'relation': {'from': ['chosen']},
                'result_id': 'marked',
            },
            {
                'output': end('ability-granted', 'deck', actor='either', granted_keyword='haste'),
                'relation': {'from': ['marked']},
            },
        ]
    )

    def maker(actor):
        return action(end('token-created', 'created', actor=actor, token_type='Creature — Spirit'), kind='spell')

    author = Author(
        Gift=[gift],
        Maker=[maker('you')],
        Rival=[maker('opponent')],
        Watch=[watch('ability-granted', fragment='t:spirit')],
    )
    graph = read(tmp_path, cards, author)
    assert not graph.incomplete
    assert len(graph.tokens) == 2
    (path,) = graph.paths
    assert path.target.card == 'Watch' and path.event == 'ability-granted'
    assert path.support and path.support.card == 'Maker'
    assert path.participant == ('token', path.support.key)
    calls = author.calls
    assert not read(tmp_path, [cards[0], *cards[2:]], author).paths
    assert read(tmp_path, cards, author) == graph
    assert author.calls == calls

    records = replay_card_edges(cards, backend=author, model_id='one-pass', store_dir=tmp_path)
    deck = compile_graph(cards, records, set(load_assets().events))
    grant, listener = Selector(0, 'ability-granted'), Selector(4, trigger='ability-granted')
    assert {t.maker[0]: observe(deck, grant, listener, participant=('token', t.maker)).status for t in deck.tokens} == {
        1: 'supported',
        2: 'incompatible',
    }


@pytest.mark.parametrize('fragment', ['', 't:creature'])
@pytest.mark.parametrize('tap', [False, True])
def test_named_return_sets_the_controller_for_following_effects(tmp_path, fragment, tap):
    """A selected opponent's creature changes controller on entry, then stays ours."""
    middle = 'Tap it. ' if tap else ''
    cards = [
        card(
            'Blink',
            'Instant',
            f'Exile target creature an opponent controls. Return it under your control. {middle}Put a counter on it.',
        ),
        card('Body', 'Creature'),
        card('Mine', 'Artifact', 'Whenever a counter is put on a creature you control, draw a card.'),
        card('Theirs', 'Artifact', 'Whenever a counter is put on a creature an opponent controls, draw a card.'),
    ]
    target = end(
        'became-target',
        'deck',
        't:creature',
        origin='battlefield',
        guards=[{'bind': {'object_controller': 'opponent'}}],
    )
    blink = action(target, kind='spell', targets=True)
    blink['effects'][0]['result_id'] = 'chosen'
    blink['effects'].extend(
        [
            {
                'result_id': 'gone',
                'output': end('card-exiled', 'deck', actor='either', origin='battlefield'),
                'relation': {'from': ['chosen']},
            },
            {
                'result_id': 'back',
                'output': end('creature-enters-battlefield', 'deck', origin='exile'),
                'relation': {'from': ['gone']},
            },
        ]
    )
    if tap:
        blink['effects'].append(
            {
                'result_id': 'tapped',
                'output': end('became-tapped', 'deck', actor='either'),
                'relation': {'from': ['back']},
            }
        )
    blink['effects'].append(
        {
            'output': end('counter-placed', 'deck', fragment, 'either'),
            'relation': {'from': ['tapped' if tap else 'back']},
        }
    )

    def listener(actor):
        return action(end('draw-a-card', 'player'), trigger=end('counter-placed', 'any', 't:creature', actor))

    author = Author(Blink=[blink], Mine=[listener('you')], Theirs=[listener('opponent')])
    graph = read(tmp_path, cards, author)
    assert not graph.incomplete
    assert [(p.target.card, p.subject) for p in graph.paths] == [('Mine', 'Body')]
