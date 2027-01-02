"""Match the printed card and its destination when it leaves exile (CR 406.2, 603.6c, 607.2a)."""

import pytest

from pipeline.transforms.strategy.card_rules import Branch, Endpoint
from pipeline.transforms.strategy.event_evidence import Observation
from pipeline.transforms.strategy.tests.test_instructions import Author, action, card, end, read

MOVE = 'card-moved-from-exile'
DRAW = end('draw-a-card', 'player')


@pytest.mark.parametrize(
    'change',
    [
        {'origin': None},
        {'origin': 'battlefield'},
        {'origin': 'graveyard'},
        {'origin': 'stack'},
        {'origin': 'library'},
        {'origin': 'hand'},
        {'destination': None},
        {'destination': 'exile'},
        {'destination': 'battlefield'},
        {'subject': 'player'},
        {'subject': 'created', 'token_type': 'Artifact'},
        {'token': True},
        {'event': 'permanent-returned'},
        {'event': 'recursion-from-graveyard'},
        {'event': 'card-exiled'},
    ],
)
def test_exile_move_requires_a_card_and_both_zones(change):
    move = end(MOVE, 'deck', origin='exile', destination='hand')
    with pytest.raises(ValueError):
        Endpoint(**{**move, **change})


def test_a_battlefield_return_still_only_declares_its_destination_on_output():
    trigger = Endpoint(**end('permanent-returned', 'any', origin='battlefield', destination='hand'))
    with pytest.raises(ValueError):
        Branch(line=1, branch='watch', trigger=trigger, output=None)


@pytest.mark.parametrize(
    'change, expected',
    [
        ({}, True),
        ({'destination': 'library'}, False),
        ({'destination': None}, None),
        ({'origin': 'hand'}, False),
        ({'origin': None}, None),
        ({'actor': 'opponent'}, False),
    ],
)
def test_listener_checks_the_observed_move_on_the_same_card(change, expected):
    listener = Endpoint(**end(MOVE, 'self', origin='exile', destination='hand'))
    facts = {'object': '1', 'actor': 'you', 'origin': 'exile', 'destination': 'hand', **change}
    event = Observation(MOVE, facts, {'1': {'type_line': 'Instant'}})
    assert event.check(listener, holder='1') is expected
    assert event.check(listener, holder='2') is False


def test_a_self_return_can_move_the_card_but_cannot_move_a_token_from_exile(tmp_path):
    text = 'When this artifact is exiled, return it to your hand.'
    cards = [
        card('Maker', 'Sorcery', f'Create an artifact token with "{text}"'),
        card('Relic', 'Artifact', text),
        card('Watch', 'Enchantment', 'Whenever a card is put into your hand from exile, draw a card.'),
    ]
    restore = action(
        end(MOVE, 'self', origin='exile', destination='hand'),
        kind='triggered',
        trigger=end('card-exiled', 'self', origin='battlefield'),
    )
    restore['effects'][0]['relation'] = 'same'
    create = action(end('token-created', 'created', token_type='Artifact'))
    create['effects'][0]['token_card'] = {'lines': [text], 'instructions': [restore]}
    watch = action(DRAW, trigger=end(MOVE, 'any', origin='exile', destination='hand'))
    graph = read(tmp_path, cards, Author(Maker=[create], Relic=[restore], Watch=[watch]))
    assert any(a.holder and a.output and a.output.event == MOVE for a in graph.abilities)
    assert [(p.event, p.subject) for p in graph.paths] == [(MOVE, 'Relic')]
    assert not graph.unresolved


def test_follow_the_same_card_from_hand_through_exile(tmp_path):
    cards = [
        card('Send', 'Sorcery', 'Exile an instant card from your hand.'),
        card('Rescue', 'Artifact', 'Whenever you exile a card from your hand, return it to your hand.'),
        card('Watch', 'Enchantment', 'Whenever a card is put into your hand from exile, draw a card.'),
        card('First', 'Instant'),
        card('Second', 'Instant'),
    ]
    move = action(
        end(MOVE, 'deck', origin='exile', destination='hand'), trigger=end('card-exiled', 'any', origin='hand')
    )
    move['effects'][0]['relation'] = 'same'
    graph = read(
        tmp_path,
        cards,
        Author(
            Send=[action(end('card-exiled', 'deck', 't:instant', origin='hand'))],
            Rescue=[move],
            Watch=[action(DRAW, trigger=end(MOVE, 'any', origin='exile', destination='hand'))],
        ),
    )
    start = [p for p in graph.paths if p.source.card == 'Send']
    assert {(p.event, p.subject) for p in start} == {('card-exiled', 'First'), ('card-exiled', 'Second')}
    for path in start:
        (step,) = graph.downstream(path)
        assert (step.event, step.subject, step.target.card) == (MOVE, path.subject, 'Watch')


def test_exile_move_can_supply_a_later_result(tmp_path):
    cards = [
        card('Source', 'Sorcery', 'Return an instant card from exile to your hand. Reveal that card.'),
        card('Spark', 'Instant'),
        card('Watch', 'Artifact', 'Whenever you reveal a card from your hand, draw a card.'),
    ]
    move = end(MOVE, 'deck', 't:instant', origin='exile', destination='hand')
    reveal = end('card-revealed', 'deck', origin='hand')
    spell = {
        'line': 1,
        'kind': 'spell',
        'effects': [{'output': move, 'result_id': 'returned'}, {'output': reveal, 'relation': {'from': ['returned']}}],
    }
    watch = action(DRAW, trigger=end('card-revealed', 'any', origin='hand'))
    graph = read(tmp_path, cards, Author(Source=[spell], Watch=[watch]))
    assert [(p.event, p.subject) for p in graph.paths] == [('card-revealed', 'Spark')]


@pytest.mark.parametrize('destination', ['hand', 'library'])
def test_only_the_exiled_card_reaches_the_matching_destination(tmp_path, destination):
    command = 'Return it to your hand.' if destination == 'hand' else 'Put it on the bottom of your library.'
    cards = [
        card('Source', 'Sorcery', f'Exile a creature card from your graveyard. {command}'),
        card('Other', 'Instant', 'Exile an artifact card from your hand.'),
        card('Golem', 'Artifact Creature'),
        card('Stone', 'Artifact'),
        card('Bear', 'Creature'),
        card(
            'Watch',
            'Enchantment',
            'Whenever an artifact card is put into your hand from exile, draw a card.\n'
            'Whenever an artifact card is put into your library from exile, draw a card.\n'
            'Whenever a permanent leaves the battlefield, draw a card.\n'
            'Whenever a permanent enters from exile, draw a card.\n'
            'Whenever a permanent is returned to your hand, draw a card.\n'
            'Whenever you exile a card from your hand, draw a card.',
        ),
    ]
    exile = end('card-exiled', 'deck', 't:creature', origin='graveyard')
    move = end(MOVE, 'deck', origin='exile', destination=destination)
    spell = {
        'line': 1,
        'kind': 'spell',
        'effects': [{'output': exile, 'result_id': 'exiled'}, {'output': move, 'relation': {'from': ['exiled']}}],
    }
    author = Author(
        Source=[spell],
        Other=[action(end('card-exiled', 'deck', 't:artifact', origin='hand'))],
        Watch=[
            action(DRAW, line=1, trigger=end(MOVE, 'any', 't:artifact', origin='exile', destination='hand')),
            action(DRAW, line=2, trigger=end(MOVE, 'any', 't:artifact', origin='exile', destination='library')),
            action(DRAW, line=3, trigger=end('permanent-leaves-battlefield', 'any')),
            action(DRAW, line=4, trigger=end('permanent-enters-battlefield', 'any', origin='exile')),
            action(DRAW, line=5, trigger=end('permanent-returned', 'any')),
            action(DRAW, line=6, trigger=end('card-exiled', 'any', origin='hand')),
        ],
    )
    graph = read(tmp_path, cards, author)
    assert not graph.incomplete
    assert not any(p.event == MOVE for p in graph.unresolved)
    assert {(p.source.card, p.event, p.subject, p.target.line) for p in graph.paths} == {
        ('Source', MOVE, 'Golem', 1 if destination == 'hand' else 2),
        ('Other', 'card-exiled', 'Golem', 6),
        ('Other', 'card-exiled', 'Stone', 6),
    }
    assert read(tmp_path, cards, author) == graph and author.calls == 3


@pytest.mark.parametrize('event', ['permanent-enters-battlefield', 'creature-enters-battlefield'])
@pytest.mark.parametrize('origin', ['graveyard', 'exile'])
def test_token_cannot_reenter_by_an_entry_port(event, origin):
    port = Endpoint(**end(event, 'deck', origin=origin))
    facts = {'object': 'picked', 'actor': 'you', 'origin': origin}
    objects = {'picked': {'type_line': 'Creature'}}

    def permitted(token):
        return Observation(event, facts | {'token': token}, objects).check(port, holder='0', producer=True)

    assert permitted(False) is True
    assert permitted(True) is False
    assert permitted(False) is True
