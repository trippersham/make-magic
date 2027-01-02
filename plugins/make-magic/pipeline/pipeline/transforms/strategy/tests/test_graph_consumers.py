"""Assertions on admitted abilities and their actual consumers (CR 603.6c, 700.4, 701.8, 701.23)."""

import pytest

from pipeline.transforms.strategy.card_rules import Endpoint
from pipeline.transforms.strategy.tests.test_instructions import Author, action, card, end, read

RETURN = 'permanent-returned'
LEAVES = 'permanent-leaves-battlefield'
DIES = 'permanent-dies'
SEARCH = 'search-library'
DRAW = end('draw-a-card', 'player')


@pytest.mark.parametrize('destination', [None, 'hand'])
def test_return_preserves_participant_origin_price_and_is_not_death(tmp_path, destination):
    cards = [
        card('Source', 'Artifact', "{1}, {T}: Return target nonland permanent to its owner's hand."),
        card('Hunter', 'Creature', 'When this creature leaves the battlefield, draw a card.'),
        card('Bear', 'Creature', 'When this creature dies, draw a card.'),
        card('Stone', 'Land'),
        card('Spell', 'Instant'),
        card('Check', 'Enchantment', 'Whenever a permanent is returned to hand, draw a card.'),
        card('Exit', 'Enchantment', 'Whenever a permanent leaves the battlefield, draw a card.'),
    ]
    result = end(RETURN, 'deck', '-t:land', 'either', origin='battlefield', destination=destination)
    author = Author(
        Source=[action(result, cost={'mana': '{1}', 'tap': True}, kind='activated', targets=True)],
        Hunter=[action(DRAW, trigger=end(LEAVES, 'self', origin='battlefield'))],
        Bear=[action(DRAW, trigger=end(DIES, 'self'))],
        Check=[action(DRAW, trigger=end(RETURN, 'any', actor='either'))],
        Exit=[action(DRAW, trigger=end(LEAVES, 'any', actor='either'))],
    )
    graph = read(tmp_path, cards, author)
    paths = [p for p in graph.paths if p.source.position == 0]
    eligible = {'Source', 'Hunter', 'Bear', 'Check', 'Exit'}
    assert {p.subject for p in paths if p.event == RETURN} == eligible
    assert {p.subject for p in paths if p.target.card == 'Exit'} == eligible
    assert [p.subject for p in paths if p.target.card == 'Hunter'] == ['Hunter']
    assert all(p.event != DIES and p.producer.origin == 'battlefield' for p in paths)
    assert {p.source.payment_id for p in paths} == {(0, 1)}
    assert len({p.source.source_id for p in paths}) == len({p.source.action_id for p in paths}) == 1
    assert read(tmp_path, cards, author) == graph and author.calls == 5


@pytest.mark.parametrize('origin,destination', [('graveyard', 'hand'), ('battlefield', 'battlefield'), ('hand', None)])
def test_an_unrelated_zone_move_is_not_a_return_from_the_battlefield(origin, destination):
    with pytest.raises(ValueError):
        Endpoint(**end(RETURN, 'deck', origin=origin, destination=destination))


def test_destroy_supplies_a_conditional_death_and_a_separate_exit(tmp_path):
    cards = [
        card('Source', 'Creature', '{1}, Sacrifice this creature: Destroy target artifact or enchantment.'),
        card('Golem', 'Artifact Creature', 'When this creature dies, draw a card.'),
        card('Bear', 'Creature', 'When this creature dies, draw a card.'),
        card('Exit', 'Enchantment', 'Whenever an artifact leaves the battlefield, draw a card.'),
    ]
    dies = action(DRAW, trigger=end(DIES, 'self'))
    graph = read(
        tmp_path,
        cards,
        Author(
            Source=[
                action(
                    end('permanent-destroyed', 'deck', '(t:artifact or t:enchantment)', 'either', origin='battlefield'),
                    cost={'mana': '{1}', 'sacrifice_self': True},
                    kind='activated',
                    targets=True,
                )
            ],
            Golem=[dies],
            Bear=[dies],
            Exit=[action(DRAW, trigger=end(LEAVES, 'any', 't:artifact'))],
        ),
    )
    assert {(p.subject, p.event, p.target.card) for p in graph.paths} == {
        ('Golem', DIES, 'Golem'),
        ('Golem', LEAVES, 'Exit'),
    }
    assert all(p.source.payment_id == (0, 1) and p.conditions for p in graph.paths)
    assert 'graveyard' in next(p for p in graph.paths if p.event == DIES).conditions[-1]


@pytest.mark.parametrize('count', [0, 1, 2])
@pytest.mark.parametrize('actor', ['opponent', 'you', 'either'])
def test_one_search_occurrence_with_independent_card_selection(tmp_path, count, actor):
    cards = [
        card('Source', 'Artifact', '{1}, {T}: Target player may search their library for a basic land card.'),
        card('Archivist', 'Creature', 'Whenever an opponent searches their library, draw a card.'),
        card('Mine', 'Creature', 'Whenever you search your library, draw a card.'),
        card('Selection', 'Enchantment', 'Whenever a land is found, draw a card.'),
        card('Wrong', 'Land — Desert'),
        *(card(f'Land {i}', 'Basic Land — Forest') for i in range(count)),
    ]
    source = action(
        end(SEARCH, 'deck', 't:basic t:land', actor, origin='library'),
        kind='activated',
        cost={'mana': '{1}', 'tap': True},
    )
    source['effects'][0]['conditions'] = ['The player chooses to search.']
    author = Author(
        Source=[source],
        Archivist=[action(DRAW, trigger=end(SEARCH, 'player', actor='opponent'))],
        Mine=[action(DRAW, trigger=end(SEARCH, 'player', origin='library'))],
        Selection=[action(DRAW, trigger=end(SEARCH, 'any', 't:land', 'either', origin='library'))],
    )
    g = read(tmp_path, cards, author)
    paths = [p for p in g.paths if p.source.position == 0 and p.event == SEARCH]
    searches = [p for p in paths if p.listener.subject == 'player']
    found = [p for p in paths if p.listener.subject != 'player']
    allowed = {'opponent': ['Archivist'], 'you': ['Mine'], 'either': ['Archivist', 'Mine']}
    assert sorted(p.target.card for p in searches) == allowed[actor]
    assert all(p.position is None and not p.producer.fragment and p.producer.subject == 'player' for p in searches)
    assert sorted(p.subject for p in found) == [f'Land {i}' for i in range(count)]
    assert all(p.source.payment_id == (0, 1) and 'The player chooses to search.' in p.conditions for p in paths)
    assert len({p.source.key for p in paths}) == 1
    assert read(tmp_path, cards, author) == g and author.calls == 4


def test_search_does_not_bypass_a_guard_on_the_actor(tmp_path):
    source = end(SEARCH, 'deck', 't:land', 'either', origin='library', guards=[{'bind': {'actor': 'you'}}])
    cards = [
        card('Source', 'Instant', 'Search your library for a land.'),
        card('Wrong', 'Creature', 'Whenever an opponent searches their library, draw a card.'),
    ]
    graph = read(
        tmp_path,
        cards,
        Author(Source=[action(source)], Wrong=[action(DRAW, trigger=end(SEARCH, 'player', actor='opponent'))]),
    )
    assert not graph.paths


@pytest.mark.parametrize('actor', ['you', 'opponent', 'either'])
def test_chain_keeps_the_same_drawing_player(tmp_path, actor):
    cards = [
        card('Book', 'Artifact', '{T}: Target player draws a card.'),
        card('Echo', 'Creature', 'Whenever a player draws a card, that player gains 1 life.'),
        card('Mine', 'Creature', 'Whenever you gain life, draw a card.'),
        card('Theirs', 'Enchantment', 'Whenever an opponent gains life, draw a card.'),
    ]
    relay = action(end('lifegain', 'player', actor='either'), trigger=end('draw-a-card', 'player', actor='either'))
    relay['effects'][0]['relation'] = 'same'
    graph = read(
        tmp_path,
        cards,
        Author(
            Book=[action(end('draw-a-card', 'player', actor=actor), kind='activated', cost={'tap': True})],
            Echo=[relay],
            Mine=[action(DRAW, trigger=end('lifegain', 'player'))],
            Theirs=[action(DRAW, trigger=end('lifegain', 'player', actor='opponent'))],
        ),
    )
    start = [p for p in graph.paths if p.source.card == 'Book' and p.target.card == 'Echo']
    assert start
    allowed = {'you': {'Mine'}, 'opponent': {'Theirs'}, 'either': {'Mine', 'Theirs'}}
    assert {step.target.card for p in start for step in graph.downstream(p)} == allowed[actor]


@pytest.mark.parametrize('output', [end('lifegain', 'player', actor='opponent'), end('untap', 'deck', 't:creature')])
def test_same_player_cannot_change_sides_or_turn_into_an_object(tmp_path, output):
    result = action(output, trigger=end('draw-a-card', 'player'))
    result['effects'][0]['relation'] = 'same'
    with pytest.raises(ValueError):
        read(tmp_path, [card('Echo', 'Creature', 'Whenever you draw a card, you gain 1 life.')], Author(Echo=[result]))


def test_author_separates_operations_from_consequences():
    from pipeline.transforms.strategy.card_extraction import card_input, extraction_prompt

    text = extraction_prompt(card_input(card('Removal', 'Sorcery', 'Destroy target creature.')))
    assert 'record possible permanent-dies' not in text
    assert 'permanent-destroyed' in text and 'searching player' in text and 'permanent-returned' in text


@pytest.mark.parametrize('operation', ['permanent-sacrificed', 'card-exiled', 'permanent-destroyed'])
def test_departures_preserve_zone_and_only_cards_reach_card_listeners(tmp_path, operation):
    # Two distinct participants. One is a token. Exile from another zone cannot supply a departure.
    cards = [
        card('Move', 'Sorcery', 'Move a Scout from the battlefield.'),
        card('Make', 'Sorcery', 'Create a 1/1 green Scout creature token.'),
        card('Scout', 'Creature — Scout'),
        card('Exit', 'Enchantment', 'Whenever a Scout leaves the battlefield, draw a card.'),
        card('Bury', 'Enchantment', 'Whenever a card reaches your graveyard from the battlefield, draw a card.'),
        card('Wrong', 'Enchantment', 'Whenever a card reaches your graveyard from the library, draw a card.'),
        card('Other', 'Sorcery', 'Exile a Scout card from your graveyard.'),
    ]
    make = end(
        'token-created', 'created', token_type='Creature — Scout', token_power=1, token_toughness=1, token_colors=['G']
    )
    grave = 'card-enters-graveyard'
    g = read(
        tmp_path,
        cards,
        Author(
            Move=[action(end(operation, 'deck', 't:scout', origin='battlefield'))],
            Make=[action(make)],
            Exit=[action(DRAW, trigger=end(LEAVES, 'any', origin='battlefield'))],
            Bury=[action(DRAW, trigger=end(grave, 'any', origin='battlefield'))],
            Wrong=[action(DRAW, trigger=end(grave, 'any', origin='library'))],
            Other=[action(end('card-exiled', 'deck', 't:scout', origin='graveyard'))],
        ),
    )
    assert {(p.source.card, p.position) for p in g.paths if p.event == LEAVES} == {('Move', 2), ('Move', None)}
    assert {(p.target.card, p.position) for p in g.paths if p.event == grave} == (
        set() if operation == 'card-exiled' else {('Bury', 2)}
    )
    assert not g.unresolved


@pytest.mark.parametrize('event', ['card-manifested', 'card-cloaked'])
def test_face_down_entry_cannot_use_its_printed_ability_or_types(tmp_path, event):
    cards = [
        card('Source', 'Sorcery', 'Put a card from your hand onto the battlefield face down.'),
        card('Scout', 'Artifact Creature — Scout', 'When this creature enters, draw a card.'),
        card('Seen', 'Enchantment', 'Whenever a creature enters from your hand, draw a card.'),
        card('Wrong', 'Enchantment', 'Whenever an artifact enters, draw a card.'),
    ]
    enters = 'creature-enters-battlefield'
    g = read(
        tmp_path,
        cards,
        Author(
            Source=[action(end(event, 'deck', 't:scout', origin='hand'))],
            Scout=[action(DRAW, trigger=end(enters, 'self'))],
            Seen=[action(DRAW, trigger=end(enters, 'any', 't:creature -t:artifact', origin='hand'))],
            Wrong=[action(DRAW, trigger=end('artifact-enters', 'any'))],
        ),
    )
    assert [(p.position, p.target.card) for p in g.paths if p.source.card == 'Source'] == [(1, 'Seen')]


def test_role_survives_two_successive_player_relays(tmp_path):
    cards = [
        card('Source', 'Sorcery', 'An opponent draws a card.'),
        card('First', 'Enchantment', 'Whenever a player draws a card, that player gains 1 life.'),
        card('Second', 'Enchantment', 'Whenever a player gains life, that player scries 1.'),
        card('Mine', 'Enchantment', 'Whenever you scry, draw a card.'),
        card('Theirs', 'Enchantment', 'Whenever an opponent scries, draw a card.'),
    ]

    def same(incoming, outgoing):
        row = action(end(outgoing, 'player', actor='either'), trigger=end(incoming, 'player', actor='either'))
        row['effects'][0]['relation'] = 'same'
        return row

    graph = read(
        tmp_path,
        cards,
        Author(
            Source=[action(end('draw-a-card', 'player', actor='opponent'))],
            First=[same('draw-a-card', 'lifegain')],
            Second=[same('lifegain', 'scry')],
            Mine=[action(DRAW, trigger=end('scry', 'player'))],
            Theirs=[action(DRAW, trigger=end('scry', 'player', actor='opponent'))],
        ),
    )
    routes = [
        last.target.card
        for start in graph.paths
        if start.source.card == 'Source'
        for middle in graph.downstream(start)
        for last in graph.downstream(middle)
    ]
    assert routes == ['Theirs']


def test_same_action_alone_does_not_prove_token_creation_precedes_a_target(tmp_path):
    source = action(end('counter-placed', 'deck', 't:scout', origin='battlefield'), kind='spell', targets=True)
    source['effects'].append(
        {
            'output': end(
                'token-created',
                'created',
                token_type='Creature — Scout',
                token_power=1,
                token_toughness=1,
                token_colors=['G'],
            )
        }
    )
    cards = [
        card('Source', 'Sorcery', 'Put a +1/+1 counter on target Scout. Create a 1/1 green Scout creature token.'),
        card('Scout', 'Creature — Scout'),
        card('Observer', 'Enchantment', 'Whenever you put counters on a creature, draw a card.'),
    ]
    graph = read(
        tmp_path, cards, Author(Source=[source], Observer=[action(DRAW, trigger=end('counter-placed', 'any'))])
    )
    assert [p.position for p in graph.paths if p.source.card == 'Source'] == [1]
