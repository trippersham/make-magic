"""Card-like token holders join existing listeners without adding cards to the deck."""

import json
from dataclasses import asdict

import pytest

from pipeline.transforms.strategy.card_edges import _encode, main
from pipeline.transforms.strategy.tests.test_conditional_edges import card, end
from pipeline.transforms.strategy.tests.test_instructions import Author, action, read


def make(rule, n=1, actor='you'):
    return {
        'line': 1,
        'effects': [
            {
                'rule': rule,
                'quantity': n,
                'output': end('token-created', 'created', actor=actor, token_type=f'Artifact — {rule.title()}'),
            }
        ],
    }


def hear(event, fragment='', subject='any', **fields):
    return action(end('lifegain', 'player'), trigger=end(event, subject, fragment, **fields))


@pytest.mark.parametrize('reminder', ['', ' (Create a Clue token.)'])
def test_one_clue_definition_independent_routes_and_offline_delivery(tmp_path, capsys, reminder):
    cards = [
        card('First', 'Sorcery', 'Investigate.' + reminder),
        card('Second', 'Sorcery', 'Create ten Clue tokens.'),
        card('Loot', 'Sorcery', 'Create a Treasure token.'),
        card('Listener', 'Creature', 'Whenever you sacrifice a Clue, you gain 1 life.'),
        card('Paper', 'Creature', 'Whenever you sacrifice a nontoken Clue, you gain 1 life.'),
        card('Draw', 'Creature', 'Whenever you draw a card, you gain 1 life.'),
    ]
    author = Author(
        First=[make('clue')],
        Second=[make('clue', 10)],
        Loot=[make('treasure')],
        Listener=[hear('permanent-sacrificed', 't:clue')],
        Paper=[hear('permanent-sacrificed', 't:clue', token=False)],
        Draw=[hear('draw-a-card', subject='player')],
    )
    graph = read(tmp_path, cards, author)
    assert not graph.incomplete and not graph.unresolved
    a, b, t = graph.tokens
    assert a.card_id == b.card_id != t.card_id and (a.quantity, b.quantity) == (1, 10)
    assert len(graph.token_cards) == 2
    assert {d.card_id for d in graph.token_cards if 'color-fixing' in d.attributes} == {t.card_id}
    pays = [p for p in graph.paths if p.event == 'permanent-sacrificed']
    draws = [p for p in graph.paths if p.event == 'draw-a-card']
    assert len(pays) == len(draws) == 2
    assert {p.source.holder for p in pays} == {a.maker, b.maker}
    assert {p.target.card for p in pays} == {'Listener'}
    for p in pays:
        assert p.source.cost and p.source.cost.mana == '{2}' and p.source.cost.sacrifice_self
        assert p.position is None and p.support and p.support.key == p.source.holder
        [draw] = [r.source for r in draws if r.source.payment_id == p.source.payment_id]
        assert draw.holder == p.source.holder and draw.is_mana_ability is False
    assert all(x.position < len(cards) for x in graph.abilities)
    assert read(tmp_path, cards, author) == graph and author.calls == len(cards)
    assert len(list((tmp_path / 'cards').glob('*.json'))) == len(cards)
    deck = tmp_path / 'deck.json'
    deck.write_text(json.dumps({'cards': cards}))
    main([str(deck), '--store-dir', str(tmp_path)])
    evidence = {k: v for k, v in asdict(graph).items() if not k.startswith('_')}
    assert json.loads(capsys.readouterr().out) == json.loads(json.dumps(evidence, default=_encode))
    reduced = read(tmp_path, cards[2:], author)
    assert not reduced.paths and len(reduced.token_cards) == 1


def test_a_different_sacrifice_cannot_buy_the_clues_draw(tmp_path):
    cards = [
        card('Detective', 'Sorcery', 'Investigate.'),
        card('Outlet', 'Artifact', 'Sacrifice an artifact: You gain 1 life.'),
        card('Listener', 'Creature', 'Whenever you sacrifice a Clue, you gain 1 life.'),
    ]
    author = Author(
        Detective=[make('clue')],
        Outlet=[action(end('lifegain', 'player'), kind='activated', cost={'sacrifice': 't:artifact'})],
        Listener=[hear('permanent-sacrificed', 't:clue')],
    )
    graph = read(tmp_path, cards, author)
    routes = [p for p in graph.paths if p.target.card == 'Listener']
    assert {p.source.card for p in routes} == {'Detective', 'Outlet'}
    [draw] = [a for a in graph.abilities if a.output and a.output.event == 'draw-a-card']
    [paid] = [p.source for p in routes if p.source.payment_id == draw.payment_id]
    assert paid.holder and draw.holder == paid.holder


def test_custom_trigger_uses_only_its_own_maker_and_actual_type(tmp_path):
    cards = [
        card('A', 'Sorcery', 'Create a 1/1 creature token with "When this token enters, draw a card."'),
        card('B', 'Sorcery', 'Create a 1/1 creature token.'),
        card('C', 'Sorcery', 'Create a 1/1 creature token with "When this token enters, draw a card."'),
    ]
    effect = {'output': end('token-created', 'created', token_type='Creature', token_power=1, token_toughness=1)}
    trigger = action(end('draw-a-card', 'player'), trigger=end('creature-enters-battlefield', 'self'), kind='triggered')
    spec = {'lines': ['When this token enters, draw a card.'], 'instructions': [trigger]}
    maker = {'line': 1, 'effects': [dict(effect, token_card=spec)]}
    author = Author(A=[maker], B=[{'line': 1, 'effects': [effect]}], C=[maker])
    g = read(tmp_path, cards, author)
    assert not g.incomplete
    assert len(g.token_cards) == 2
    assert len(g.paths) == 2 and {p.source.card for p in g.paths} == {'A', 'C'}
    assert all(p.target.holder == p.source.key for p in g.paths)


def test_investigate_without_a_receipt_cannot_report_complete(tmp_path):
    c = card('Case', 'Sorcery', 'Investigate.')
    bare = make('clue')
    del bare['effects'][0]['rule']
    graph = read(tmp_path, [c], Author(Case=[bare]))
    assert graph.incomplete == (0,)
    assert not any(a.holder for a in graph.abilities)


def test_opp_clue_cannot_trigger_own_draw_or_sacrifice(tmp_path):
    cards = [
        card('Gift', 'Sorcery', 'An opponent creates a Clue token.'),
        card('Observer', 'Creature', 'Whenever you draw a card, you gain 1 life.'),
        card('Listener', 'Creature', 'Whenever you sacrifice a Clue, you gain 1 life.'),
    ]
    g = read(
        tmp_path,
        cards,
        Author(
            Gift=[make('clue', actor='opponent')],
            Observer=[hear('draw-a-card', subject='player')],
            Listener=[hear('permanent-sacrificed', 't:clue')],
        ),
    )
    assert not g.paths and g.tokens[0].actor == 'opponent'


def test_author_input_carries_the_actual_contract_and_no_deck(tmp_path):
    from pipeline.transforms.strategy.card_extraction import card_input, extraction_prompt
    from pipeline.transforms.strategy.machine_vocab import DERIVATION_VERSION, EXTRACTION_VERSION

    data = card_input(card('Case', 'Sorcery', 'Investigate.'))
    prompt = extraction_prompt(data)
    assert EXTRACTION_VERSION == 30 and DERIVATION_VERSION == 46
    assert json.loads(prompt.splitlines()[-1]) == data
    assert all(
        term in prompt
        for term in ['"rule":"clue"', 'token_card', '"casting":"spree"', 'mode_cost', '"casting":"additional"']
    )
    assert 'Artifact — Clue' in prompt
    scoped = json.loads(prompt.split('Scoped rule facts: ')[1].splitlines()[0])
    assert any(row['term'] == 'Investigate' and row['lines'] == [1] and row['cr'] for row in scoped)
    assert '"rule":"clue","relation":"independent"' in prompt


def test_custom_holder_can_sacrifice_maker_but_not_itself(tmp_path):
    text = 'Sacrifice another creature: Draw a card.'
    src = card('Factory', 'Creature', f'When this creature enters, create a 1/1 creature token with "{text}"')
    inner = action(
        end('draw-a-card', 'player'),
        kind='activated',
        cost={'sacrifice': 't:creature'},
        sacrifice_guards=[{'condition': 'event.object != event.source'}],
    )
    out = action(
        end('token-created', 'created', token_type='Creature', token_power=1, token_toughness=1),
        trigger=end('creature-enters-battlefield', 'self'),
    )
    out['effects'][0]['token_card'] = {'lines': [text], 'instructions': [inner]}
    observer = card('Witness', 'Enchantment', 'Whenever a creature dies, you gain 1 life.')
    g = read(tmp_path, [src, observer], Author(Factory=[out], Witness=[hear('permanent-dies', 't:creature')]))
    assert [p.subject for p in g.paths if p.event == 'permanent-dies' and p.source.holder] == ['Factory']


def test_listener_filter_uses_the_token_definition(tmp_path):
    text = 'Whenever you gain life, draw a card.'
    src = card('Create', 'Sorcery', f'Create a 1/1 creature token with "{text}"')
    inner = action(
        end('draw-a-card', 'player'),
        kind='triggered',
        trigger=end('lifegain', 'player', guards=[{'slot': 'listener', 'fragment': 't:creature'}]),
    )
    out = action(end('token-created', 'created', token_type='Creature', token_power=1, token_toughness=1))
    out['effects'][0]['token_card'] = {'lines': [text], 'instructions': [inner]}
    g = read(
        tmp_path, [src, card('Meal', 'Sorcery', 'Create a Food token.')], Author(Create=[out], Meal=[make('food')])
    )
    assert len(g.paths) == 1 and not g.unresolved
    target = g.paths[0].target
    assert target.holder and target.position == 0


def test_direct_prompt_distinguishes_grouped_occurrences_and_scoped_values():
    from pipeline.transforms.strategy.card_extraction import ability_prompt, card_input

    source = card_input(card('Example', 'Instant', 'Draw a card.'))
    prompt = ability_prompt(source)
    assert json.loads(prompt.splitlines()[-1]) == source
    for symbol in (
        'player-is-attacked',
        'player-takes-combat-damage',
        'sorcery-timing',
        'mana-spent',
        'players-lost',
        'unspent-mana',
        'charge-counters',
        'delta',
    ):
        assert symbol in prompt
    assert 'Ignore standalone' not in prompt
