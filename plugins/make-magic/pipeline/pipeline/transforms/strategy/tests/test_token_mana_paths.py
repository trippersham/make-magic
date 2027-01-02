"""Exercise token activations through authoring, the offline store and the Event walk."""

import pytest

from pipeline.transforms.strategy.tests.test_conditional_edges import card, end
from pipeline.transforms.strategy.tests.test_instructions import Author, action, read


def create(name, **fields):
    output = end('token-created', 'created', token_type=f'Artifact — {name}')
    return {'line': 1, 'effects': [dict(output=output, rule=name.lower(), **fields)]}


def roxanne(subject='any'):
    return {
        'line': 1,
        'kind': 'triggered',
        'targets': False,
        'trigger': end(
            'mana-produced', subject, 't:artifact', token=True, guards=[{'bind': {'tapped_for_mana': True}}]
        ),
        'effects': [{'output': end('mana-produced', 'self'), 'symbol': 'produced-type'}],
    }


LISTENER = card(
    'Roxanne',
    'Legendary Creature — Cat Druid',
    'Whenever you tap an artifact token for mana, add one mana of any type that artifact token produced.',
)


@pytest.mark.parametrize('subject', ['any', 'other'])
def test_only_the_token_activation_supplies_tapped_for_mana(tmp_path, subject):
    cards = [
        card('Cache', 'Sorcery', 'Create two Treasure tokens.'),
        card('Coins', 'Sorcery', 'Create a Gold token.'),
        card('Meal', 'Sorcery', 'Create a tapped Food token.'),
        card('Tap', 'Instant', 'Tap target artifact.'),
        card('Rock', 'Artifact', '{T}: Add {R}.'),
        LISTENER,
        card('Observer', 'Enchantment', 'Whenever you activate a mana ability of a token, draw a card.'),
    ]
    author = Author(
        Cache=[create('Treasure', quantity=2)],
        Coins=[create('Gold')],
        Meal=[create('Food', tapped=True)],
        Tap=[action(end('became-tapped', 'deck', 't:artifact'))],
        Rock=[
            {
                'line': 1,
                'kind': 'activated',
                'targets': False,
                'moves_library': False,
                'cost': {'tap': True},
                'effects': [{'output': end('mana-produced', 'self'), 'symbol': 'R'}],
            }
        ],
        Roxanne=[roxanne(subject)],
        Observer=[
            action(
                end('draw-a-card', 'player'),
                trigger=end('ability-activated', 'any', token=True, guards=[{'bind': {'mana_ability': True}}]),
            )
        ],
    )
    g = read(tmp_path, cards, author)
    assert not g.incomplete and not g.unresolved
    treasure, gold, food = g.tokens
    assert treasure.quantity == 2 and food.tapped
    [path] = [p for p in g.paths if p.target.card == 'Roxanne']
    assert path.participant == ('token', treasure.maker) and path.position is None
    assert path.subject == 'Artifact — Treasure'
    assert path.support and path.support.key == treasure.maker
    source = path.source
    assert source.holder == treasure.maker and source.key != treasure.maker
    assert source.kind == 'activated' and source.is_mana_ability is True
    assert source.rule == 'treasure' and source.cost and source.cost.tap and source.cost.sacrifice_self
    assert source.production and source.production.symbol == 'any-color'
    assert path.target.production and path.target.production.symbol == 'produced-type'
    activations = [p for p in g.paths if p.event == 'ability-activated']
    assert [p.participant for p in activations] == [('token', treasure.maker), ('token', gold.maker)]
    assert activations[0].source == source
    alone = read(tmp_path, [cards[1], cards[-1]], author)
    [gold_activation] = alone.paths
    assert gold_activation.source.cost and not gold_activation.source.cost.tap
    # Intrinsic instructions remain inspectable without a listener. No path
    # implies that anyone paid to use them or that they supplied mana on entry.
    isolated = read(tmp_path, cards[:-2], author)
    assert not isolated.paths
    assert {a.card for a in isolated.abilities if a.holder and a.production} == {'Cache', 'Coins'}
    assert {a.card for a in isolated.abilities if a.holder and a.output and a.output.event == 'lifegain'} == {'Meal'}


def test_grant_binds_only_eligible_tokens_and_keeps_each_route_once(tmp_path):
    cards = [
        card('Stone', 'Sorcery', 'Create a tapped Powerstone token.'),
        card('Meal', 'Sorcery', 'Create a Food token.'),
        card('Druid', 'Creature', 'Artifact tokens you control have "{T}: Add {G}."'),
        card('Smith', 'Creature', 'Creature tokens you control have "{T}: Add {R}."'),
        card('Shield', 'Creature', 'Artifact tokens you control have indestructible.'),
        card('Upkeep', 'Enchantment', 'At the beginning of your upkeep, tokens gain "{T}: Add {W}" until end of turn.'),
        LISTENER,
    ]

    def grant(fragment, symbol):
        return {
            'line': 1,
            'effects': [
                {
                    'output': end('ability-granted', 'deck', fragment, token=True),
                    'mana': {'symbol': symbol, 'cost': {'tap': True}},
                }
            ],
        }

    author = Author(
        Stone=[create('Powerstone', tapped=True)],
        Meal=[create('Food')],
        Druid=[grant('t:artifact', 'G')],
        Smith=[grant('t:creature', 'R')],
        Shield=[action(end('ability-granted', 'deck', 't:artifact', token=True, granted_keyword='indestructible'))],
        Upkeep=[{**grant('', 'W'), 'kind': 'triggered', 'conditions': ['At the beginning of your upkeep']}],
        Roxanne=[roxanne()],
    )
    g = read(tmp_path, cards, author)
    assert not g.incomplete and not g.unresolved
    stone, meal = g.tokens
    [druid] = [a for a in g.abilities if a.card == 'Druid' and not a.holder]
    paths = [p for p in g.paths if p.target.card == 'Roxanne']
    assert len(paths) == len({p.source.key for p in paths}) == 3
    assert {
        (p.participant, p.source.granted_by, p.source.production.symbol, p.source.production.spell_filter)
        for p in paths
        if p.source.production
    } == {
        (('token', stone.maker), None, 'C', 't:artifact'),
        (('token', stone.maker), druid.key, 'G', ''),
        (('token', meal.maker), druid.key, 'G', ''),
    }
    without = read(tmp_path, cards[1:2] + cards[3:], author)
    assert not without.paths


@pytest.mark.parametrize(
    'event,trigger_text,self_trigger,expected',
    [
        (
            'became-tapped',
            'an artifact token becomes tapped',
            'this artifact becomes tapped',
            ['Cache', 'Stone', 'Meal'],
        ),
        (
            'permanent-sacrificed',
            'you sacrifice an artifact token',
            'you sacrifice this artifact',
            ['Cache', 'Coins', 'Meal'],
        ),
        ('permanent-dies', 'an artifact token dies', 'this artifact dies', []),
    ],
)
def test_token_mana_payments_supply_independent_listeners(tmp_path, event, trigger_text, self_trigger, expected):
    cards = [
        card('Cache', 'Artifact', f'Create two Treasure tokens.\nWhenever {self_trigger}, draw a card.'),
        card('Coins', 'Sorcery', 'Create a Gold token.'),
        card('Stone', 'Sorcery', 'Create a Powerstone token.'),
        card('Meal', 'Sorcery', 'Create a tapped Food token.'),
        card('Listener', 'Enchantment', f'Whenever {trigger_text}, draw a card.'),
    ]
    draw = end('draw-a-card', 'player')
    author = Author(
        Cache=[create('Treasure', quantity=2), action(draw, line=2, trigger=end(event, 'self'))],
        Coins=[create('Gold')],
        Stone=[create('Powerstone')],
        Meal=[create('Food', tapped=True)],
        Listener=[action(draw, trigger=end(event, 'any', 't:artifact', token=True))],
    )
    g = read(tmp_path, cards, author)
    assert not g.incomplete and not g.unresolved
    makers = {token.maker for token in g.tokens}
    assert [path.source.card for path in g.paths] == expected
    for path in g.paths:
        assert path.support and path.support.key in makers and path.support.card == path.source.card
        assert path.source.key != path.support.key and path.source.holder == path.support.key
        assert path.participant == ('token', path.support.key) and path.position is None
        assert path.event == path.producer.event == event and path.producer.subject == 'self'
        assert path.target.card == 'Listener'
        assert path.source.kind == 'activated'
        assert path.source.is_mana_ability is (path.source.card != 'Meal')
        if path.source.card == 'Meal':
            assert (
                path.source.cost
                and path.source.cost.mana == '{2}'
                and path.source.cost.sacrifice_self
                and path.source.cost.tap
            )
            [gain] = [
                a
                for a in g.abilities
                if a.payment_id == path.source.payment_id and a.output and a.output.event == 'lifegain'
            ]
            assert gain.quantity == 3 and gain.holder == path.source.holder


@pytest.mark.parametrize('extra_cost', [{'loyalty': 1}, {'exile_self_from_hand': True}])
def test_grant_requires_a_supported_battlefield_mana_ability(tmp_path, extra_cost):
    grant = {
        'output': end('ability-granted', 'deck', 't:artifact', token=True),
        'mana': {'symbol': 'G', 'cost': {'tap': True, **extra_cost}},
    }
    cards = [
        card('Meal', 'Sorcery', 'Create a Food token.'),
        card('Grant', 'Enchantment', 'Artifact tokens you control have an activated ability.'),
        LISTENER,
    ]
    g = read(
        tmp_path, cards, Author(Meal=[create('Food')], Grant=[{'line': 1, 'effects': [grant]}], Roxanne=[roxanne()])
    )
    assert not g.tokens[0].mana and not g.paths
