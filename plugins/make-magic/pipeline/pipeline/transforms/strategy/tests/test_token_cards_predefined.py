"""CR 111.10 controls through the offline author, store and conditional graph."""

import pytest

from pipeline.transforms.strategy.tests.test_conditional_edges import card, end
from pipeline.transforms.strategy.tests.test_instructions import Author, action, read
from pipeline.transforms.strategy.token_rules import definitions

ROLES = {
    'j': 'Cursed',
    'k': 'Monster',
    'm': 'Royal',
    'n': 'Sorcerer',
    'p': 'Virtuous',
    'q': 'Wicked',
    'r': 'Young Hero',
}
# Ordered effects include the payment Events that the compiler derives.
TAP = 'became-tapped'
SAC = 'permanent-sacrificed'
DRAW = 'draw-a-card'
MANA = 'mana-produced'
ACTIVATE = 'ability-activated'
LAND = 'land-enters-battlefield'
COUNTER = 'counter-placed'
CASES = [
    ('a', 'Treasure', [TAP, SAC, MANA]),
    ('b', 'Food', [TAP, SAC, 'lifegain']),
    ('c', 'Gold', [SAC, MANA]),
    ('d', 'Walker', []),
    ('e', 'Shard', [SAC, 'scry', DRAW]),
    ('f', 'Clue', [SAC, DRAW]),
    ('g', 'Blood', [TAP, 'discard', SAC, DRAW]),
    ('h', 'Powerstone', [TAP, MANA]),
    ('i', 'Incubator', [ACTIVATE]),
    *((letter, f'{name} Role', []) for letter, name in ROLES.items()),
    ('s', 'Map', [TAP, SAC, ACTIVATE]),
    ('t', 'Junk', [TAP, SAC, 'card-exiled']),
    ('u', 'Lander', [TAP, SAC, LAND]),
    ('v', 'Mutagen', [TAP, SAC, COUNTER]),
    ('w', 'Vibranium', [TAP, MANA]),
    ('x', 'Heartwood', [TAP, MANA, MANA]),
]


def create(name, **fields):
    types = {
        'Walker': 'Creature — Zombie',
        'Shard': 'Enchantment — Shard',
        **{f'{role} Role': 'Enchantment — Aura Role' for role in ROLES.values()},
    }
    out = end('token-created', 'created', token_type=types.get(name, f'Artifact — {name}'), **fields)
    return {'line': 1, 'effects': [{'output': out, 'rule': name.lower().replace(' ', '-'), 'quantity': 1}]}


@pytest.mark.parametrize('letter,name,events', CASES)
def test_static_definition_through_public_reader(tmp_path, letter, name, events):
    maker = card('Source', 'Sorcery', f'Create a {name} token.')
    spec = create(name)
    author = Author(Source=[spec])
    graph = read(tmp_path, [maker], author)
    assert graph == read(tmp_path, [maker], author) and author.calls == 1
    (token,) = graph.tokens
    (definition,) = graph.token_cards
    assert token.card_id == definition.card_id
    assert token.type_line == definition.type_line == spec['effects'][0]['output']['token_type']
    assert token.rules == definition.rules == (f'111.10{letter}',)
    assert definition.colors is not None and token.colors == definition.colors
    assert set(definition.colors) == {'Walker': {'B'}, 'Heartwood': {'R', 'G'}}.get(name, set())
    assert definition.matches('mv=0')
    partial = letter in ROLES or name in ('Incubator', 'Map', 'Junk')
    assert graph.incomplete == ((0,) if partial else ())
    assert bool(definition.unsupported) == partial
    held = [a for a in graph.abilities if a.holder == token.maker]
    assert [p.event for a in held if (p := a.output or a.activation)] == events
    assert [a.activation.event for a in held if a.activation] == [e for e in events if e == ACTIVATE]
    if events:
        assert {a.payment_id for a in held} == {(token.maker, 1)}
        assert all(a.kind == 'activated' and a.cost for a in held)
    if letter in ROLES:
        assert token.name == definition.name == ROLES[letter]
        assert definition.carries('keyword:enchant AND type:Role') and definition.matches('t:aura')
        assert not definition.carries('keyword:trample OR keyword:ward')
    if name == 'Walker':
        assert token.name == definition.name == 'Walker'
        assert definition.matches('t:zombie c:b pow=2 tou=2')
    if name == 'Incubator':
        assert definition.matches('t:artifact -t:creature')
        assert held[0].cost and held[0].cost.mana == '{2}'
    if name == 'Shard':
        assert definition.carries('type:Shard')
        assert held[0].cost and held[0].cost.mana == '{2}' and not held[0].cost.tap
    if name == 'Blood':
        assert held[-1].cost and held[-1].cost.mana == '{1}' and held[-1].cost.discard
        assert held[-1].quantity == 1
    if name in ('Map', 'Junk', 'Mutagen'):
        assert all(any('sorcery' in c.lower() for c in a.conditions) for a in held)
    if name == 'Junk':
        assert held[-1].output and held[-1].output.origin == 'library'
    if name == 'Heartwood':
        assert definition.matches('c:r c:g')
        assert {(a.mode, a.production.symbol) for a in held if a.production} == {('red', 'R'), ('green', 'G')}
        assert all(a.is_mana_ability and (not a.production or a.conditions) for a in held)


def test_all_predefined_names_and_roles_remain_distinct(tmp_path):
    cards = [card(name, 'Sorcery', f'Create a {name} token.') for _, name, _ in CASES]
    author = Author(**{name: [create(name)] for _, name, _ in CASES})
    graph = read(tmp_path, cards, author)
    assert len(graph.token_cards) == len({t.card_id for t in graph.tokens}) == 22
    assert {r for d in definitions().values() for r in d.clauses if r.startswith('111.10')} == {
        f'111.10{x}' for x in 'abcdefghijkmnpqrstuvwx'
    }


@pytest.mark.parametrize('name,colors', [('Walker', []), ('Heartwood', ['G']), ('Lander', ['R'])])
def test_conflicting_printed_color_never_rewrites_a_definition(tmp_path, name, colors):
    with pytest.raises(ValueError, match='characteristics'):
        read(
            tmp_path,
            [card('Source', 'Sorcery', f'Create a {name} token.')],
            Author(Source=[create(name, token_colors=colors)]),
        )


def test_tapped_search_and_targeted_counter_bind_only_eligible_cards(tmp_path):
    deck = [
        card('Rocket', 'Sorcery', 'Create a Lander token.'),
        card('Lab', 'Sorcery', 'Create a Mutagen token.'),
        card(
            'Observer',
            'Creature',
            'Whenever a land enters tapped, draw a card.\nWhenever you put a counter on a creature, draw a card.',
        ),
        card('Forest', 'Basic Land — Forest'),
        card('Nonbasic', 'Land'),
    ]
    draw = end(DRAW, 'player')
    land = end(LAND, 'any', 't:land', origin='library', guards=[{'bind': {'tapped': True}}])
    counter = end(COUNTER, 'any', 't:creature', guards=[{'bind': {'counter_kind': '+1/+1'}}])
    author = Author(
        Rocket=[create('Lander')],
        Lab=[create('Mutagen')],
        Observer=[action(draw, trigger=land), action(draw, line=2, trigger=counter)],
    )
    graph = read(tmp_path, deck, author)
    assert {(p.source.rule, p.subject) for p in graph.paths if p.source.holder} == {
        ('lander', 'Forest'),
        ('mutagen', 'Observer'),
    }
    assert not any(p.source.holder for p in read(tmp_path, [*deck[:3], deck[-1]], author).paths if p.event == LAND)
