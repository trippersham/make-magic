"""Exercise a compound activation through extraction, cache replay and direct Event joins."""

import json

import pytest

from pipeline.transforms.strategy.tests.test_instructions import Author, action, card, end, read

PRICE = "{T}, Remove a charge counter from this artifact and return it to its owner's hand"
COST = {'tap': True, 'remove_counter': 'charge', 'return_permanent': 't:artifact'}
PAYMENTS = ('became-tapped', 'counter-removed', 'permanent-returned')


def graph_for(tmp_path, partial, cost, price=PRICE, *, counter=None):
    class Replay(Author):
        def synthesize(self, prompt):
            answer = json.loads(super().synthesize(prompt))
            if partial and json.loads(prompt.splitlines()[-1])['name'] == 'Source':
                answer['unsupported'] = [1]
            return json.dumps(answer)

    cards = [
        card('Source', 'Artifact', f'{price}: Take an extra turn after this one.'),
        card('Other', 'Artifact'),
        card('Watcher', 'Enchantment', "Whenever an artifact is returned to its owner's hand, draw a card."),
        card('Removal', 'Enchantment', f'Whenever {counter or "a"} counter is removed from an artifact, draw a card.'),
    ]
    paid = action(end('extra-turn', 'player'), kind='activated' if cost else None, cost=cost)
    if cost != COST and price == PRICE:
        paid['conditions'] = [PRICE]
    draw = end('draw-a-card', 'player')
    guards = [{'bind': {'counter_kind': counter.split()[-1]}}] if counter else []
    author = Replay(
        Source=[paid],
        Watcher=[action(draw, trigger=end('permanent-returned', 'any', 't:artifact'))],
        Removal=[action(draw, trigger=end('counter-removed', 'any', 't:artifact', guards=guards))],
    )
    graph = read(tmp_path, cards, author)
    assert read(tmp_path, cards, author) == graph and author.calls == 3
    return graph


@pytest.mark.parametrize('partial', [True, False])
def test_only_the_holder_pays_the_whole_activation(tmp_path, partial):
    graph = graph_for(tmp_path, partial, COST)
    assert (0 in graph.incomplete) == partial
    rows = [a for a in graph.abilities if a.position == 0 and a.output and a.output.event in (*PAYMENTS, 'extra-turn')]
    assert sorted(a.output.event for a in rows if a.output) == sorted([*PAYMENTS, 'extra-turn'])
    assert {a.payment_id for a in rows} == {a.action_id for a in rows} == {(0, 1)}
    assert all(a.cost and a.cost.model_dump(exclude_defaults=True) == COST for a in rows)
    for a in rows:
        assert a.output
        if a.output.event in PAYMENTS:
            assert a.output.subject == 'self' and a.output.actor == 'you'
        if a.output.event == 'permanent-returned':
            assert a.output.origin == 'battlefield' and a.output.fragment == 't:artifact'
    assert sorted((p.event, p.position) for p in graph.paths if p.source.position == 0 and p.event in PAYMENTS) == [
        ('counter-removed', 0),
        ('permanent-returned', 0),
    ]


@pytest.mark.parametrize('partial', [True, False])
@pytest.mark.parametrize(
    'change',
    [
        {'tap': False},
        {'remove_counter': None},
        {'remove_counter': 'age'},
        {'remove_counter': 'charg'},
        {'return_permanent': None},
        {'return_permanent': ''},
        {'return_permanent': 't:creature'},
        {'life': 1},
    ],
)
def test_prose_cannot_supply_a_missing_or_altered_payment(tmp_path, partial, change):
    graph = graph_for(tmp_path, partial, {**COST, **change})
    assert not any(a.position == 0 for a in graph.abilities)
    assert not any(p.source.position == 0 for p in graph.paths)
    assert 0 in graph.incomplete


@pytest.mark.parametrize('partial', [True, False])
@pytest.mark.parametrize(
    'price',
    [
        PRICE.replace('this artifact', 'another artifact'),
        PRICE.replace('return it', 'return another artifact'),
        PRICE.replace("its owner's hand", 'your hand'),
        PRICE.replace('a charge counter', 'two charge counters'),
        PRICE.partition(' and ')[0],
    ],
)
def test_only_the_printed_joint_price_supports_self_return(tmp_path, partial, price):
    graph = graph_for(tmp_path, partial, COST, price)
    assert not any(a.position == 0 for a in graph.abilities)


@pytest.mark.parametrize('partial', [True, False])
@pytest.mark.parametrize(
    ('price', 'cost', 'subjects'),
    [
        ('Remove a +1/+1 counter from this artifact', {'remove_counter': '+1/+1'}, {'counter-removed': {0}}),
        ("Return this artifact to its owner's hand", {'return_permanent': 't:artifact'}, {'permanent-returned': {0}}),
        (
            "Return an artifact you control to its owner's hand",
            {'return_permanent': 't:artifact'},
            {'permanent-returned': {0, 1}},
        ),
        (
            PRICE.replace(' and return it', ', Return another artifact you control'),
            COST,
            {'counter-removed': {0}, 'permanent-returned': {1}},
        ),
        (
            PRICE.replace('return it', 'return an artifact you control'),
            COST,
            {'counter-removed': {0}, 'permanent-returned': {0, 1}},
        ),
    ],
)
def test_payment_clauses_bind_independently(tmp_path, partial, price, cost, subjects):
    graph = graph_for(tmp_path, partial, cost, price)
    assert sorted((p.event, p.position) for p in graph.paths if p.source.position == 0) == sorted(
        (event, pos) for event, positions in subjects.items() for pos in positions
    )
    assert any(a.position == 0 and a.output and a.output.event == 'extra-turn' for a in graph.abilities)
    assert all(a.payment_id == a.action_id == (0, 1) for a in graph.abilities if a.position == 0)


@pytest.mark.parametrize('partial', [True, False])
@pytest.mark.parametrize(
    ('price', 'cost'),
    [
        (PRICE, None),
        ("Return it to its owner's hand", {'return_permanent': 't:artifact'}),
        (PRICE.replace(' and return', ', Return'), COST),
        (PRICE.replace(' and return', ', Pay 1 life and return'), dict(COST, life=1)),
        (
            PRICE.replace(' and return', ', Tap an artifact you control and return'),
            dict(COST, tap_permanent='t:artifact'),
        ),
        ('Remove a charge counter from this artifact', {'remove_counter': 'charg'}),
    ],
)
def test_no_implicit_holder_or_payment_from_an_unrelated_clause(tmp_path, partial, price, cost):
    graph = graph_for(tmp_path, partial, cost, price)
    assert not any(a.position == 0 for a in graph.abilities)


@pytest.mark.parametrize('holder', ['Vela', 'Vela, Tide Keeper', 'Vel', 'Velaa', 'someone', 'another creature'])
def test_counter_payment_checks_the_actual_printed_name(tmp_path, holder):
    name = 'Vela, Tide Keeper'
    text = f'{{T}}, Remove a +1/+1 counter from {holder}: Draw a card.'
    cost = {'tap': True, 'remove_counter': '+1/+1'}
    paid = action(end('draw-a-card', 'player'), kind='activated', cost=cost)
    cards = [card(name, 'Legendary Creature', text)]
    author = Author(**{name: [paid]})
    graph = read(tmp_path, cards, author)
    assert read(tmp_path, cards, author) == graph and author.calls == 1
    if holder not in ('Vela', name):
        assert not graph.abilities and graph.incomplete == (0,)
        return
    assert not graph.incomplete
    assert sorted(a.output.event for a in graph.abilities if a.output) == [
        'became-tapped',
        'counter-removed',
        'draw-a-card',
    ]
    assert all(a.payment_id == (0, 1) and a.cost and a.cost.remove_counter == '+1/+1' for a in graph.abilities)


@pytest.mark.parametrize('fragment', ['t:artifact', 't:land', '', None])
def test_counted_return_preserves_mana_and_the_selection(tmp_path, fragment):
    requirement = "Return two artifacts you control to their owner's hand"
    text = f'{{2}}{{U}}, {requirement}: Return this card from your graveyard to your hand.'
    result = end('recursion-from-graveyard', 'self', origin='graveyard', destination='hand')
    cost = {'mana': '{2}{U}', 'return_permanent': fragment}
    paid = action(result, kind='activated', cost=cost, conditions=[requirement])
    listener = action(end('draw-a-card', 'player'), trigger=end('permanent-returned', 'any'))
    cards = [
        card('Source', 'Creature', text),
        card('First', 'Artifact'),
        card('Second', 'Artifact'),
        card('Wrong', 'Land'),
        card('Watch', 'Enchantment', "Whenever a permanent is returned to its owner's hand, draw a card."),
    ]
    graph = read(tmp_path, cards, Author(Source=[paid], Watch=[listener]))
    rows = [a for a in graph.abilities if a.position == 0]
    if fragment != 't:artifact':
        assert not rows and not graph.paths
        return
    assert not graph.incomplete
    assert all(
        a.cost and a.cost.mana == '{2}{U}' and a.payment_id == (0, 1) and requirement in a.conditions for a in rows
    )
    assert [p.position for p in graph.paths if p.event == 'permanent-returned'] == [1, 2]
    (returned,) = [a for a in rows if a.output and a.output.event == 'permanent-returned']
    assert returned.quantity == 2 and returned.output and returned.output.subject == 'deck'
    assert any(a.output and a.output.event == 'recursion-from-graveyard' and a.output.subject == 'self' for a in rows)


@pytest.mark.parametrize(('counter', 'matched'), [('a charge', True), ('an age', False)])
def test_counter_payment_supplies_the_removed_kind_to_listeners(tmp_path, counter, matched):
    graph = graph_for(tmp_path, False, COST, counter=counter)
    assert any(p.event == 'counter-removed' and p.position == 0 for p in graph.paths) is matched
    assert not any(p.event == 'counter-removed' for p in graph.unresolved)
