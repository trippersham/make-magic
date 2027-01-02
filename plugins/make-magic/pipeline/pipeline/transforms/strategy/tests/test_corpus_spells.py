"""Exercise spell options through extraction, cache replay and the conditional graph."""

import pytest

from pipeline.transforms.strategy.tests.test_additional_costs import spree
from pipeline.transforms.strategy.tests.test_instructions import Author, action, card, end, read


def keyword(term, clause, line=1):
    return {'line': line, 'keyword': {'name': term.lower(), 'clause': clause}}


# Each receipt has a different unsupported neighbor. Use actual price punctuation
# so that a comma inside a receipt cannot be mistaken for a keyword separator.
CASES = [
    ('Aftermath', 'Aftermath', 'Aftermath {2}', 'spell-cast', None, 'graveyard'),
    ('Affinity', 'Affinity for artifacts', 'Affinity for', 'property:discount-per-artifact', None, 'you control'),
    ('Bestow', 'Bestow {2}{W}{W}', 'Bestow', 'property:cast-as-aura', '{2}{W}{W}', 'creature'),
    ('Blitz', 'Blitz {1}{R}', 'Blitz {T}', 'permanent-sacrificed', None, 'next end step'),
    ('Compleated', 'Compleated', 'Compleated 2', 'counter-modified', None, 'loyalty'),
    ('Convoke', 'Convoke', 'Convoke {2}', 'became-tapped', None, 'color'),
    ('Dash', 'Dash {1}{R}', 'Dash {1} and {R}', 'permanent-returned', None, 'next end step'),
    ('Delve', 'Delve', 'Delve 3', 'card-exiled', None, 'generic'),
    ('Disturb', 'Disturb {1}{W}', 'Disturb {Q}', 'spell-cast', '{1}{W}', 'transformed'),
    (
        'Escape',
        'Escape—{W}, Exile two other cards from your graveyard.',
        'Escape—{W}, Exile two cards from your graveyard.',
        'spell-cast',
        '{W}',
        'graveyard',
    ),
    ('Evoke', 'Evoke {G}{U}', 'Evoke—Exile a card.', 'spell-cast', '{G}{U}', 'evoke'),
    ('Flashback', 'Flashback {2}{R}', 'Flashback—Sacrifice.', 'spell-cast', '{2}{R}', 'graveyard'),
    ('Foretell', 'Foretell {R}', 'Foretell {T}', 'spell-cast', '{R}', 'later turn'),
    ('Gift', 'Gift a card', 'Gift a creature', 'draw-a-card', None, 'opponent'),
    ('Improvise', 'Improvise', 'Improvise {1}', 'became-tapped', None, 'generic'),
    ('Jump-start', 'Jump-start', 'Jump-start {1}', 'spell-cast', None, 'graveyard'),
    ('Kicker', 'Kicker {4}', 'Kicker {4} and/or', 'spell-cast', '{4}', 'additional'),
    ('Miracle', 'Miracle {1}{R}', 'Miracle {Q}', 'spell-cast', '{1}{R}', 'first card'),
    ('Multikicker', 'Multikicker {2}', 'Multikicker 2', 'spell-cast', '{2}', 'any number'),
    ('Offspring', 'Offspring {2}', 'Offspring {T}', 'token-created', '{2}', 'copy'),
    ('Overload', 'Overload {6}{U}', 'Overload 6U', 'spell-cast', '{6}{U}', 'each'),
    ('Plot', 'Plot {3}{R}', 'Plot {3}{T}', 'card-exiled', '{3}{R}', 'main phase'),
    ('Prototype', 'Prototype {2}{G} — 1/3', 'Prototype {2}{G} — 1/', 'property:cast-prototyped', '{2}{G}', '1/3'),
    ('Rebound', 'Rebound', 'Rebound {2}', 'spell-cast', None, 'next upkeep'),
    ('Replicate', 'Replicate {2}', 'Replicate—Tap a Horror.', 'spell-copied', '{2}', 'each time'),
    ('Spectacle', 'Spectacle {R}', 'Spectacle', 'spell-cast', '{R}', 'opponent lost life'),
    ('Suspend', 'Suspend 2—{G}', 'Suspend 0—{G}', 'counter-placed', '{G}', 'time counter'),
    ('Undaunted', 'Undaunted', 'Undaunted 1', 'property:discount-per-opponent', None, 'opponent'),
    ('Warp', 'Warp {W}', 'Warp {T}', 'spell-cast', '{W}', 'hand'),
    ('Web-slinging', 'Web-slinging {2}{G}', 'Web-slinging {2}+', 'permanent-returned', '{2}{G}', 'tapped'),
]


def source_type(term):
    if term in {'Blitz', 'Dash', 'Disturb', 'Escape', 'Evoke', 'Offspring', 'Warp', 'Web-slinging'}:
        return 'Creature'
    return {'Bestow': 'Enchantment Creature', 'Prototype': 'Artifact Creature', 'Compleated': 'Planeswalker'}.get(
        term, 'Sorcery'
    )


@pytest.mark.parametrize('term,clause,neighbor,outlet,mana,detail', CASES, ids=[row[0] for row in CASES])
def test_spell_options(tmp_path, term, clause, neighbor, outlet, mana, detail):
    """Check the graph result, the price and a term-specific limitation together."""
    cards = [card('Source', source_type(term), clause)]
    author = Author(Source=[keyword(term, clause)])
    graph = read(tmp_path, cards, author)
    assert not graph.incomplete
    if outlet.startswith('property:'):
        branches = graph.with_property(outlet.split(':')[1], position=0)
        assert not graph.with_property(outlet.split(':')[1], position=1)
    else:
        branches = [b for b in graph.abilities if b.output and b.output.event == outlet]
    assert any(
        (b.cost.mana if b.cost else None) == mana
        and b.keyword_rule == term.lower()
        and detail in ' '.join(b.conditions).lower()
        for b in branches
    )
    assert read(tmp_path, cards, author) == graph and author.calls == 1
    with pytest.raises(ValueError):
        read(
            tmp_path / 'invalid',
            [card('Source', source_type(term), neighbor)],
            Author(Source=[keyword(term, neighbor)]),
        )


def offspring(source, fragment):
    from pipeline.transforms.strategy.keyword_rules import KeywordUse
    from pipeline.transforms.strategy.tests.test_ability_compiler import BASE, archived_packet, graph, watcher

    use = KeywordUse(name='offspring', clause='Offspring {2}')
    maker = (source, archived_packet(keywords=[dict(BASE, keyword=use.model_dump())]))
    return graph(maker, watcher('creature-enters-battlefield', token=True, fragment=fragment))


@pytest.mark.parametrize(
    'name,types,cost,mv,color,power,toughness,match,miss',
    [
        ('Warren Warleader', 'Rabbit Knight', '{2}{W}{W}', 4, 'W', '4', '4', 't:rabbit t:knight', 't:lizard'),
        ('Iridescent Vinelasher', 'Lizard Assassin', '{B}', 1, 'B', '1', '2', 't:lizard t:assassin', 't:rabbit'),
    ],
    ids=['warleader', 'vinelasher'],
)
def test_offspring_entry_uses_the_paid_creatures_types(name, types, cost, mv, color, power, toughness, match, miss):
    source = card(
        name, f'Creature — {types}', 'Offspring {2}', mana_cost=cost, colors=[color], power=power, toughness=toughness
    )
    source['cmc'] = mv
    result = offspring(source, match)
    assert not result.incomplete
    (token,) = result.tokens
    (entry,) = [p for p in result.paths if p.source.key == token.maker]
    assert entry.participant == ('token', token.maker) and entry.position is None
    assert entry.source.cost and entry.source.cost.mana == '{2}' and entry.source.payment_id
    assert token.original == 0 and (token.power, token.toughness) == (1, 1)
    assert (token.colors, token.mana_cost, token.mana_value) == ((color,), cost, mv)
    excluded = offspring(source, miss)
    assert not any(p.source.key == token.maker for p in (*excluded.paths, *excluded.unresolved))


def test_offspring_missing_type_cannot_prove_a_negated_filter():
    result = offspring(card('Unknown', '', 'Offspring {2}'), '-t:rabbit')
    assert result.incomplete == (0,)
    assert not result.tokens and not result.paths


def test_kicked_is_a_condition_on_the_linked_effect(tmp_path):
    text = 'Kicker {4}\nThis spell deals 2 damage to any target. If this spell was kicked, it deals 4 damage instead.'
    effect = action(end('damage-dealt', 'player', actor='opponent', amount=2), line=2)
    effect['effects'][0]['conditions'] = ['If this spell was not kicked.']
    effect['effects'].append(
        {
            'output': end('damage-dealt', 'player', actor='opponent', amount=4),
            'conditions': ['If this spell was kicked.'],
        }
    )
    cards = [card('Source', 'Instant', text)]
    graph = read(tmp_path, cards, Author(Source=[keyword('Kicker', 'Kicker {4}'), effect]))
    assert {(b.output.amount, b.conditions) for b in graph.abilities if b.line == 2 and b.output} == {
        (2, ('If this spell was not kicked.',)),
        (4, ('If this spell was kicked.',)),
    }
    with pytest.raises(ValueError):
        read(
            tmp_path / 'reference', [card('Source', 'Instant', 'Kicked')], Author(Source=[keyword('Kicked', 'Kicked')])
        )


def test_spree_keeps_its_mode_prices(tmp_path):
    text = 'Spree\n+ {1} — Draw a card.\n+ {2} — Scry 1.'
    modes = spree(('draw', '{1}', end('draw-a-card', 'player')), ('look', '{2}', end('scry', 'player')))
    graph = read(tmp_path, [card('Source', 'Instant', text, mana_cost='{R}')], Author(Source=[modes]))
    assert graph.casting_cost(0, ['draw', 'look']).total_mana == 4
    with pytest.raises(ValueError):
        graph.casting_cost(0, [])


@pytest.mark.parametrize(
    'term,clause,zone,other',
    [
        ('Aftermath', 'Aftermath', 'graveyard', 'exile'),
        ('Jump-start', 'Jump-start', 'graveyard', 'hand'),
        ('Flashback', 'Flashback—{1}{U}, Pay 3 life.', 'graveyard', 'hand'),
        ('Escape', 'Escape—{3}{B}, Exile five other cards from your graveyard.', 'graveyard', 'exile'),
        ('Disturb', 'Disturb {1}{W}', 'graveyard', 'hand'),
        ('Foretell', 'Foretell {R}', 'exile', 'hand'),
        ('Plot', 'Plot {3}{R}', 'exile', 'graveyard'),
        ('Rebound', 'Rebound', 'exile', 'hand'),
        ('Suspend', 'Suspend 7—{1}{B}', 'exile', 'graveyard'),
        ('Warp', 'Warp {W}', 'exile', 'graveyard'),
    ],
)
def test_zone_permissions_reach_only_matching_listeners(tmp_path, term, clause, zone, other):
    def listener(origin):
        return action(end('lifegain', 'player'), trigger=end('spell-cast', 'any', origin=origin))

    cards = [
        card('Source', source_type(term), clause),
        card('Match', 'Enchantment', f'Whenever you cast a spell from {zone}, you gain 1 life.'),
        card('Miss', 'Enchantment', f'Whenever you cast a spell from {other}, you gain 1 life.'),
    ]
    author = Author(Source=[keyword(term, clause)], Match=[listener(zone)], Miss=[listener(other)])
    graph = read(tmp_path, cards, author)
    paths = [p for p in graph.paths if p.source.keyword_rule and p.event == 'spell-cast']
    assert [(p.subject, p.target.card, p.producer.origin) for p in paths] == [('Source', 'Match', zone)]
    cast = paths[0].source
    if term in {'Aftermath', 'Jump-start', 'Flashback'}:
        (exile,) = (a for a in graph.abilities if a.output and a.output.event == 'card-exiled')
        assert exile.output and exile.output.origin == 'stack' and exile.output.subject == 'self'
        assert exile.cost is None and exile.action_id != cast.action_id
    if term == 'Jump-start':
        assert cast.cost and cast.cost.discard == 1
    if term == 'Flashback':
        assert cast.cost and cast.cost.life == 3 and cast.cost.mana == '{1}{U}'
        assert any(
            a.output and a.output.event == 'life-loss-drain' and a.payment_id == cast.payment_id
            for a in graph.abilities
        )
    if term == 'Escape':
        assert cast.cost and cast.cost.exile_count == 5
    if term in {'Foretell', 'Plot', 'Suspend', 'Warp', 'Rebound'}:
        (exile,) = (a for a in graph.abilities if a.output and a.output.event == 'card-exiled')
        assert exile.action_id != cast.action_id and exile.source_id == cast.source_id
        if term in {'Foretell', 'Plot', 'Suspend'}:
            assert exile.cost and exile.cost.exile_self_from_hand
            assert exile.cost.mana == {'Foretell': '{2}', 'Plot': '{3}{R}', 'Suspend': '{1}{B}'}[term]
        if term == 'Foretell':
            assert cast.cost and cast.cost.mana == '{R}' and not cast.cost.exile_self_from_hand
        else:
            assert cast.cost is None
        if term == 'Suspend':
            assert any(a.quantity == 7 and a.payment_id == exile.payment_id for a in graph.abilities)
            assert cast.trigger and cast.trigger.event == 'counter-removed' and cast.trigger.subject == 'self'


@pytest.mark.parametrize(
    'term,clause,event,eligible,wrong',
    [
        ('Improvise', 'Improvise', 'became-tapped', 'Artifact', 'Creature'),
        ('Convoke', 'Convoke', 'became-tapped', 'Creature', 'Artifact'),
        ('Web-slinging', 'Web-slinging {2}{G}', 'permanent-returned', 'Creature', 'Land'),
        ('Flashback', 'Flashback—Sacrifice three creatures.', 'permanent-sacrificed', 'Creature', 'Artifact'),
        (
            'Replicate',
            'Replicate—Tap an untapped Horror you control.',
            'became-tapped',
            'Creature — Horror',
            'Creature — Elf',
        ),
    ],
)
def test_cast_payment_selects_a_qualifying_permanent(tmp_path, term, clause, event, eligible, wrong):
    change = {
        'became-tapped': 'becomes tapped',
        'permanent-sacrificed': 'is sacrificed',
        'permanent-returned': "is returned to its owner's hand",
    }[event]
    cards = [
        card('Source', source_type(term), clause),
        card('Match', eligible),
        card('Miss', wrong),
        card('Listener', 'Enchantment', f'Whenever a permanent you control {change}, draw a card.'),
    ]
    author = Author(
        Source=[keyword(term, clause)], Listener=[action(end('draw-a-card', 'player'), trigger=end(event, 'any'))]
    )
    graph = read(tmp_path, cards, author)
    paths = [p for p in graph.paths if p.event == event and p.source.keyword_rule]
    assert [p.subject for p in paths] == ['Match']
    payment = paths[0].source
    assert payment.cost and payment.payment_id
    result = 'spell-copied' if term == 'Replicate' else 'spell-cast'
    assert any(a.payment_id == payment.payment_id and a.output and a.output.event == result for a in graph.abilities)
    if term == 'Flashback':
        assert payment.cost.sacrifice_count == 3


@pytest.mark.parametrize(
    'term,clause,zone,eligible',
    [
        ('Evoke', 'Evoke—Exile a white card from your hand.', 'hand', ['White']),
        ('Escape', 'Escape—{W}, Exile two other cards from your graveyard.', 'graveyard', ['Blue', 'White']),
        ('Delve', 'Delve', 'graveyard', ['Blue', 'White']),
    ],
)
def test_exile_payments_exclude_the_spell_itself(tmp_path, term, clause, zone, eligible):
    cards = [
        card('Source', source_type(term), clause, colors=['W']),
        card('Blue', 'Instant', colors=['U']),
        card('White', 'Instant', colors=['W']),
    ]
    listener = card(
        'Listener', 'Enchantment', f'Whenever you exile an instant, sorcery or creature from your {zone}, draw a card.'
    )
    port = end('card-exiled', 'any', 't:instant or t:creature or t:sorcery', origin=zone)
    author = Author(Source=[keyword(term, clause)], Listener=[action(end('draw-a-card', 'player'), trigger=port)])
    graph = read(tmp_path, [*cards, listener], author)
    assert sorted(p.subject for p in graph.paths if p.event == 'card-exiled') == eligible
    if term == 'Evoke':
        (sacrifice,) = (a for a in graph.abilities if a.output and a.output.event == 'permanent-sacrificed')
        assert sacrifice.trigger and sacrifice.trigger.subject == 'self' and sacrifice.trigger.is_battlefield_entry
        assert sacrifice.cost is None


def test_blitz_draw_needs_the_paid_creatures_own_death(tmp_path):
    cards = [
        card('Source', 'Creature', 'Blitz {1}{R}'),
        card('Other', 'Creature', 'Sacrifice this creature: You gain 1 life.'),
    ]
    other = action(end('lifegain', 'player'), kind='activated', cost={'sacrifice_self': True})
    graph = read(tmp_path, cards, Author(Source=[keyword('Blitz', 'Blitz {1}{R}')], Other=[other]))
    (matched,) = [p for p in graph.paths if p.event == 'permanent-dies']
    assert matched.subject == 'Source' and matched.source.kind == 'delayed'
    assert matched.target.output and matched.target.output.event == 'draw-a-card'
    assert matched.target.cost is None and matched.source.cost is None


def test_miracle_reveal_requires_first_draw_and_same_card(tmp_path):
    cards = [
        card('Source', 'Sorcery', 'Miracle {1}{R}'),
        card('First', 'Instant', 'Draw a card.'),
        card('Second', 'Instant', 'Draw a card.'),
    ]
    graph = read(
        tmp_path,
        cards,
        Author(
            Source=[keyword('Miracle', 'Miracle {1}{R}')],
            First=[action(end('draw-a-card', 'player', ordinal=1))],
            Second=[action(end('draw-a-card', 'player', ordinal=2))],
        ),
    )
    (matched,) = [p for p in graph.paths if p.event == 'draw-a-card']
    assert matched.source.card == 'First'
    (reveal,) = graph.downstream(matched)
    assert reveal.event == 'card-revealed' and reveal.subject == 'Source'
    assert reveal.target.output and reveal.target.output.event == 'spell-cast'


def test_grant_cannot_supply_the_grantors_own_cast(tmp_path):
    text = 'Nonartifact spells you cast have improvise.'
    cards = [card('Source', 'Artifact', text)]
    grant = action(end('ability-granted', 'deck', '-t:artifact -t:land', granted_keyword='improvise'))
    graph = read(tmp_path, cards, Author(Source=[grant]))
    assert [a.output.event for a in graph.abilities if a.output] == ['ability-granted']
    with pytest.raises(ValueError):
        read(tmp_path / 'grant', cards, Author(Source=[keyword('Improvise', 'improvise')]))


@pytest.mark.parametrize(
    'clause,slug,expected',
    [
        ('Affinity for artifacts', 'discount-per-artifact', [1, 0, 0, 0]),
        ('Affinity for tokens', 'discount-per-token', [0, 1, 0, 0]),
        ('Undaunted', 'discount-per-opponent', [0, 0, 0, 1]),
    ],
)
def test_discount_counts_only_eligible_witnesses(tmp_path, clause, slug, expected):
    from pipeline.transforms.strategy.corpus_spells import generic_discount

    cards = [card('Source', 'Artifact', clause)]
    graph = read(tmp_path, cards, Author(Source=[keyword(clause.split()[0], clause)]))
    (discount,) = graph.with_property(slug, position=0)
    assert [
        generic_discount(discount, {'type_line': 'Artifact'}, actor='you', token=False),
        generic_discount(discount, {'type_line': 'Creature'}, actor='you', token=True),
        generic_discount(discount, {'type_line': 'Artifact'}, actor='opponent', token=True),
        generic_discount(discount, None, actor='opponent'),
    ] == expected


@pytest.mark.parametrize(
    'term,clause,slug,fragment,miss',
    [
        ('Bestow', 'Bestow {2}{W}{W}', 'cast-as-aura', 't:aura t:enchantment', 't:creature'),
        ('Prototype', 'Prototype {2}{G} — 1/3', 'cast-prototyped', 'pow=1 tou=3 mv=3 c:g', 'mv=7'),
    ],
)
def test_alternative_characteristics_do_not_leak_into_normal_casts(tmp_path, term, clause, slug, fragment, miss):
    from pipeline.transforms.strategy.corpus_spells import casting_face
    from pipeline.transforms.strategy.fragments import compile_fragment

    source = card('Source', source_type(term), clause, colors=[], power='5', toughness='6', mana_cost='{7}')
    source['cmc'] = 7
    graph = read(tmp_path, [source], Author(Source=[keyword(term, clause)]))
    (option,) = graph.with_property(slug, position=0)
    view = casting_face(option, source)
    assert compile_fragment(fragment)(view) is True
    assert compile_fragment(miss)(view) is False and compile_fragment(miss)(source) is True


def test_flashback_reduction_preserves_the_whole_citation(tmp_path):
    text = (
        'Flashback {7}{R}. This spell costs {X} less to cast this way, where X is the number of creatures you control.'
    )
    cards = [card('Source', 'Sorcery', text + ' (Then exile it.)')]
    graph = read(tmp_path, cards, Author(Source=[keyword('Flashback', text)]))
    (cast,) = [a for a in graph.abilities if a.output and a.output.event == 'spell-cast']
    assert cast.cost and cast.cost.mana == '{7}{R}' and 'number of creatures' in cast.conditions[0]
    with pytest.raises(ValueError):
        read(tmp_path / 'partial', cards, Author(Source=[keyword('Flashback', 'Flashback {7}{R}')]))
