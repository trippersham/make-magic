"""Exercise keyword receipts through source admission, persistence, binding and Event joins."""

import pytest

from pipeline.transforms.strategy.tests.test_instructions import Author, action, card, end, read


def receipt(name, clause):
    return {'line': 1, 'keyword': {'name': name, 'clause': clause}}


def graph(tmp_path, name, clause, *, holder='Creature', text=None, facts=None, **listeners):
    cards = [card('Holder', holder, text or clause, **(facts or {}))]
    answers = {'Holder': [receipt(name, clause)]}
    for key, trigger in listeners.items():
        cards.append(card(key, 'Enchantment', 'Whenever the event occurs, draw a card.'))
        answers[key] = [action(end('draw-a-card', 'player'), trigger=trigger)]
    return read(tmp_path, cards, Author(**answers))


# Each wrong receipt is itself printed. The rule must reject its shape even if the citation matches.
@pytest.mark.parametrize(
    'name,clause,bad,holder,event,subject',
    [
        ('afflict', 'Afflict 3', 'Afflict 0', 'Creature', 'life-loss-drain', 'player'),
        ('backup', 'Backup 2', 'Backup X', 'Creature', 'counter-placed', 'any'),
        ('battle-cry', 'Battle cry', 'Battle cry 2', 'Creature', 'power-toughness-changed', 'any'),
        ('cascade', 'Cascade', 'Cascade 1', 'Sorcery', 'card-exiled', 'any'),
        (
            'cumulative-upkeep',
            'Cumulative upkeep {1}',
            'Cumulative upkeep {T}',
            'Enchantment',
            'permanent-sacrificed',
            'any',
        ),
        ('eternalize', 'Eternalize {5}{G}{G}', 'Eternalize {G}, {T}', 'Creature', 'card-exiled', 'any'),
        ('evolve', 'Evolve', 'Evolve 1', 'Creature', 'creature-evolved', 'any'),
        ('exalted', 'Exalted', 'Exalted 2', 'Creature', 'power-toughness-changed', 'any'),
        ('exploit', 'Exploit', 'Exploit {1}', 'Creature', 'creature-exploited', 'any'),
        ('extort', 'Extort', 'Extort {W}', 'Enchantment', 'lifegain', 'player'),
        ('gravestorm', 'Gravestorm', 'Gravestorm 2', 'Sorcery', 'spell-copied', 'any'),
        ('hideaway', 'Hideaway 4', 'Hideaway', 'Land', 'card-exiled', 'any'),
        (
            'living-weapon',
            'Living weapon',
            'Living weapon 2',
            'Artifact — Equipment',
            'creature-enters-battlefield',
            'any',
        ),
        ('melee', 'Melee', 'Melee 1', 'Creature', 'power-toughness-changed', 'any'),
        ('mentor', 'Mentor', 'Mentor 2', 'Creature', 'counter-placed', 'any'),
        ('mobilize', 'Mobilize 2', 'Mobilize -2', 'Creature', 'creature-enters-battlefield', 'any'),
        ('myriad', 'Myriad', 'Myriad 3', 'Creature', 'creature-enters-battlefield', 'any'),
        ('persist', 'Persist', 'Persist 1', 'Creature', 'creature-enters-battlefield', 'any'),
        ('prowess', 'Prowess', 'Prowess 1', 'Creature', 'power-toughness-changed', 'any'),
        ('storm', 'Storm', 'Storm 2', 'Instant', 'spell-copied', 'any'),
        ('sunburst', 'Sunburst', 'Sunburst 1', 'Artifact', 'counter-placed', 'any'),
        ('toxic', 'Toxic 1', 'Toxic 0', 'Creature', 'poisoned', 'player'),
        ('undying', 'Undying', 'Undying 1', 'Creature', 'creature-enters-battlefield', 'any'),
        ('unearth', 'Unearth {2}{W}', 'Unearth {T}', 'Artifact', 'artifact-enters', 'any'),
        ('ward', 'Ward {2}', 'Ward—Pay X life.', 'Creature', 'spell-countered', 'any'),
        ('station', 'Station', 'Station 8', 'Artifact — Spacecraft', 'counter-placed', 'any'),
        ('scavenge', 'Scavenge {2}{G}', 'Scavenge', 'Creature', 'counter-placed', 'any'),
        ('dredge', 'Dredge 3', 'Dredge X', 'Land', 'recursion-from-graveyard', 'any'),
        ('ascend', 'Ascend', 'Ascend 10', 'Enchantment', 'citys-blessing', 'player'),
    ],
)
def test_keyword_reaches_only_matching_listener(tmp_path, name, clause, bad, holder, event, subject):
    actor = 'opponent' if name in ('afflict', 'toxic', 'ward') else 'you'
    wrong = 'you' if actor == 'opponent' else 'opponent'
    # These targets can be on either side. Use an ineligible object as the control.
    miss = (
        end(event, 'any', 't:land')
        if name in ('backup', 'mentor', 'scavenge', 'battle-cry')
        else end(event, subject, actor=wrong)
    )
    cards = [
        card('Holder', holder, clause, power='3', toughness='3'),
        card('Small', 'Creature', power='1', toughness='1'),
        card('Hit', 'Enchantment', 'Whenever the event occurs, draw a card.'),
        card('Miss', 'Enchantment', 'Whenever the event occurs, draw a card.'),
    ]
    author = Author(
        Holder=[receipt(name, clause)],
        Hit=[action(end('draw-a-card', 'player'), trigger=end(event, subject, actor=actor))],
        Miss=[action(end('draw-a-card', 'player'), trigger=miss)],
    )
    if name == 'ward':
        cards.append(card('Aim', 'Instant', 'Tap target creature.'))
        author.answers['Aim'] = [
            action(
                end('became-target', 'deck', 't:creature', 'opponent', origin='battlefield'), kind='spell', targets=True
            )
        ]
    g = read(tmp_path, cards, author)
    assert not g.incomplete
    assert {p.target.card for p in g.paths if p.source.keyword_rule == name and p.event == event} == {'Hit'}
    with pytest.raises(ValueError):
        graph(tmp_path / 'bad', name, bad, holder=holder)


@pytest.mark.parametrize(
    'name,fee',
    [
        ('ward', 'Discard a card.'),
        ('ward', 'Get five poison counters.'),
        ('ward', 'Sacrifice three nonland permanents.'),
        ('ward', 'Pay 2 life.'),
    ],
)
def test_opponent_can_decline_ward(tmp_path, name, fee):
    clause = 'Ward—' + fee
    g = graph(tmp_path, name, clause)
    (counter,) = [b for b in g.abilities if b.output and b.output.event == 'spell-countered']
    assert counter.trigger and counter.trigger.subject == 'self' and counter.trigger.actor == 'opponent'
    assert not counter.cost and fee in ' '.join(counter.conditions)


@pytest.mark.parametrize('name,kind', [('persist', '-1/-1'), ('undying', '+1/+1')])
def test_return_requires_own_death_without_the_matching_counter(tmp_path, name, kind):
    g = graph(
        tmp_path,
        name,
        name.title(),
        Entry=end('creature-enters-battlefield', 'any', origin='graveyard'),
        Hand=end('creature-enters-battlefield', 'any', origin='hand'),
    )
    assert [(p.target.card, p.subject) for p in g.paths if p.source.keyword_rule] == [('Entry', 'Holder')]
    (counter,) = [b for b in g.abilities if b.counter_kind]
    assert counter.counter_kind == kind and counter.quantity == 1
    assert counter.trigger and counter.trigger.subject == 'self' and counter.trigger.event == 'permanent-dies'
    assert f'no {kind}' in ' '.join(counter.conditions)


@pytest.mark.parametrize(
    'name,restriction', [('storm', 'spell cast before'), ('gravestorm', 'permanent put into a graveyard')]
)
def test_copies_only_the_cast_holder(tmp_path, name, restriction):
    g = graph(
        tmp_path, name, name.title(), holder='Sorcery', Copy=end('spell-copied', 'any'), Cast=end('spell-cast', 'any')
    )
    assert [(p.event, p.subject) for p in g.paths if p.target.keyword_rule] == [('spell-cast', 'Holder')]
    assert [(p.event, p.subject) for p in g.paths if p.source.keyword_rule] == [('spell-copied', 'Holder')]
    assert restriction in ' '.join(g.abilities[0].conditions)


def test_cascade_cast_is_optional_nonland_and_strictly_cheaper(tmp_path):
    cards = [
        card('Caster', 'Instant', 'Cascade') | {'cmc': 3},
        card('Low', 'Sorcery') | {'cmc': 2},
        card('Equal', 'Instant') | {'cmc': 3},
        card('Ground', 'Land'),
        card('Watch', 'Enchantment', 'Whenever you cast a spell from exile, draw a card.') | {'cmc': 4},
    ]
    g = read(
        tmp_path,
        cards,
        Author(
            Caster=[receipt('cascade', 'Cascade')],
            Watch=[action(end('draw-a-card', 'player'), trigger=end('spell-cast', 'any', origin='exile'))],
        ),
    )
    assert [p.subject for p in g.paths if p.target.card == 'Watch'] == ['Low']


def test_attack_subjects_and_relative_stats(tmp_path):
    cards = [
        card('Teacher', 'Creature', 'Mentor', power='3'),
        card('Small', 'Creature', power='2'),
        card('Equal', 'Creature', power='3'),
        card('Watch', 'Enchantment', 'Whenever a creature gets a counter, draw.'),
    ]
    g = read(
        tmp_path,
        cards,
        Author(
            Teacher=[receipt('mentor', 'Mentor')],
            Watch=[action(end('draw-a-card', 'player'), trigger=end('counter-placed', 'any'))],
        ),
    )
    assert [(p.event, p.subject) for p in g.paths] == [('creature-attacks', 'Teacher'), ('counter-placed', 'Small')]


def test_evolve_compares_either_stat_and_excludes_self(tmp_path):
    cards = [
        card('Holder', 'Creature', 'Evolve', power='2', toughness='3'),
        card('Strong', 'Creature', power='3', toughness='1'),
        card('Tall', 'Creature', power='1', toughness='4'),
        card('Equal', 'Creature', power='2', toughness='3'),
    ]
    g = read(tmp_path, cards, Author(Holder=[receipt('evolve', 'Evolve')]))
    assert {p.subject for p in g.paths if p.target.keyword_rule} == {'Strong', 'Tall'}


def test_station_taps_another_creature_only(tmp_path):
    cards = [
        card('Source', 'Artifact Creature — Spacecraft', 'Station'),
        card('Other', 'Creature'),
        card('Watch', 'Artifact', 'Whenever a permanent becomes tapped, draw a card.'),
    ]
    g = read(
        tmp_path,
        cards,
        Author(
            Source=[receipt('station', 'Station')],
            Watch=[action(end('draw-a-card', 'player'), trigger=end('became-tapped', 'any'))],
        ),
    )
    assert [p.subject for p in g.paths] == ['Other']
    (charge,) = [b for b in g.abilities if b.counter_kind == 'charge']
    assert charge.cost and charge.cost.tap_permanent == 't:creature' and charge.quantity is None


def test_extort_cost_shared_by_drain_and_total_gain(tmp_path):
    g = graph(tmp_path, 'extort', 'Extort', holder='Enchantment')
    loss, gain = sorted(g.abilities, key=lambda b: b.output.event if b.output else '')
    assert loss.payment_id and loss.payment_id == gain.payment_id and gain.cost and gain.cost.mana == '{W/B}'
    assert loss.quantity == 1 and gain.quantity is None
    assert loss.output and loss.output.actor == 'opponent' and gain.output and gain.output.actor == 'you'


def test_upkeep_produces_mana_only_for_paid_choice(tmp_path):
    g = graph(tmp_path, 'cumulative-upkeep', 'Cumulative upkeep—Add {R}.', holder='Enchantment')
    age, mana, sacrifice = sorted(g.abilities, key=lambda b: b.output.event if b.output else '')
    assert age.counter_kind == 'age' and age.quantity == 1
    assert mana.production and mana.production.symbol == 'R' and mana.is_mana_ability is False
    assert mana.mode != sacrifice.mode and not sacrifice.cost and not age.cost


def test_prowess_only_noncreature_cast_on_list(tmp_path):
    cards = [
        card('Holder', 'Creature', 'Flying, prowess'),
        card('Spell', 'Instant'),
        card('Body', 'Creature'),
        card('Land', 'Land'),
    ]
    g = read(tmp_path, cards, Author(Holder=[receipt('prowess', 'prowess')]))
    assert [p.subject for p in g.paths] == ['Spell']


@pytest.mark.parametrize(
    'clause,text',
    [
        ('Ward {1}', 'Ward {2}'),
        ('Storm', 'The next spell you cast has storm.'),
        ('Scavenge', 'Each creature card in your graveyard has scavenge.'),
        ('Exalted', 'Clues you control have exalted.'),
    ],
)
def test_grants_and_other_prices_cannot_supply_holder_abilities(tmp_path, clause, text):
    with pytest.raises(ValueError):
        graph(tmp_path, clause.split()[0].lower(), clause, text=text)


@pytest.mark.parametrize(
    'name,clause,mana,exile',
    [
        ('scavenge', 'Scavenge {1}{B}', '{1}{B}', True),
        ('eternalize', 'Eternalize {3}{B}{B}', '{3}{B}{B}', True),
        ('unearth', 'Unearth {R}', '{R}', False),
    ],
)
def test_graveyard_activation_and_its_actual_payment(tmp_path, name, clause, mana, exile):
    g = graph(
        tmp_path,
        name,
        clause,
        holder='Creature — Wizard',
        facts={'power': '3'},
        Graveyard=end('ability-activated', 'any', origin='graveyard'),
        Hand=end('ability-activated', 'any', origin='hand'),
    )
    assert [p.target.card for p in g.paths if p.event == 'ability-activated'] == ['Graveyard']
    rows = [a for a in g.abilities if a.keyword_rule]
    assert len({a.payment_id for a in rows}) == 1 and rows[0].payment_id
    assert all(a.cost and a.cost.mana == mana and a.cost.exile_self_from_graveyard == exile for a in rows)
    (removed,) = [a.output for a in rows if a.output and a.output.event == 'card-exiled']
    assert removed.subject == 'self' and removed.origin == ('graveyard' if exile else 'battlefield')
    if name == 'eternalize':
        (token,) = g.tokens
        assert token.type_line == 'Creature — Wizard Zombie'
        assert (token.power, token.toughness, token.colors, token.mana_value) == (4, 4, ('B',), 0)
    if name == 'scavenge':
        assert [a.quantity for a in rows if a.counter_kind == '+1/+1'] == [3]
    if name == 'unearth':
        assert [a.output.granted_keyword for a in rows if a.output and a.output.event == 'ability-granted'] == ['haste']


def test_scavenge_grant_selects_creature_cards_in_the_graveyard(tmp_path):
    cards = [
        card(
            'Grant',
            'Enchantment',
            'Each creature card in your graveyard has scavenge. The scavenge cost is equal to its mana cost.',
        ),
        card('Body', 'Creature'),
        card('Rock', 'Artifact'),
        card('Watch', 'Enchantment', 'Whenever a card gains an ability, draw a card.'),
    ]
    grant = action(
        end('ability-granted', 'deck', 't:creature', origin='graveyard', granted_keyword='scavenge'),
        conditions=["Each scavenge cost equals that card's mana cost."],
    )
    g = read(
        tmp_path,
        cards,
        Author(
            Grant=[grant],
            Watch=[action(end('draw-a-card', 'player'), trigger=end('ability-granted', 'any', origin='graveyard'))],
        ),
    )
    assert [(p.subject, p.producer.granted_keyword) for p in g.paths] == [('Body', 'scavenge')]
    assert not any(a.cost for a in g.abilities)


def test_repeated_cascade_uses_one_receipt_and_distinct_actions(tmp_path):
    g = graph(tmp_path, 'cascade', 'Cascade', holder='Sorcery', text='Cascade, cascade, cascade, cascade')
    assert len({a.action_id for a in g.abilities if a.keyword_rule == 'cascade'}) == 4
    assert len(g.abilities) == 8


def test_ward_distinguishes_a_spell_from_an_ability(tmp_path):
    g = graph(
        tmp_path,
        'ward',
        'ward {3}',
        text='Flying, ward {3}',
        Spell=end('spell-countered', 'any', actor='opponent', origin='stack'),
        Ability=end('ability-countered', 'any', actor='opponent'),
        Mine=end('spell-countered', 'any', actor='you'),
    )
    # No targeting action in this deck. The two conditional outcomes
    # remain available, without inventing a spell or ability to counter.
    assert not g.paths
    assert {a.mode for a in g.abilities if a.keyword_rule == 'ward' and a.mode} == {'spell', 'ability'}
    assert all('{3}' in ' '.join(a.conditions) and a.cost is None for a in g.abilities if a.keyword_rule == 'ward')


@pytest.mark.parametrize(
    'name,clause,types,power,toughness,colors,tapped,count',
    [
        ('living-weapon', 'Living weapon', 'Creature — Phyrexian Germ', 0, 0, ('B',), None, 1),
        ('myriad', 'Myriad', 'Creature — Knight', 2, 4, ('W',), True, None),
        ('mobilize', 'Mobilize 3', 'Creature — Warrior', 1, 1, ('R',), True, 3),
    ],
)
def test_token_types_and_entry_without_tap_or_attack_events(
    tmp_path, name, clause, types, power, toughness, colors, tapped, count
):
    holder = 'Artifact — Equipment' if name == 'living-weapon' else 'Creature — Knight'
    g = graph(
        tmp_path,
        name,
        clause,
        holder=holder,
        facts={'power': '2', 'toughness': '4', 'colors': ['W']},
        Tap=end('became-tapped', 'any'),
        Attack=end('creature-attacks', 'any'),
        Entry=end('creature-enters-battlefield', 'any'),
    )
    (token,) = g.tokens
    assert (token.type_line, token.power, token.toughness, token.colors, token.tapped, token.quantity) == (
        types,
        power,
        toughness,
        colors,
        tapped,
        count,
    )
    assert [p.target.card for p in g.paths if p.source.keyword_rule] == ['Entry']


@pytest.mark.parametrize('holder,kind', [('Artifact', 'charge'), ('Artifact Creature', '+1/+1')])
def test_sunburst_is_a_stack_entry_replacement(tmp_path, holder, kind):
    g = graph(tmp_path, 'sunburst', 'Sunburst', holder=holder)
    (row,) = g.abilities
    assert row.trigger and row.trigger.origin == 'stack' and row.kind is None
    assert row.counter_kind == kind and row.quantity is None


def test_dredge_replaces_draw_and_returns_to_hand(tmp_path):
    g = graph(
        tmp_path,
        'dredge',
        'Dredge 3',
        holder='Land',
        Draw=end('draw-a-card', 'player'),
        Entry=end('land-enters-battlefield', 'any'),
        Mill=end('mill', 'player'),
    )
    assert [p.target.card for p in g.paths if p.source.keyword_rule] == ['Mill']
    (mill,) = [a for a in g.abilities if a.output and a.output.event == 'mill']
    assert mill.trigger and mill.trigger.event == 'would-draw' and mill.kind is None and mill.quantity == 3
    (returned,) = [a for a in g.abilities if a.output and a.output.destination == 'hand']
    assert mill.action_id == returned.action_id and 'at least 3' in ' '.join(returned.conditions)


@pytest.mark.parametrize('holder,kind,timing', [('Instant', 'spell', 'resolves'), ('Artifact', None, 'continuously')])
def test_ascend_checks_the_threshold_at_the_right_time(tmp_path, holder, kind, timing):
    g = graph(tmp_path, 'ascend', 'Ascend', holder=holder)
    (row,) = g.abilities
    assert row.kind == kind and timing in ' '.join(row.conditions)
    assert 'ten or more' in ' '.join(row.conditions)


@pytest.mark.parametrize(
    'name,clause,event,zone',
    [
        ('scavenge', 'Scavenge {3}', 'counter-placed', None),
        ('hideaway', 'Hideaway 4', 'card-exiled', 'library'),
        ('cascade', 'Cascade', 'card-exiled', 'library'),
    ],
)
def test_an_independent_selection_cannot_pick_the_source_in_another_zone(tmp_path, name, clause, event, zone):
    cards = [
        card('Holder', 'Creature', clause, power='3'),
        card('Other', 'Creature'),
        card('Observer', 'Enchantment', 'Whenever that happens, draw a card.'),
    ]
    listener = action(end('draw-a-card', 'player'), trigger=end(event, 'any', 't:creature', origin=zone))
    g = read(tmp_path, cards, Author(Holder=[receipt(name, clause)], Observer=[listener]))
    assert [p.subject for p in g.paths if p.target.card == 'Observer'] == ['Other']


@pytest.mark.parametrize(
    'name,clause,subjects',
    [
        ('battle-cry', 'Battle cry', {'Ally'}),
        ('melee', 'Melee', {'Holder'}),
        ('exalted', 'Exalted', {'Ally', 'Holder'}),
    ],
)
def test_pump_routing_preserves_the_attacker(tmp_path, name, clause, subjects):
    cards = [
        card('Holder', 'Creature', clause),
        card('Ally', 'Creature'),
        card('Watch', 'Artifact', 'Whenever a creature grows, draw a card.'),
    ]
    watch = action(end('draw-a-card', 'player'), trigger=end('power-toughness-changed', 'any', 't:creature'))
    g = read(tmp_path, cards, Author(Holder=[receipt(name, clause)], Watch=[watch]))
    assert {p.subject for p in g.paths if p.target.card == 'Watch'} == subjects
    attacks = [p for p in g.paths if p.event == 'creature-attacks']
    assert {p.subject for p in attacks} == ({'Holder', 'Ally'} if name == 'exalted' else {'Holder'})
    for attack in attacks:
        assert {p.subject for p in g.downstream(attack)} == ({attack.subject} if name == 'exalted' else subjects)


def test_unknown_cascade_threshold_never_establishes_a_free_cast(tmp_path):
    cards = [
        card('Holder', 'Creature', 'Cascade', mana_cost='{X}{R}') | {'cmc': 1},
        card('Cheap', 'Artifact'),
        card('Watch', 'Artifact', 'Whenever you cast a spell from exile, draw a card.'),
    ]
    g = read(
        tmp_path,
        cards,
        Author(
            Holder=[receipt('cascade', 'Cascade')],
            Watch=[action(end('draw-a-card', 'player'), trigger=end('spell-cast', 'any', origin='exile'))],
        ),
    )
    assert not any(p.target.card == 'Watch' for p in g.paths)
    assert any(p.target.card == 'Watch' and p.subject == 'Cheap' for p in g.unresolved)
