"""Check action participants, conditional consequences and prices through stored instructions."""

import pytest

from pipeline.transforms.strategy.tests.test_corpus_properties import keyword
from pipeline.transforms.strategy.tests.test_instructions import Author, action, card, end, read

GAIN = end('lifegain', 'player')


def outputs(graph):
    """Only inspect the tested instruction, excluding its listeners and native actions."""
    return {a.output.event: a for a in graph.abilities if a.position == 0 and a.output}


def participant(ability):
    assert ability.output
    return ability.output


@pytest.mark.parametrize(
    'event,text,actor',
    [
        ('mill', 'Target opponent mills two cards.', 'opponent'),
        ('surveil', 'Surveil 2.', 'you'),
    ],
)
def test_library_action_has_its_own_player_and_a_possible_card_not_a_draw(tmp_path, event, text, actor):
    other = 'opponent' if actor == 'you' else 'you'
    cards = [
        card('Study', 'Artifact', '{1}, {T}: ' + text),
        card('Reader', 'Creature', 'Whenever a land card goes from that library to its graveyard, you gain 1 life.'),
        card('Other', 'Enchantment', 'Whenever a card goes from the other library to its graveyard, you gain 1 life.'),
        card('Wrong', 'Creature', 'Whenever a card goes from hand to a graveyard, you gain 1 life.'),
        card('Field', 'Basic Land'),
    ]
    instruction = action(end(event, 'player', actor=actor), kind='activated', cost={'mana': '{1}', 'tap': True})
    instruction['effects'][0]['quantity'] = 2
    author = Author(
        Study=[instruction],
        Reader=[action(GAIN, trigger=end('card-enters-graveyard', 'any', 't:land', actor, origin='library'))],
        Other=[action(GAIN, trigger=end('card-enters-graveyard', 'any', actor=other, origin='library'))],
        Wrong=[action(GAIN, trigger=end('card-enters-graveyard', 'any', actor=actor, origin='hand'))],
    )
    g = read(tmp_path, cards, author)
    assert [(p.subject, p.target.card) for p in g.paths] == [('Field', 'Reader')]
    results = outputs(g)
    expected = {'became-tapped', event, 'card-enters-graveyard'}
    if event == 'mill':
        expected.add('card-milled')
    assert set(results) == expected
    assert results[event].quantity == 2
    assert results['card-enters-graveyard'].quantity is None
    assert {b.payment_id for b in results.values()} == {(0, 1)}
    assert len({b.key for b in results.values()}) == len(expected)
    if event == 'surveil':
        assert any('choose' in c for c in g.paths[0].conditions)
    assert read(tmp_path, cards, author) == g


@pytest.mark.parametrize(
    'text,event,extra',
    [
        ('Adapt 4.', 'adapt', {'counter-placed'}),
        ('Monstrosity 4.', 'became-monstrous', {'counter-placed'}),
        ('This creature connives.', 'connive', {'draw-a-card', 'discard', 'counter-placed'}),
        ('This creature explores.', 'explore', {'card-revealed', 'counter-placed', 'card-enters-graveyard'}),
    ],
)
def test_counter_consequences_belong_to_the_acting_permanent(tmp_path, text, event, extra):
    instruction = action(end(event, 'self'), kind='activated', cost={'mana': '{3}'})
    if '4' in text:
        instruction['effects'][0]['quantity'] = 4
    cards = [
        card('Source', 'Creature', '{3}: ' + text),
        card('Wrong', 'Creature', 'Whenever a +1/+1 counter is put on this creature, you gain 1 life.'),
        card('Reader', 'Enchantment', 'Whenever a +1/+1 counter is put on a creature you control, you gain 1 life.'),
    ]
    guard = [{'bind': {'counter_kind': '+1/+1'}}]
    g = read(
        tmp_path,
        cards,
        Author(
            Source=[instruction],
            Wrong=[action(GAIN, trigger=end('counter-placed', 'self', guards=guard))],
            Reader=[action(GAIN, trigger=end('counter-placed', 'any', 't:creature', guards=guard))],
        ),
    )
    assert [(p.subject, p.target.card) for p in g.paths] == [('Source', 'Reader')]
    results = outputs(g)
    assert set(results) == {event, *extra}
    assert results['counter-placed'].conditions
    assert results['counter-placed'].quantity == (4 if '4' in text else 1 if event == 'explore' else None)
    assert {a.action_id for a in results.values()} == {(0, 1)}
    assert len({a.key for a in results.values()}) == 1 + len(extra)
    if event == 'explore':
        assert participant(results['card-enters-graveyard']).fragment == '-t:land'
        assert participant(results['card-revealed']).origin == 'library'
    if event == 'connive':
        assert participant(results['discard']).origin == 'hand'
        assert participant(results['discard']).subject == 'deck'


@pytest.mark.parametrize(
    'text,event,extra',
    [
        ('Goad target creature.', 'creature-goaded', set()),
        ('Suspect target creature.', 'creature-suspected', set()),
        ('Destroy target creature.', 'permanent-destroyed', {'permanent-dies', 'permanent-leaves-battlefield'}),
        ('Regenerate target creature.', 'regeneration-shield', set()),
        ('Target creature fights another target creature.', 'creature-fought', {'damage-dealt'}),
        ("Double target creature's power until end of turn.", 'power-doubled', set()),
        ('Attach this Equipment to target creature.', 'permanent-attached', set()),
        ('Return this Aura to the battlefield attached to target creature.', 'permanent-attached', set()),
        ('Unattach target Equipment.', 'equipment-unattached', set()),
    ],
)
def test_target_is_neither_its_neighbor_nor_a_predicted_combat_result(tmp_path, text, event, extra):
    gear = event == 'equipment-unattached'
    types = 'Artifact — Equipment' if gear else 'Creature'
    fragment = 't:equipment' if gear else 't:creature'
    output = end(event, 'deck', fragment, actor='either', origin='battlefield')
    # The recipient alone cannot prove an attachment. Give these synthetic
    # actions their actual holder and, for the Aura, its Enchant restriction.
    aura = 'Aura' in text
    holder = 'Artifact'
    if event == 'permanent-attached':
        holder = 'Enchantment — Aura' if aura else 'Artifact — Equipment'
        output['guards'] = [{'bind': {'attachment': '$source'}}]
    cards = [
        card('Source', holder, text + ('\nEnchant creature' if aura else '')),
        card('Target', types, 'Whenever this permanent is affected, you gain 1 life.'),
        card('Wrong', 'Land', 'Whenever this land is affected, you gain 1 life.'),
    ]
    listener = action(GAIN, trigger=end(event, 'self'))
    effects = [{'output': output}]
    if event == 'creature-fought':
        effects.append({'output': end(event, 'deck', 't:creature', actor='opponent', origin='battlefield')})
    instructions = [action(output, effects=effects)]
    if aura:
        instructions.append(keyword('enchant', 'Enchant creature', 2))
    g = read(tmp_path, cards, Author(Source=instructions, Target=[listener], Wrong=[listener]))
    # Casting the Aura and returning it are separate routes to the same attachment.
    assert sorted((p.source.line, p.subject, p.target.card) for p in g.paths) == [
        (line, 'Target', 'Target') for line in ([1, 2] if aura else [1])
    ]
    assert set(outputs(g)) == {event, *extra}


@pytest.mark.parametrize(
    'text,event,extra',
    [
        ('Shuffle your library.', 'library-shuffled', set()),
        ('The Ring tempts you.', 'ring-tempts', {'ring-bearer-chosen'}),
        ('Vote for peace or war.', 'vote', set()),
        ('Amass Orcs 1.', 'amass-orcs', {'counter-placed', 'token-created'}),
        ('Discover 5.', 'discover', {'card-exiled', 'spell-cast'}),
    ],
)
def test_player_action_cannot_supply_an_opponents_listener(tmp_path, text, event, extra):
    cards = [
        card('Source', 'Sorcery', text),
        card('Reader', 'Enchantment', 'Whenever you perform this action, you gain 1 life.'),
        card('Wrong', 'Enchantment', 'Whenever an opponent performs this action, you gain 1 life.'),
    ]
    instruction = action(end(event, 'player'))
    if event in ('discover', 'amass-orcs'):
        instruction['effects'][0]['quantity'] = 5 if event == 'discover' else 1
    g = read(
        tmp_path,
        cards,
        Author(
            Source=[instruction],
            Reader=[action(GAIN, trigger=end(event, 'player'))],
            Wrong=[action(GAIN, trigger=end(event, 'player', actor='opponent'))],
        ),
    )
    assert [(p.target.card, p.event) for p in g.paths if p.source.line] == [('Reader', event)]
    results = outputs(g)
    assert set(results) == {event, *extra}
    if event == 'amass-orcs':
        (token,) = g.tokens
        assert (token.type_line, token.power, token.toughness, token.colors) == ('Creature — Orc Army', 0, 0, ('B',))
        assert token.quantity == 1 and results['token-created'].conditions
        assert participant(results['counter-placed']).fragment == 't:creature t:army'
    if event == 'discover':
        assert participant(results['spell-cast']).origin == 'exile'
        assert participant(results['spell-cast']).fragment == '-t:land mv<=5'
        assert participant(results['card-exiled']).origin == 'library'
    if event == 'ring-tempts':
        assert participant(results['ring-bearer-chosen']).fragment == 't:creature'


@pytest.mark.parametrize(
    'text,event,origin,extra',
    [
        ('Reveal the top card of your library.', 'card-revealed', 'library', set()),
        ('Search your library for a land card.', 'search-library', 'library', set()),
        ('Cloak the top card of your library.', 'card-cloaked', 'library', set()),
        ('Manifest the top card of your library.', 'card-manifested', 'library', set()),
        (
            'Counter target noncreature spell.',
            'spell-countered',
            'stack',
            {'card-enters-graveyard', 'spell-or-ability-countered'},
        ),
        (
            'You may play a card from your graveyard.',
            'card-played',
            'graveyard',
            {'spell-cast', 'land-enters-battlefield'},
        ),
    ],
)
def test_card_action_origin_and_distinct_consequences(tmp_path, text, event, origin, extra):
    cards = [
        card('Source', 'Instant' if event == 'spell-countered' else 'Sorcery', text),
        card('Spell', 'Sorcery'),
        card(
            'Reader',
            'Enchantment',
            'Whenever a sorcery is countered, you gain 1 life.'
            if event == 'spell-countered'
            else 'Whenever this happens to a land, you gain 1 life.',
        ),
        card('Wrong', 'Enchantment', 'Whenever this happens to a card in hand, you gain 1 life.'),
        card('Field', 'Land'),
    ]
    counter = event == 'spell-countered'
    fragment = '-t:creature -t:land' if counter else 't:land' if event == 'search-library' else ''
    target = 't:sorcery' if counter else 't:land'
    g = read(
        tmp_path,
        cards,
        Author(
            Source=[action(end(event, 'deck', fragment, origin=origin))],
            Reader=[action(GAIN, trigger=end(event, 'any', target, origin=origin))],
            Wrong=[action(GAIN, trigger=end(event, 'any', origin='hand'))],
        ),
    )
    assert [(p.subject, p.target.card) for p in g.paths] == [('Spell' if counter else 'Field', 'Reader')]
    assert set(outputs(g)) == {event, *extra}
    if event == 'card-played':
        assert participant(outputs(g)['spell-cast']).fragment == '-t:land'
        assert participant(outputs(g)['land-enters-battlefield']).fragment == 't:land'


def equip(clause):
    return {'line': 1, 'keyword': {'name': 'equip', 'clause': clause}}


@pytest.mark.parametrize(
    'clause,reminder,expected',
    [
        ('Equip {2}', '', ['Hero', 'Body', 'Pay']),
        (
            'Equip {2}',
            ' ({2}: Attach to target creature you control. Equip only as a sorcery.)',
            ['Hero', 'Body', 'Pay'],
        ),
        ('Equip legendary creature {1}', '', ['Hero']),
    ],
)
def test_equip_binds_the_price_holder_and_legal_recipient(tmp_path, clause, reminder, expected):
    cards = [
        card('Gear', 'Artifact — Equipment', clause + reminder),
        card('Hero', 'Legendary Creature'),
        card('Body', 'Creature'),
        card(
            'Reader',
            'Enchantment',
            'Whenever an Equipment becomes attached to a creature you control, you gain 1 life.',
        ),
        card(
            'Wrong',
            'Enchantment',
            'Whenever an Equipment becomes attached to a creature an opponent controls, you gain 1 life.',
        ),
        card('Pay', 'Creature', 'Whenever you activate an ability of an Equipment, you gain 1 life.'),
    ]
    g = read(
        tmp_path,
        cards,
        Author(
            Gear=[equip(clause)],
            Reader=[action(GAIN, trigger=end('permanent-attached', 'any'))],
            Wrong=[action(GAIN, trigger=end('permanent-attached', 'any', actor='opponent'))],
            Pay=[action(GAIN, trigger=end('ability-activated', 'any', 't:equipment'))],
        ),
    )
    assert not g.incomplete
    assert [p.subject for p in g.paths if p.target.card == 'Reader'] == expected
    assert [(p.subject, p.target.card) for p in g.paths if p.target.card != 'Reader'] == [('Gear', 'Pay')]
    result = outputs(g)['permanent-attached']
    assert result.cost and result.cost.mana == clause.split()[-1] and result.payment_id == (0, 1)
    assert any('sorcery' in c for c in result.conditions)


@pytest.mark.parametrize(
    'text,claim',
    [
        ('Equip {2}', 'Equip {1}'),
        ('Equip {T}', 'Equip {T}'),
        ('Equip legendary creature {1}', 'Equip {1}'),
        ('Other Equipment have equip {2}.', 'equip {2}'),
        ('Equip {1}, Sacrifice a creature', 'Equip {1}, Sacrifice a creature'),
        ('Equip {1}', 'Equip {1}'),
    ],
)
def test_equip_rejects_bad_prices_grants_and_authored_consequences(tmp_path, text, claim):
    receipt = equip(claim)
    if text == 'Equip {1}':
        receipt['effects'] = [{'output': end('draw-a-card', 'player')}]
    with pytest.raises(ValueError):
        read(tmp_path, [card('Gear', 'Artifact — Equipment', text)], Author(Gear=[receipt]))


def test_optional_exertion_requires_this_attacker_and_cannot_tap_it(tmp_path):
    cards = [
        card('Runner', 'Creature', 'You may exert this creature as it attacks.'),
        card('Neighbor', 'Creature'),
        card('Reader', 'Enchantment', 'Whenever you exert a creature, you gain 1 life.'),
    ]
    g = read(
        tmp_path,
        cards,
        Author(
            Runner=[
                action(
                    end('permanent-exerted', 'self'),
                    trigger=end('creature-attacks', 'self'),
                    conditions=['Choose to exert this attacker.'],
                )
            ],
            Reader=[action(GAIN, trigger=end('permanent-exerted', 'any'))],
        ),
    )
    assert [(p.subject, p.event) for p in g.paths] == [('Runner', 'creature-attacks'), ('Runner', 'permanent-exerted')]
    assert set(outputs(g)) == {'permanent-exerted'}


def test_transform_is_no_new_entry_and_keeps_the_activation(tmp_path):
    cards = [
        card('Source', 'Land', '{2}{G}, {T}: Transform this land. Activate only as a sorcery.'),
        card('Listener', 'Enchantment', 'Whenever a land you control transforms, you gain 1 life.'),
        card('Wrong', 'Enchantment', 'Whenever a land enters, you gain 1 life.'),
    ]
    g = read(
        tmp_path,
        cards,
        Author(
            Source=[
                action(
                    end('permanent-transformed', 'self'),
                    kind='activated',
                    cost={'mana': '{2}{G}', 'tap': True},
                    conditions=['Activate only as a sorcery.'],
                )
            ],
            Listener=[action(GAIN, trigger=end('permanent-transformed', 'any', 't:land'))],
            Wrong=[action(GAIN, trigger=end('land-enters-battlefield', 'any', 't:land'))],
        ),
    )
    assert [(p.subject, p.target.card) for p in g.paths if p.source.line] == [('Source', 'Listener')]
    assert set(outputs(g)) == {'became-tapped', 'permanent-transformed'}


def test_exhaust_has_its_own_paid_action_and_once_only_limit(tmp_path):
    cards = [
        card('Source', 'Creature', 'Exhaust — {8}: Put two +1/+1 counters on this creature.\n{2}: Draw a card.'),
        card('Reader', 'Creature', 'Whenever you activate an exhaust ability, you gain 1 life.'),
    ]
    activation = action(
        end('exhaust-activated', 'self'), kind='activated', cost={'mana': '{8}'}, conditions=['Activate only once.']
    )
    activation['effects'].append({'output': end('counter-placed', 'self'), 'quantity': 2})
    g = read(
        tmp_path,
        cards,
        Author(
            Source=[activation, action(end('draw-a-card', 'player'), line=2, kind='activated', cost={'mana': '{2}'})],
            Reader=[action(GAIN, trigger=end('exhaust-activated', 'any'))],
        ),
    )
    (path,) = g.paths
    assert path.source.payment_id == (0, 1) and path.source.cost and path.source.cost.mana == '{8}'
    assert path.conditions == ('Activate only once.',)
    assert outputs(g)['counter-placed'].payment_id == path.source.payment_id
    assert outputs(g)['draw-a-card'].payment_id != path.source.payment_id


@pytest.mark.parametrize('factor', ['double', 'triple'])
def test_replacement_has_no_independent_damage(tmp_path, factor):
    text = f'If a source you control would deal damage to a player, it deals {factor} that damage instead.'
    prop = f'{factor}-damage'
    g = read(
        tmp_path,
        [card('Source', 'Enchantment', text), card('Other', 'Creature')],
        Author(
            Source=[
                {
                    'line': 1,
                    'effects': [
                        {
                            'output': None,
                            'property': prop,
                            'conditions': ['A source you control would deal damage to a player.'],
                        }
                    ],
                }
            ],
        ),
    )
    (ability,) = g.with_property(prop, position=0)
    assert ability.conditions and not g.with_property(prop, position=1)
    assert not outputs(g)


@pytest.mark.parametrize('event', ['mill', 'surveil', 'discover', 'ring-tempts', 'vote', 'amass-orcs'])
def test_player_action_rejects_a_card_participant(tmp_path, event):
    with pytest.raises(ValueError):
        read(tmp_path, [card('Source', 'Sorcery', 'Perform the action.')], Author(Source=[action(end(event, 'self'))]))


@pytest.mark.parametrize('prop', ['double-damage', 'triple-damage', 'shroud'])
def test_property_alone_cannot_invent_replacement_or_keyword(tmp_path, prop):
    with pytest.raises(ValueError):
        read(
            tmp_path,
            [card('Source', 'Enchantment', 'Shroud')],
            Author(
                Source=[{'line': 1, 'effects': [{'output': None, 'property': prop, 'conditions': ['Only spells.']}]}],
            ),
        )


def test_unattach_price_is_not_a_sacrifice(tmp_path):
    cards = [
        card('Source', 'Creature', '{1}, Unattach an Equipment: Draw a card.'),
        card('Gear', 'Artifact — Equipment'),
        card('Other', 'Artifact'),
        card('Reader', 'Enchantment', 'Whenever an Equipment becomes unattached, you gain 1 life.'),
    ]
    g = read(
        tmp_path,
        cards,
        Author(
            Source=[
                action(end('draw-a-card', 'player'), kind='activated', cost={'mana': '{1}', 'unattach': 't:equipment'})
            ],
            Reader=[action(GAIN, trigger=end('equipment-unattached', 'any'))],
        ),
    )
    assert [(p.subject, p.event) for p in g.paths] == [('Gear', 'equipment-unattached')]
    assert set(outputs(g)) == {'equipment-unattached', 'draw-a-card'}
    assert {a.payment_id for a in outputs(g).values()} == {(0, 1)}


def test_only_mill_supplies_the_nonland_mill_listener(tmp_path):
    cards = [
        card('Source', 'Creature', 'Whenever this creature attacks, defending player mills ten cards.'),
        card('Other', 'Creature', 'When this creature enters, target opponent surveils 1.'),
        card('Listener', 'Enchantment', 'Whenever one or more nonland cards are milled, draw a card.'),
        card('Land', 'Land'),
    ]
    g = read(
        tmp_path,
        cards,
        Author(
            Source=[action(end('mill', 'player', actor='opponent'), trigger=end('creature-attacks', 'self'))],
            Other=[
                action(end('surveil', 'player', actor='opponent'), trigger=end('creature-enters-battlefield', 'self'))
            ],
            Listener=[
                action(
                    end('draw-a-card', 'player'),
                    trigger=end('card-milled', 'any', '-t:land', 'either', origin='library'),
                )
            ],
        ),
    )
    paths = [p for p in g.paths if p.target.card == 'Listener']
    assert {(p.source.card, p.subject) for p in paths} == {('Source', name) for name in ('Source', 'Other', 'Listener')}
    assert all(p.source.trigger and p.source.trigger.event == 'creature-attacks' for p in paths)
    assert all(p.producer.actor == 'opponent' for p in paths)
    assert not any(a.output and a.output.event == 'card-enters-graveyard' and a.card == 'Listener' for a in g.abilities)


def test_equip_condition_preserves_unreduced_price_and_requires_the_whole_clause(tmp_path):
    text = "Equip {4}. This ability costs {3} less to activate if you're the monarch."
    cards = [card('Gear', 'Artifact — Equipment', text)]
    with pytest.raises(ValueError):
        read(tmp_path, cards, Author(Gear=[equip('Equip {4}')]))
    g = read(tmp_path, cards, Author(Gear=[equip(text)]))
    (gear,) = g.abilities
    assert gear.cost and gear.cost.mana == '{4}'
    assert gear.source_clause == text
    assert any("costs {3} less to activate if you're the monarch" in c for c in gear.conditions)


@pytest.mark.parametrize(
    'extra',
    [
        'This ability costs {T} less to activate if you control a creature.',
        'This ability costs {3} less to activate if you control a creature. Draw a card.',
        'This ability costs {1} less to activate.',
    ],
)
def test_equip_declines_unknown_cost_terms(tmp_path, extra):
    text = 'Equip {3}. ' + extra
    with pytest.raises(ValueError):
        read(tmp_path, [card('Gear', 'Artifact — Equipment', text)], Author(Gear=[equip(text)]))


def test_doubled_counters_keep_the_kind_and_the_permanent(tmp_path):
    cards = [
        card(
            'Source',
            'Creature',
            'At the beginning of your upkeep, double the number of +1/+1 counters on this creature.',
        ),
        card('Reader', 'Enchantment', 'Whenever a +1/+1 counter is put on a creature, you gain 1 life.'),
        card('Wrong', 'Enchantment', 'Whenever a charge counter is put on a creature, you gain 1 life.'),
    ]
    g = read(
        tmp_path,
        cards,
        Author(
            Source=[
                action(
                    end('counters-doubled', 'self'), kind='triggered', conditions=['At the beginning of your upkeep.']
                )
            ],
            Reader=[
                action(
                    GAIN,
                    trigger=end('counter-placed', 'any', 't:creature', guards=[{'bind': {'counter_kind': '+1/+1'}}]),
                )
            ],
            Wrong=[
                action(
                    GAIN,
                    trigger=end('counter-placed', 'any', 't:creature', guards=[{'bind': {'counter_kind': 'charge'}}]),
                )
            ],
        ),
    )
    assert [(p.subject, p.target.card) for p in g.paths] == [('Source', 'Reader')]
    assert g.paths[0].source.quantity is None and len(g.paths[0].conditions) == 2


def test_unknown_explorer_restriction_cannot_be_lost_on_a_new_subject(tmp_path):
    cards = [
        card('Source', 'Sorcery', 'Target attacking creature explores.'),
        card('Reader', 'Creature', 'Whenever you reveal a card, you gain 1 life.'),
    ]
    g = read(
        tmp_path,
        cards,
        Author(
            Source=[action(end('explore', 'deck', 't:creature', guards=[{'bind': {'attacking': True}}]))],
            Reader=[action(GAIN, trigger=end('card-revealed', 'any'))],
        ),
    )
    assert set(outputs(g)) == {'explore', 'counter-placed'}
    assert participant(outputs(g)['counter-placed']).guards
    assert not g.paths


def test_creature_equipment_cannot_equip_itself_or_a_neighbor_without_reconfigure(tmp_path):
    cards = [
        card('Gear', 'Artifact Creature — Equipment', 'Equip {1}'),
        card('Other', 'Creature'),
        card('Reader', 'Enchantment', 'Whenever an Equipment becomes attached to a creature, you gain 1 life.'),
    ]
    graph = read(
        tmp_path,
        cards,
        Author(
            Gear=[equip('Equip {1}')],
            Reader=[action(GAIN, trigger=end('permanent-attached', 'any'))],
        ),
    )
    # CR 301.5c rules out the other creature too. Keep the independent
    # check for the explicit source exclusion on the activated ability.
    assert not graph.paths and not graph.unresolved
    equip_port = participant(outputs(graph)['permanent-attached'])
    assert equip_port.guards[0].check({'object': '0', 'source': '0'}, {}) is False
    assert equip_port.guards[0].check({'object': '1', 'source': '0'}, {}) is True


def test_attack_only_plays_permitted_lands_and_never_casts_a_land(tmp_path):
    cards = [
        card('Source', 'Creature', 'Whenever this creature attacks, you may play a Desert land from your graveyard.'),
        card('Other', 'Land — Forest'),
        card('Sand', 'Land — Desert'),
        card('Reader', 'Creature', 'Whenever a land enters from your graveyard, you gain 1 life.'),
        card('Wrong', 'Creature', 'Whenever you cast a spell from your graveyard, you gain 1 life.'),
    ]
    g = read(
        tmp_path,
        cards,
        Author(
            Source=[
                action(
                    end('card-played', 'deck', 't:land t:desert', origin='graveyard'),
                    trigger=end('creature-attacks', 'self'),
                )
            ],
            Reader=[action(GAIN, trigger=end('land-enters-battlefield', 'any', origin='graveyard'))],
            Wrong=[action(GAIN, trigger=end('spell-cast', 'any', origin='graveyard'))],
        ),
    )
    assert [(p.subject, p.target.card) for p in g.paths if p.source.line] == [('Sand', 'Reader')]
    (incoming,) = [p for p in g.paths if p.target.output and p.target.output.event == 'land-enters-battlefield']
    assert [p.subject for p in g.downstream(incoming)] == ['Sand']


def test_fight_reaches_only_noncombat_listeners_for_the_actual_participant(tmp_path):
    cards = [
        card('Source', 'Creature', '{2}{R}, {T}: This creature fights another target creature.'),
        card('Reader', 'Creature', 'Whenever this creature is dealt damage, you gain 1 life.'),
        card('Wrong', 'Creature', 'Whenever this creature is dealt combat damage, you gain 1 life.'),
    ]
    fight = action(end('creature-fought', 'self'), kind='activated', cost={'mana': '{2}{R}', 'tap': True})
    fight['effects'].append(
        {
            'output': end(
                'creature-fought',
                'deck',
                't:creature',
                actor='either',
                guards=[{'bind': {'object': {'ne': '$source'}}}],
            )
        }
    )
    graph = read(
        tmp_path,
        cards,
        Author(
            Source=[fight],
            Reader=[action(GAIN, trigger=end('damage-dealt', 'self'))],
            Wrong=[action(GAIN, trigger=end('combat-damage-dealt', 'self'))],
        ),
    )
    (path,) = graph.paths
    assert path.subject == 'Reader' and path.event == 'damage-dealt'
    assert path.source.cost and path.source.cost.tap
    assert path.source.payment_id == (0, 1) and path.producer.guards
    assert len({a.key for a in graph.action_branches(path.source)}) == 5


def test_countering_an_ability_never_puts_its_source_in_a_graveyard(tmp_path):
    cards = [
        card('Stop', 'Instant', 'Counter target activated ability.'),
        card('Body', 'Creature'),
        card('Reader', 'Enchantment', 'Whenever a spell or ability is countered, you gain 1 life.'),
    ]
    g = read(
        tmp_path,
        cards,
        Author(
            Stop=[action(end('ability-countered', 'deck', 't:creature', origin='stack'))],
            Reader=[action(GAIN, trigger=end('spell-or-ability-countered', 'any'))],
        ),
    )
    assert [(p.subject, p.target.card) for p in g.paths] == [('Body', 'Reader')]
    assert set(outputs(g)) == {'ability-countered', 'spell-or-ability-countered'}


def test_explore_keeps_the_selected_creature_only_for_its_counter():
    from pipeline.transforms.strategy.corpus_actions import expand
    from pipeline.transforms.strategy.instructions import Instructions

    choice = action(end('became-target', 'deck', 't:creature'), kind='spell', targets=True)
    choice['effects'][0]['result_id'] = 'explorer'
    choice['effects'].append({'output': end('explore', 'deck'), 'relation': {'from': ['explorer']}})
    source = Instructions.model_validate({'instructions': [choice], 'unsupported': []})
    target, explorer = source.compile(['Target creature you control explores.']).branches
    assert {b.output.event: b.from_results for b in expand(explorer) if b.output} == {
        'explore': (target.branch,),
        'counter-placed': (target.branch,),
        'card-revealed': (),
        'card-enters-graveyard': (),
    }
