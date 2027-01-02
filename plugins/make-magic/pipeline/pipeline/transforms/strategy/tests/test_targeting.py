"""Follow the targeting action independently of the permanent it selects."""

import pytest

from pipeline.transforms.strategy.tests.test_corpus_properties import keyword
from pipeline.transforms.strategy.tests.test_instructions import Author, action, card, end, read

TARGET = 'became-target'


def listen(actor='opponent', *, owner='you', fragment='t:creature', subject='any', extra=None):
    guard = {'object_controller': owner, **(extra or {})}
    return action(
        end('draw-a-card', 'player'),
        kind='triggered',
        targets=False,
        trigger=end(TARGET, subject, fragment, actor, guards=[{'bind': guard}]),
    )


def redirect(**fields):
    # Same shape as the saved one-card Spellskite answer, without injecting an opponent's spell.
    return action(
        end(TARGET, 'self', actor='either', **fields),
        kind='activated',
        targets=True,
        moves_library=False,
        cost={'mana': '{U/P}'},
        conditions=['The new target must be legal for the original spell or ability.'],
    )


def test_opposing_spell_can_target_our_redirector_without_changing_controllers(tmp_path):
    cards = [
        card('Mirror', 'Artifact Creature', '{U/P}: Change a target of target spell or ability to Mirror.'),
        card(
            'Watch',
            'Creature',
            'Whenever a creature you control becomes the target of '
            'a spell or ability an opponent controls, draw a card.',
        ),
        card(
            'Other',
            'Creature',
            'Whenever another creature an opponent controls becomes the target of '
            'a spell or ability an opponent controls, draw a card.',
        ),
    ]
    author = Author(Mirror=[redirect()], Watch=[listen()], Other=[listen(owner='opponent', subject='other')])
    g = read(tmp_path, cards, author)
    assert not g.incomplete
    assert not g.unresolved
    assert [(p.source.position, p.position, p.target.position) for p in g.paths] == [(0, 0, 1)]
    path = g.paths[0]
    assert path.targeting and path.source.cost
    assert path.targeting.controller == 'opponent'
    assert path.targeting.object_controller == 'you'
    assert path.targeting.external
    assert path.source.cost.mana == '{U/P}'
    assert read(tmp_path, cards, author) == g and author.calls == 3


@pytest.mark.parametrize(
    'actor,owner,expected', [('you', 'you', True), ('you', 'opponent', False), ('opponent', 'you', False)]
)
def test_target_controller_is_checked_on_same_permanent(tmp_path, actor, owner, expected):
    cards = [
        card('Tool', 'Instant', 'Untap target creature you control.'),
        card('Watch', 'Creature', 'Whenever this creature becomes a target, draw a card.'),
    ]
    targeted = end(TARGET, 'deck', 't:creature', guards=[{'bind': {'object_controller': 'you'}}])
    use = action(targeted, kind='spell', targets=True)
    use['effects'].append({'output': end('untap', 'deck', 't:creature')})
    g = read(tmp_path, cards, Author(Tool=[use], Watch=[listen(actor, owner=owner, subject='self')]))
    assert not g.incomplete and not g.unresolved
    assert [p.position for p in g.paths if p.event == TARGET] == ([1] if expected else [])


def test_effect_alone_never_proves_targeting(tmp_path):
    cards = [card('Mass', 'Instant', 'Untap all creatures.'), card('Body', 'Creature', 'Ward {2}')]
    g = read(
        tmp_path,
        cards,
        Author(
            Mass=[action(end('untap', 'deck', 't:creature', actor='either'), kind='spell', targets=False)],
            Body=[keyword('ward', 'Ward {2}')],
        ),
    )
    assert not g.incomplete and not g.paths and not g.unresolved


@pytest.mark.parametrize('kind,result', [('spell', 'spell-countered'), ('activated', 'ability-countered')])
def test_ward_counters_only_the_original_targeting_action(tmp_path, kind, result):
    spell = kind == 'spell'
    cards = [
        card('Aim', 'Instant' if spell else 'Artifact', ('' if spell else '{1}: ') + 'Tap target creature.'),
        card('Body', 'Creature', 'Ward {2}'),
        card('Unrelated', 'Instant', ''),
        card('Witness', 'Creature', 'Whenever a spell or ability an opponent controls is countered, draw a card.'),
    ]
    other = {} if spell else {'cost': {'mana': '{1}'}, 'moves_library': False}
    select = action(end(TARGET, 'deck', 't:creature', actor='opponent'), kind=kind, targets=True, **other)
    watcher = action(
        end('draw-a-card', 'player'), kind='triggered', trigger=end(result, 'any', actor='opponent', origin='stack')
    )
    g = read(tmp_path, cards, Author(Aim=[select], Body=[keyword('ward', 'Ward {2}')], Witness=[watcher]))
    assert not g.incomplete
    hits = [p for p in g.paths if p.event == TARGET]
    expected = {'spell-or-ability-countered', result}
    if spell:
        expected.add('card-enters-graveyard')
    assert all(p.target.output for p in hits)
    assert {p.target.output.event for p in hits if p.target.output} == expected
    typed = next(p for p in hits if p.target.output and p.target.output.event == result)
    assert '{2}' in ' '.join(typed.conditions)
    assert [(p.position, p.event) for p in g.downstream(typed)] == [(0, result)]
    assert tuple(p for p in g.paths if p.event == result) == g.downstream(typed)


@pytest.mark.parametrize(
    'source,fields,keyword_name,clause',
    [
        ('Artifact — Equipment', {}, 'equip', 'Equip {1}'),
        ('Enchantment — Aura', {}, 'enchant', 'Enchant creature'),
    ],
)
def test_aura_cast_and_equip_can_target_without_changing_attachment_semantics(
    tmp_path, source, fields, keyword_name, clause
):
    cards = [
        card('Source', source, clause),
        card(
            'Watch',
            'Creature',
            'Whenever this creature becomes the target of a spell or ability you control, draw a card.',
        ),
    ]
    g = read(
        tmp_path, cards, Author(Source=[keyword(keyword_name, clause)], Watch=[listen('you', subject='self', **fields)])
    )
    assert not g.incomplete
    assert [(p.source.card, p.subject) for p in g.paths if p.event == TARGET] == [('Source', 'Watch')]


@pytest.mark.parametrize(
    'kind, cast, expected', [('spell', True, 'paths'), ('ability', False, 'absent'), ('spell', False, 'absent')]
)
def test_cast_target_keeps_the_cast_requirement(tmp_path, kind, cast, expected):
    cards = [
        card(
            'Source',
            'Instant' if kind == 'spell' else 'Artifact',
            'Tap target creature.' if kind == 'spell' else '{1}: Tap target creature.',
        ),
        card('Hero', 'Creature', 'Whenever you cast a spell that targets this creature, draw a card.'),
    ]
    fields = {} if kind == 'spell' else {'cost': {'mana': '{1}'}, 'moves_library': False}
    guards = [] if cast or kind == 'ability' else [{'bind': {'targeting_cast': False}}]
    use = action(
        end(TARGET, 'deck', 't:creature', guards=guards),
        kind='spell' if kind == 'spell' else 'activated',
        targets=True,
        **fields,
    )
    hero = listen('you', subject='self', extra={'targeting_kind': 'spell', 'targeting_cast': True})
    g = read(tmp_path, cards, Author(Source=[use], Hero=[hero]))
    assert not g.incomplete and not g.unresolved
    assert [p.position for p in g.paths] == ([1] if expected == 'paths' else [])


def test_legacy_listener_with_unqualified_action_stays_unknown(tmp_path):
    cards = [
        card('Tool', 'Artifact — Equipment', 'Equip {1}'),
        card('Watch', 'Creature', 'Whenever you cast a spell that targets this creature, draw a card.'),
    ]
    old = action(
        end('draw-a-card', 'player'),
        kind='triggered',
        targets=False,
        trigger=end(TARGET, 'self'),
        conditions=['You cast a spell that targets this creature.'],
    )
    g = read(tmp_path, cards, Author(Tool=[keyword('equip', 'Equip {1}')], Watch=[old]))
    assert not g.incomplete and not g.paths
    assert [p.position for p in g.unresolved] == [1]


def test_redirection_is_not_a_cast_or_the_original_action(tmp_path):
    cards = [
        card('Mirror', 'Creature', '{U/P}: Change a target of target spell or ability to Mirror.'),
        card('Hero', 'Creature', 'Whenever you cast a spell that targets a creature you control, draw a card.'),
    ]
    hero = listen('you', extra={'targeting_kind': 'spell', 'targeting_cast': True})
    g = read(tmp_path, cards, Author(Mirror=[redirect(guards=[{'bind': {'redirected': True}}])], Hero=[hero]))
    assert not g.incomplete and not g.paths and not g.unresolved


def test_opposing_action_does_not_lend_ward_our_own_target(tmp_path):
    from pipeline.transforms.strategy.assets import load_assets
    from pipeline.transforms.strategy.card_extraction import replay_card_edges
    from pipeline.transforms.strategy.conditional_edges import conditional_graph

    cards = [
        card('Aim', 'Instant', 'Tap target creature an opponent controls.'),
        card('Buff', 'Instant', 'Untap target creature you control.'),
        card('Body', 'Creature', 'Ward {2}'),
    ]

    def choose(owner):
        return action(
            end(TARGET, 'deck', 't:creature', guards=[{'bind': {'object_controller': owner}}]),
            kind='spell',
            targets=True,
        )

    records = replay_card_edges(
        cards,
        backend=Author(Aim=[choose('opponent')], Buff=[choose('you')], Body=[keyword('ward', 'Ward {2}')]),
        model_id='example',
        store_dir=tmp_path,
    )
    events = set(load_assets().events)
    assert not conditional_graph(cards, records, events).paths
    g = conditional_graph(cards, records, events, opposing_targeters=frozenset({0, 1}))
    assert not g.incomplete and not g.unresolved
    assert all(p.targeting for p in g.paths)
    assert {
        (p.source.position, p.position, p.targeting.controller, p.targeting.object_controller)
        for p in g.paths
        if p.targeting
    } == {(0, 2, 'opponent', 'you')}


@pytest.mark.parametrize('counterable', [False, {'eq': False}])
def test_ward_trigger_does_not_counter_an_uncounterable_spell(tmp_path, counterable):
    cards = [
        card('Aim', 'Instant', "This spell can't be countered. Tap target creature."),
        card('Body', 'Creature', 'Ward {2}'),
        card('Watcher', 'Enchantment', 'Whenever a spell an opponent controls is countered, draw a card.'),
    ]
    aim = action(
        end(TARGET, 'deck', 't:creature', actor='opponent', guards=[{'bind': {'counterable': counterable}}]),
        kind='spell',
        targets=True,
    )
    watch = action(
        end('draw-a-card', 'player'),
        kind='triggered',
        trigger=end('spell-countered', 'any', actor='opponent', origin='stack'),
    )
    g = read(tmp_path, cards, Author(Aim=[aim], Body=[keyword('ward', 'Ward {2}')], Watcher=[watch]))
    hits = [p for p in g.paths if p.event == TARGET]
    assert hits and all(p.targeting and p.targeting.counterable is False for p in hits)
    assert not any(g.downstream(p) for p in hits)
    assert not any(p.event == 'spell-countered' for p in g.paths)


@pytest.mark.parametrize('cast', [False, True])
def test_ward_can_counter_a_copy_but_only_a_card_goes_to_the_graveyard(tmp_path, cast):
    aim = action(
        end(
            TARGET, 'deck', 't:creature', 'opponent', origin='battlefield', guards=[{'bind': {'targeting_cast': cast}}]
        ),
        kind='spell',
        targets=True,
    )
    counter = end('spell-countered', 'any', 't:instant', 'opponent', origin='stack')
    grave = end('card-enters-graveyard', 'any', 't:instant', 'opponent', origin='stack')
    cards = [
        card('Aim', 'Instant', 'Tap target creature.'),
        card('Body', 'Creature', 'Ward {2}'),
        card(
            'Spy',
            'Enchantment',
            'Whenever a spell is countered, draw a card.\nWhenever an instant goes to a graveyard, draw a card.',
        ),
    ]
    spy = [action(end('draw-a-card', 'player'), trigger=t, line=i) for i, t in enumerate([counter, grave], 1)]
    g = read(tmp_path, cards, Author(Aim=[aim], Body=[keyword('ward', 'Ward {2}')], Spy=spy))
    direct = [p for p in g.paths if p.source.keyword_rule == 'ward']
    assert {p.event for p in direct} == ({'spell-countered', 'card-enters-graveyard'} if cast else {'spell-countered'})
    assert direct == [step for p in g.paths if p.event == TARGET for step in g.downstream(p)]


@pytest.mark.parametrize('trait', ['Hexproof', 'Shroud'])
@pytest.mark.parametrize('targeted', [True, False])
def test_derived_death_keeps_the_original_selection_and_sweep_ignores_it(tmp_path, trait, targeted):
    text = (
        'Destroy target creature an opponent controls.' if targeted else 'Destroy all creatures your opponents control.'
    )
    cards = [
        card('Removal', 'Instant', text),
        card('Shield', 'Creature', trait),
        card('Other', 'Creature'),
        card('Watch', 'Enchantment', 'Whenever a creature an opponent controls dies, draw a card.'),
    ]
    remove = action(
        end('permanent-destroyed', 'deck', 't:creature', 'opponent', origin='battlefield'),
        kind='spell',
        targets=targeted,
    )
    if targeted:
        remove['effects'].append(
            {
                'output': end(
                    TARGET,
                    'deck',
                    't:creature',
                    origin='battlefield',
                    guards=[{'bind': {'object_controller': 'opponent'}}],
                )
            }
        )
    watch = action(
        end('draw-a-card', 'player'),
        trigger=end('permanent-dies', 'any', 't:creature', 'opponent', origin='battlefield'),
    )
    g = read(tmp_path, cards, Author(Removal=[remove], Shield=[keyword(trait.lower(), trait)], Watch=[watch]))
    assert not g.incomplete and not g.unresolved
    assert {p.subject for p in g.paths} == ({'Other'} if targeted else {'Other', 'Shield'})


@pytest.mark.parametrize('actor', ['you', 'opponent'])
def test_targeting_controller_is_the_player_receiving_damage(tmp_path, actor):
    cards = [
        card('Aim', 'Instant', 'Tap target creature.'),
        card(
            'Body',
            'Creature',
            "Whenever this creature becomes the target of a spell, it deals 2 damage to that spell's controller.",
        ),
        card('Observe', 'Enchantment', 'Whenever a player is dealt damage, draw a card.'),
    ]
    aim = action(end(TARGET, 'deck', 't:creature', actor, origin='battlefield'), kind='spell', targets=True)
    trigger = end(TARGET, 'self', actor='either', guards=[{'bind': {'targeting_kind': 'spell'}}])
    damage = action(end('damage-dealt', 'player', actor='either', amount=2), kind='triggered', trigger=trigger)
    damage['effects'][0]['relation'] = 'same'
    watch = action(end('draw-a-card', 'player'), trigger=end('damage-dealt', 'player', actor='either'))
    g = read(tmp_path, cards, Author(Aim=[aim], Body=[damage], Observe=[watch]))
    (hit,) = [p for p in g.paths if p.event == TARGET]
    assert [p.player_role for p in g.downstream(hit)] == [actor]


@pytest.mark.parametrize(
    'creator,actor', [('you', 'opponent'), ('opponent', 'you'), ('you', 'you'), ('opponent', 'opponent')]
)
def test_ward_on_a_token_uses_that_tokens_controller(tmp_path, creator, actor):
    text = ('Create' if creator == 'you' else 'An opponent creates') + ' a 1/1 Soldier creature token with ward {2}.'
    make = action(
        end(
            'token-created', 'created', actor=creator, token_type='Creature — Soldier', token_power=1, token_toughness=1
        ),
        kind='spell',
    )
    make['effects'][0]['token_card'] = {'lines': ['ward {2}'], 'instructions': [keyword('ward', 'ward {2}')]}
    aim = action(end(TARGET, 'deck', 't:creature', actor, origin='battlefield'), kind='spell', targets=True)
    g = read(
        tmp_path,
        [card('Maker', 'Sorcery', text), card('Aim', 'Instant', 'Tap target creature.')],
        Author(Maker=[make], Aim=[aim]),
    )
    assert not g.incomplete and not g.unresolved
    assert bool([p for p in g.paths if p.event == TARGET]) == (actor != creator)


def test_legacy_action_scope_applies_to_payment_as_well_as_result(tmp_path):
    text = 'Whenever you cast a spell that targets this creature, you may pay 1 life. If you do, draw a card.'
    legacy = action(
        end('draw-a-card', 'player'),
        kind='triggered',
        trigger=end(TARGET, 'self'),
        conditions=['You cast a spell that targets this creature.'],
        cost={'life': 1},
    )
    cards = [card('Kit', 'Artifact — Equipment', 'Equip {1}'), card('Body', 'Creature', text)]
    g = read(tmp_path, cards, Author(Kit=[keyword('equip', 'Equip {1}')], Body=[legacy]))
    assert not g.paths
    assert {p.target.output.event for p in g.unresolved if p.target.output} == {'life-loss-drain', 'draw-a-card'}


@pytest.mark.parametrize(
    'fields',
    [
        {'kind': 'spell', 'targets': False},
        {'kind': 'spell', 'targets': True, 'trigger': end('creature-enters-battlefield', 'self')},
        {'kind': 'activated', 'cost': {'tap': True}, 'moves_library': False, 'targets': False},
    ],
)
def test_conflicting_action_metadata_cannot_supply_a_target(fields):
    from pipeline.transforms.strategy.instructions import Instruction

    with pytest.raises(ValueError, match='consistent targeting action'):
        Instruction.model_validate(action(end(TARGET, 'deck', 't:creature'), **fields))


@pytest.mark.parametrize('dealer_position', [None, '1', '2'])
def test_opposing_target_selectors_check_both_damage_roles(tmp_path, dealer_position):
    text = 'Target creature you control deals damage equal to its power to target creature an opponent controls.'
    cards = [
        card('Bite', 'Sorcery', text),
        card('Wolf', 'Creature'),
        card('Bear', 'Creature'),
        card('Hidden', 'Creature', 'Shroud'),
        card('Watch', 'Enchantment', 'Whenever a creature is dealt damage, draw a card.'),
    ]
    dealer = {'slot': 'dealer', 'fragment': 't:creature', 'bind': {'dealer_controller': 'you'}}
    hit = end('damage-dealt', 'deck', 't:creature', 'opponent', guards=[dealer])
    bite = action(hit, kind='spell', targets=True)
    for actor in ('you', 'opponent'):
        guard = {'object_controller': actor}
        if actor == 'you' and dealer_position:
            guard['object'] = dealer_position
        select = end('became-target', 'deck', 't:creature', origin='battlefield', guards=[{'bind': guard}])
        bite['effects'].insert(0, {'output': select})
    watch = action(end('draw-a-card', 'player'), trigger=end('damage-dealt', 'any', 't:creature', 'either'))
    graph = read(tmp_path, cards, Author(Bite=[bite], Watch=[watch], Hidden=[keyword('shroud', 'Shroud')]))
    assert not graph.incomplete and not graph.unresolved
    assert {(p.linked.object_id, p.position) for p in graph.paths if p.linked} == {
        pair for pair in [('1', 2), ('2', 1)] if dealer_position in (None, pair[0])
    }
