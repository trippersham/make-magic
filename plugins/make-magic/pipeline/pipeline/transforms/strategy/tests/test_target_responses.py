"""Select a stack action and qualify its original and proposed targets separately."""

import pytest

from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.card_extraction import replay_card_edges
from pipeline.transforms.strategy.conditional_edges import conditional_graph
from pipeline.transforms.strategy.tests.test_corpus_properties import keyword
from pipeline.transforms.strategy.tests.test_instructions import Author, action, card, end
from pipeline.transforms.strategy.tests.test_response_contract import (
    BOTH,
    CHANGE,
    CHOOSE,
    COST,
    PRICE,
    PROTECT,
    response,
)
from pipeline.transforms.strategy.tests.test_targeting import TARGET, listen


def build(tmp_path, *, opposing=True, count=True, owner='opponent'):
    """The same instruction selects the target, including after a change."""
    scope = 'an opponent controls' if owner == 'opponent' else 'you control'
    command = {True: 'target creature', False: 'two target creatures', None: 'up to one target creature'}[count]
    cards = [
        card('Aim', 'Instant', f'Tap {command} {scope}.'),
        card('Change', 'Instant', CHANGE),
        card('Choose', 'Instant', CHOOSE),
        card('Shield', 'Instant', PROTECT),
        card('Siren', 'Creature', PRICE + BOTH),
        card('Body', 'Creature', ''),
        card('Protected', 'Creature', 'Ward {2}'),
        card('Rock', 'Artifact', ''),
        card('Sweep', 'Sorcery', 'Tap all creatures.'),
        card('Watcher', 'Creature', 'Whenever you cast a spell that targets a creature you control, draw a card.'),
        card('Turtle', 'Creature', 'Hexproof'),
        card('Drain', 'Creature', 'When this creature enters, target opponent loses 1 life.'),
        card('Power', 'Creature', f'When this creature enters, tap target creature {scope}.'),
        card('Listen', 'Enchantment', 'Whenever a spell is countered, draw a card.'),
    ]
    trigger = end('creature-enters-battlefield', 'self')
    target = end(TARGET, 'deck', 't:creature', guards=[{'bind': {'object_controller': owner}}])
    siren = response(
        BOTH, 'counter', 'either', 'spell-or-ability-countered', controlled='t:creature', protects_you=True
    )
    siren.update(kind='activated', cost=COST, moves_library=False)
    author = Author(
        Aim=[action(target, kind='spell', targets=True, single_target=count)],
        Change=[response(CHANGE, 'change', 'either', single_only=True)],
        Choose=[response(CHOOSE, 'change', 'either')],
        Shield=[response(PROTECT, 'counter', 'spell', 'spell-countered', controlled='')],
        Siren=[siren],
        Protected=[keyword('ward', 'Ward {2}')],
        Turtle=[keyword('hexproof', 'Hexproof')],
        Sweep=[action(end('became-tapped', 'deck', 't:creature', actor='either'), kind='spell', targets=False)],
        Watcher=[listen('you', extra={'targeting_kind': 'spell', 'targeting_cast': True})],
        Drain=[
            action(
                end('life-loss-drain', 'player', actor='opponent'),
                kind='triggered',
                trigger=trigger,
                targets=True,
                single_target=True,
                target_player='opponent',
            )
        ],
        Power=[action(target, kind='triggered', trigger=trigger, targets=True, single_target=True)],
        Listen=[
            action(
                end('draw-a-card', 'player'),
                trigger=end('spell-countered', 'any', actor='either'),
                kind='triggered',
                targets=False,
            )
        ],
    )
    records = replay_card_edges(cards, backend=author, model_id='test', store_dir=tmp_path)
    g = conditional_graph(
        cards,
        records,
        set(load_assets().events),
        opposing_targeters=frozenset({0, 8, 11, 12}) if opposing else frozenset(),
    )
    by_name = {a.card: a for a in g.abilities if a.response or a.targets is not None}
    return g, by_name


def test_redirect_keeps_original_spell_and_triggers_ward(tmp_path):
    g, a = build(tmp_path)
    decision = g.response(a['Change'], a['Aim'], target=5, replacement=6)
    assert decision.selected and decision.possible
    assert decision.paths
    for path in decision.paths:
        assert path.source == a['Aim'] and path.position == 6 and path.target.keyword_rule == 'ward'
        assert path.targeting
        assert path.targeting.redirected and not path.targeting.external and not path.targeting.cast
        assert path.targeting.controller == 'opponent'
    assert any(step.targeting_action == a['Aim'].key for hit in decision.paths for step in g.downstream(hit))
    assert not any(p.source.response for p in g.paths)
    assert g.response(a['Choose'], a['Power'], target=5, replacement=6).possible


@pytest.mark.parametrize('old,new', [(5, 5), (5, 7), (7, 5), (5, 10), (5, 12)])
def test_both_positions_must_be_legal_and_different(tmp_path, old, new):
    g, a = build(tmp_path)
    assert g.response(a['Choose'], a['Aim'], target=old, replacement=new).possible is False


def test_changing_own_target_is_neither_cast_nor_opposing(tmp_path):
    g, a = build(tmp_path, opposing=False, owner='you')
    assert any(p.target.card == 'Watcher' for p in g.paths)
    decision = g.response(a['Choose'], a['Aim'], target=5, replacement=6)
    assert decision.possible and not decision.paths


@pytest.mark.parametrize('count', [False, None])
def test_single_target_gate_distinguishes_many_from_unknown(tmp_path, count):
    g, a = build(tmp_path, count=count)
    result = g.response(a['Change'], a['Aim'], target=5, replacement=6)
    assert result.selected is count and result.possible is count


def test_can_select_sweep_without_changing_any_target(tmp_path):
    g, a = build(tmp_path)
    r = g.response(a['Choose'], a['Sweep'])
    assert r.selected and r.possible is False
    assert g.response(a['Change'], a['Sweep']).selected is False
    assert g.response(a['Shield'], a['Sweep']).selected is False
    assert g.response(a['Choose'], a['Aim']).possible is None


def test_conditional_counter_scopes_kind_and_player_to_one_action(tmp_path):
    g, a = build(tmp_path)
    assert g.response(a['Shield'], a['Aim'], target=5).possible
    assert g.response(a['Shield'], a['Power'], target=5).selected is False
    assert g.response(a['Siren'], a['Power'], target=5).possible
    assert g.response(a['Siren'], a['Drain'], target='you').possible
    assert g.response(a['Siren'], a['Drain'], target='opponent').possible is False
    assert g.response(a['Shield'], a['Drain'], target='you').possible is False
    assert g.response(a['Siren'], a['Aim'], target=12).possible is False
    assert g.response(a['Siren'], a['Aim']).selected is None
    assert not any(p.source.response for p in g.paths)


def test_use_the_selected_slot_even_when_both_slots_require_a_creature(tmp_path):
    cards = [
        card('Pair', 'Instant', 'Tap target creature you control and target creature an opponent controls.'),
        card('Choose', 'Instant', CHOOSE),
        card('One', 'Creature', ''),
        card('Two', 'Creature', ''),
        card('Three', 'Creature', ''),
    ]

    def slot(owner):
        return end(TARGET, 'deck', 't:creature', guards=[{'bind': {'object_controller': owner}}])

    pair = action(slot('you'), kind='spell', targets=True, single_target=False)
    pair['effects'].append({'output': slot('opponent')})
    records = replay_card_edges(
        cards,
        backend=Author(Pair=[pair], Choose=[response(CHOOSE, 'change', 'either')]),
        model_id='slots',
        store_dir=tmp_path,
    )
    g = conditional_graph(cards, records, set(load_assets().events), opposing_targeters=frozenset({0, 2}))
    own, other = [a for a in g.abilities if a.card == 'Pair' and a.output and a.output.event == TARGET]
    choose = next(a for a in g.abilities if a.response)
    assert g.response(choose, other, target=3, replacement=4).possible
    assert g.response(choose, own, target=2, replacement=4).possible is False
    assert g.response(choose, own, target=3, replacement=4).possible is False


def test_uncounterable_selected_action_stays_uncounterable(tmp_path):
    cards = [
        card('Aim', 'Instant', "This spell can't be countered. Tap target creature."),
        card('Shield', 'Instant', PROTECT),
        card('Body', 'Creature', ''),
    ]
    out = end(TARGET, 'deck', 't:creature', guards=[{'bind': {'counterable': False}}])
    records = replay_card_edges(
        cards,
        backend=Author(
            Aim=[action(out, kind='spell', targets=True, single_target=True)],
            Shield=[response(PROTECT, 'counter', 'spell', 'spell-countered', controlled='')],
        ),
        model_id='check',
        store_dir=tmp_path,
    )
    g = conditional_graph(cards, records, set(load_assets().events))
    shield = next(a for a in g.abilities if a.response)
    aim = next(a for a in g.abilities if a.card == 'Aim' and a.targets)
    result = g.response(shield, aim, target=2)
    assert result.selected and result.possible is False
    with pytest.raises(IndexError):
        g.response(shield, aim, target=-1)


def test_cli_exports_the_response_without_private_card_inputs(tmp_path, capsys):
    import json

    from pipeline.transforms.strategy.card_edges import main

    source = card('Choose', 'Instant', CHOOSE, collection_note='private note')
    replay_card_edges(
        [source], backend=Author(Choose=[response(CHOOSE, 'change', 'either')]), model_id='test', store_dir=tmp_path
    )
    deck = tmp_path / 'deck.json'
    deck.write_text(json.dumps({'cards': [source]}))
    main([str(deck), '--store-dir', str(tmp_path)])
    output = capsys.readouterr().out
    assert 'private note' not in output
    graph = json.loads(output)
    assert not any(k.startswith('_') for k in graph)
    assert [a['response']['clause'] for a in graph['abilities'] if a.get('response')] == [CHOOSE]


@pytest.mark.parametrize('counterable', [True, False])
def test_counterability_follows_the_spell_across_player_and_permanent_targets(tmp_path, counterable):
    command = 'Aim deals 3 damage to any target.'
    if not counterable:
        command = "This spell can't be countered. " + command
    cards = [card('Aim', 'Instant', command), card('Siren', 'Creature', PRICE + BOTH), card('Body', 'Creature', '')]
    out = end(TARGET, 'deck', 't:creature', guards=[] if counterable else [{'bind': {'counterable': False}}])
    siren = response(
        BOTH, 'counter', 'either', 'spell-or-ability-countered', controlled='t:creature', protects_you=True
    )
    siren.update(kind='activated', cost=COST, moves_library=False)
    records = replay_card_edges(
        cards,
        backend=Author(
            Aim=[action(out, kind='spell', targets=True, single_target=True, target_player='either')],
            Siren=[siren],
        ),
        model_id='check',
        store_dir=tmp_path,
    )
    graph = conditional_graph(cards, records, set(load_assets().events))
    shield = next(a for a in graph.abilities if a.response)
    spell = next(a for a in graph.abilities if a.card == 'Aim' and a.targets)
    for target in (2, 'you'):
        result = graph.response(shield, spell, target=target)
        assert result.selected and result.possible is counterable
    assert graph.response(shield, spell, target='opponent').selected is False
