"""Unedited first answers to the v8 prompt. Exercise the cache and deck reader offline."""

import json
from itertools import combinations
from pathlib import Path

import pytest

from pipeline.transforms.strategy.tests.instruction_replay import verify_v8_prompt
from pipeline.transforms.strategy.tests.test_instructions import Author, action, card, end, read

PANEL = {
    r['card']['name']: r for r in json.loads((Path(__file__).parent / 'fixtures/semantic/shared-v8.json').read_bytes())
}
CLUES = (
    'Ulvenwald Mysteries',
    'Bygone Bishop',
    'Ethereal Investigator',
    'Tireless Tracker',
    'Graf Mole',
    'Pitiless Plunderer',
    'Ransom Note',
)
ROXANNE = 'Roxanne, Starfall Savant'


def replay(tmp_path, *names, extra=None):
    """The optional listener is an independent synthetic control."""
    cards = [PANEL[name]['card'] for name in names]
    if extra:
        cards.append(extra[0])
    calls = set()

    class Captured(Author):
        def synthesize(self, prompt):
            name = json.loads(prompt.splitlines()[-1])['name']
            assert name not in calls
            calls.add(name)
            if extra and name == extra[0]['name']:
                return json.dumps({'instructions': [extra[1]], 'unsupported': []})
            row = PANEL[name]
            verify_v8_prompt(prompt, row)
            return json.dumps(row['reply'])

    author = Captured()
    graph = read(tmp_path, cards, author)
    assert read(tmp_path, cards, author) == graph
    assert len(calls) == len(cards)
    return graph


def test_complete_roster_and_partial_visibility(tmp_path):
    assert len(PANEL) == 30
    g = replay(tmp_path, *PANEL)
    gaps = {list(PANEL)[i] for i in g.incomplete}
    assert gaps == {
        'Redirect Lightning',
        'Shorikai, Genesis Engine',
        'Dusk Mangler',
        'March of Otherworldly Light',
        'Defiler of Instinct',
        'Diabolic Intent',
        'New Blood',
        'Goblin Spymaster',
        "Mage's Attendant",
        'Ransom Note',
        'Immoral Bargain',
        'Toxic Deluge',
    }
    for name in ('Immoral Bargain', 'March of Otherworldly Light', 'Toxic Deluge'):
        # No known price. Projecting the affected spell as a free effect would be misleading.
        assert not any(a.card == name for a in g.abilities)
        with pytest.raises(ValueError, match='No additional casting cost'):
            g.casting_cost(list(PANEL).index(name))


@pytest.mark.parametrize('count', [4, 3, 0])
def test_clue_makers_and_printed_clue(tmp_path, count):
    g = replay(tmp_path, *CLUES[:count], *CLUES[4:])
    listeners = {'Ulvenwald Mysteries', 'Tireless Tracker', 'Graf Mole'}.intersection((*CLUES[:count], *CLUES[4:]))
    paid = [p for p in g.paths if p.event == 'permanent-sacrificed']
    activations = [p for p in paid if p.source.holder]
    assert len(activations) == count * len(listeners)
    assert {(p.source.card, p.target.card) for p in activations} == {(m, t) for m in CLUES[:count] for t in listeners}
    assert len({p.source.payment_id for p in activations}) == count
    assert all(p.support and p.support.key == p.source.holder for p in activations)
    assert len([d for d in g.token_cards if d.matches('t:clue')]) == int(count > 0)
    assert {p.target.card for p in paid if not p.source.holder and p.source.card == 'Ransom Note'} == listeners
    assert all(p.source.card != 'Pitiless Plunderer' for p in paid)


@pytest.mark.parametrize(('fragment', 'n'), [('t:creature', 0), ('t:artifact', 2)])
def test_meteorite_damage_source_is_held_artifact(tmp_path, fragment, n):
    src = card('Observe', 'Enchantment', 'Whenever a source deals damage to a player, you gain 1 life.')
    hear = action(
        end('lifegain', 'player'),
        trigger=end('damage-dealt', 'player', actor='either', guards=[{'slot': 'source', 'fragment': fragment}]),
    )
    g = replay(tmp_path, ROXANNE, extra=(src, hear))
    paths = [p for p in g.paths if p.event == 'damage-dealt' and p.target.card == 'Observe']
    assert len(paths) == n
    assert len({p.source.holder for p in paths}) == n


def test_selected_permanent_can_be_a_token(tmp_path):
    listener = card(
        'Watcher', 'Enchantment', 'Whenever an artifact you control is put into a graveyard, you gain 1 life.'
    )
    hear = action(end('lifegain', 'player'), trigger=end('permanent-dies', 'any', 't:artifact'))
    g = replay(tmp_path, 'Pest Infestation', ROXANNE, extra=(listener, hear))
    paths = [p for p in g.paths if p.event == 'permanent-dies' and p.source.position == 0]
    assert len(paths) == 2
    assert all(p.support and p.participant == ('token', p.support.key) and p.support.card == ROXANNE for p in paths)


def test_custom_pest_and_pridemate_connect_to_food(tmp_path):
    g = replay(tmp_path, "Witch's Oven", 'Pest Infestation', 'Ajani, Strength of the Pride', 'Village Rites')
    deaths = [p for p in g.paths if p.event == 'permanent-dies' and p.target.holder]
    assert len(deaths) == 2 and all(p.participant == ('token', p.target.holder) for p in deaths)
    assert all(len(g.downstream(p)) == 1 for p in deaths)
    assert len([p for p in g.paths if p.source.position == 0 and p.event == 'lifegain']) == 2


@pytest.mark.parametrize(
    ('name', 'payment'),
    [
        ('Harrow', 'permanent-sacrificed'),
        ('Big Score', 'discard'),
        ("Life's Legacy", 'permanent-sacrificed'),
        ('Culling the Weak', 'permanent-sacrificed'),
    ],
)
def test_additional_payment_and_resolution_share_one_identity(tmp_path, name, payment):
    g = replay(tmp_path, name)
    cast = [a for a in g.abilities if a.casting]
    assert {a.line for a in cast} == {1, 2}
    assert [a.output.event for a in cast if a.output and a.line == 1] == [payment]
    assert len({a.payment_id for a in cast}) == 1 and cast[0].payment_id
    assert len(g.casting_cost(0).additional) == 1


@pytest.mark.parametrize(
    ('name', 'totals'), [('Dance of the Tumbleweeds', [3, 5, 6]), ('Requisition Raid', [2, 2, 2, 3, 3, 3, 4])]
)
def test_spree_selections(tmp_path, name, totals):
    g = replay(tmp_path, name)
    modes = sorted({a.mode for a in g.abilities if a.mode})
    costs = [g.casting_cost(0, c).total_mana for r in range(1, len(modes) + 1) for c in combinations(modes, r)]
    assert None not in costs and sorted(c for c in costs if c is not None) == totals


def test_pridemate_receives_its_own_counters(tmp_path):
    src = card('Growth', 'Sorcery', 'Proliferate.')
    grow = action(end('proliferate', 'player'), kind='spell')
    g = replay(tmp_path, 'Ajani, Strength of the Pride', extra=(src, grow))
    [row] = g.enablements
    assert (row.kind, row.subject, row.position, row.counter_type) == (
        'proliferate',
        "Ajani's Pridemate",
        None,
        '+1/+1',
    )
    assert row.target.holder == g.tokens[0].maker and row.target.position == 0
