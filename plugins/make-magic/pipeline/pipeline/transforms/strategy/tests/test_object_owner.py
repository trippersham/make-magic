"""A printed card keeps its owner through an independent choice or a change of controller."""

import pytest

from pipeline.transforms.strategy.assets import load_assets
from pipeline.transforms.strategy.card_extraction import materialize_card_edges
from pipeline.transforms.strategy.card_rules import Endpoint
from pipeline.transforms.strategy.conditional_edges import Ability, Observation, Path, _qualifies, conditional_graph
from pipeline.transforms.strategy.tests.test_instructions import Author, action, card, end, read


@pytest.mark.parametrize('role', ['object_owner', 'owner'])
@pytest.mark.parametrize('owner,expected', [('you', [1, 2]), ('opponent', [])])
def test_independent_return_checks_the_owner_of_each_candidate(tmp_path, role, owner, expected):
    cards = [
        card(
            'Gate',
            'Enchantment',
            'When this enchantment enters, exile an artifact creature you control. '
            'At the beginning of the next end step, put a creature card you own from exile onto the battlefield.',
        ),
        card('Golem', 'Artifact Creature'),
        card('Bear', 'Creature'),
        card('Watch', 'Artifact', 'Whenever a creature enters from exile, draw a card.'),
        card('Exile', 'Artifact', 'Whenever a creature is exiled, draw a card.'),
    ]
    first = action(
        end('card-exiled', 'deck', 't:artifact t:creature', origin='battlefield'),
        kind='triggered',
        trigger=end('permanent-enters-battlefield', 'self'),
    )
    event = 'creature-enters-battlefield'
    entry = end(event, 'deck', 't:creature', origin='exile', token=False, guards=[{'bind': {role: owner}}])
    later = action(entry, kind='delayed', conditions=['At the beginning of the next end step'])
    later['effects'][0]['relation'] = 'independent'
    author = Author(
        Gate=[first, later],
        Watch=[action(end('draw-a-card', 'player'), trigger=end(event, 'any', origin='exile'))],
        Exile=[action(end('draw-a-card', 'player'), trigger=end('card-exiled', 'any', 't:creature'))],
    )
    graph = read(tmp_path, cards, author)
    assert not graph.incomplete
    assert [p.position for p in graph.paths if p.target.card == 'Exile'] == [1]
    assert [p.position for p in graph.paths if p.target.card == 'Watch'] == expected
    assert not any(p.source.card == 'Gate' for p in graph.unresolved)


@pytest.mark.parametrize('owner,expected', [('you', [1]), ('opponent', [])])
def test_an_opponent_can_control_the_selected_creature_you_own(tmp_path, owner, expected):
    cards = [
        card('Tap', 'Instant', 'Tap target creature you own that an opponent controls.'),
        card('Bear', 'Creature'),
        card('Watch', 'Artifact', 'Whenever a creature you own becomes tapped, draw a card.'),
    ]
    guard = {'object_controller': 'opponent', 'object_owner': owner}
    select = end('became-target', 'deck', 't:creature', origin='battlefield', guards=[{'bind': guard}])
    cast = action(select, kind='spell', targets=True)
    cast['effects'].append({'output': end('became-tapped', 'deck', 't:creature', 'opponent')})
    need = end('became-tapped', 'any', 't:creature', 'opponent', guards=[{'bind': {'owner': {'ne': '$actor'}}}])
    graph = read(tmp_path, cards, Author(Tap=[cast], Watch=[action(end('draw-a-card', 'player'), trigger=need)]))
    assert not graph.incomplete and not graph.unresolved
    assert [p.position for p in graph.paths if p.target.card == 'Watch'] == expected


def test_opposing_source_and_listener_read_one_card_from_their_own_sides(tmp_path):
    cards = [
        card('Aim', 'Instant', 'Exile target creature an opponent owns.'),
        card('Body', 'Creature', 'Whenever this creature becomes a target, draw a card.'),
    ]
    select = end('became-target', 'deck', 't:creature', guards=[{'bind': {'object_owner': 'opponent'}}])
    need = end('became-target', 'self', actor='opponent', guards=[{'bind': {'owner': 'you'}}])
    cast = action(select, kind='spell', targets=True)
    cast['effects'].append({'output': end('card-exiled', 'deck', 't:creature', 'either', origin='battlefield')})
    author = Author(
        Aim=[cast],
        Body=[action(end('draw-a-card', 'player'), trigger=need)],
    )
    records = materialize_card_edges(cards, backend=author, model_id='example', store_dir=tmp_path)
    graph = conditional_graph(cards, records, set(load_assets().events), opposing_targeters=frozenset({0}))
    assert not graph.incomplete and not graph.unresolved
    assert [p.position for p in graph.paths] == [1]


def test_token_creation_does_not_supply_printed_card_ownership(tmp_path):
    cards = [
        card('Make', 'Sorcery', 'Create a 1/1 Soldier creature token.'),
        card('Watch', 'Artifact', 'Whenever a creature you own enters, draw a card.'),
    ]
    make = action(end('token-created', 'created', token_type='Creature — Soldier', token_power=1, token_toughness=1))
    need = end('creature-enters-battlefield', 'any', guards=[{'bind': {'object_owner': 'you'}}])
    graph = read(tmp_path, cards, Author(Make=[make], Watch=[action(end('draw-a-card', 'player'), trigger=need)]))
    assert not graph.incomplete and not graph.paths
    assert [p.source.card for p in graph.unresolved] == ['Make']


def test_only_the_original_spell_can_supply_printed_card_ownership(tmp_path):
    cards = [
        card('Spell', 'Instant'),
        card('Copy', 'Sorcery', 'Copy target instant spell.'),
        card('Watch', 'Artifact', 'Whenever you cast or copy an instant spell you own, draw a card.'),
    ]
    copy = action(end('spell-copied', 'deck', 't:instant'), kind='spell', targets=True)
    need = end('spell-on-stack', 'any', 't:instant', guards=[{'bind': {'object_owner': 'you'}}])
    graph = read(tmp_path, cards, Author(Copy=[copy], Watch=[action(end('draw-a-card', 'player'), trigger=need)]))
    assert not graph.incomplete
    assert [(p.source.card, p.position) for p in graph.paths] == [('Spell', 0)]
    assert [(p.source.card, p.position) for p in graph.unresolved] == [('Copy', 0)]


def test_only_explicit_ownership_binds_an_external_observation():
    port = Endpoint(**end('card-exiled', 'any', guards=[{'bind': {'actor': '$object_owner', 'owner': 'you'}}]))
    facts = {'object': '1', 'actor': 'you', 'token': False, 'source': '0'}
    objects = {'1': {'type_line': 'Creature'}}
    assert Observation(port.event, facts, objects).check(port, holder='2') is None
    unbound = Observation(port.event, {'actor': 'you', 'owner': 'you'}, objects)
    assert unbound.check(port, holder='2') is None
    conflict = Observation(port.event, {**facts, 'owner': 'opponent', 'object_owner': 'you'}, objects)
    canonical = Endpoint(**end('card-exiled', 'any', guards=[{'bind': {'object_owner': 'you'}}]))
    assert conflict.check(canonical, holder='2') is False
    for role in ('owner', 'object_owner'):
        supplied = Observation(port.event, {**facts, role: 'you'}, objects)
        assert supplied.check(port, holder='2') is True
        assert supplied.facts == {**facts, role: 'you'}
        opposite = Observation(port.event, {**facts, role: 'opponent'}, objects)
        assert opposite.check(port, holder='2') is False


@pytest.mark.parametrize('role', ['object_owner', 'owner'])
def test_explicit_death_evidence_takes_precedence_over_deck_ownership(role):
    cards = [card('Bear', 'Creature'), card('Watch', 'Artifact')]
    out = Endpoint(**end('permanent-dies', 'self'))
    need = Endpoint(**end(out.event, 'any', guards=[{'bind': {'object_owner': 'opponent'}}]))
    source = Ability('Bear', 0, 1, 'death', '', None, output=out)
    watch = Ability('Watch', 1, 1, 'watch', '', None, trigger=need)
    path = Path(source, watch, out.event, 'Bear', 0, out, need)
    death = Observation(out.event, {'object': '0', role: 'opponent'}, {'0': cards[0]})
    assert _qualifies(path, cards[0], cards, {}) is False
    assert _qualifies(path, cards[0], cards, {}, death) is True


@pytest.mark.parametrize('actor,expected', [('you', True), ('opponent', False)])
def test_entry_controller_is_the_actor_while_the_owner_stays_fixed(actor, expected):
    port = Endpoint.model_validate(
        end(
            'permanent-enters-battlefield',
            'deck',
            actor='either',
            origin='exile',
            guards=[{'bind': {'object_controller': '$object_owner'}}],
        )
    )
    facts = {'object': '0', 'actor': actor, 'object_owner': 'you', 'origin': 'exile'}
    observed = Observation(port.event, facts, {'0': {'type_line': 'Creature'}})
    assert observed.check(port, holder=None, producer=True) is expected
    assert 'object_controller' not in facts
