"""A selected permanent and the card its controller finds are distinct witnesses."""

import pytest

from pipeline.transforms.strategy.graph_observation import Selector
from pipeline.transforms.strategy.tests.test_ability_compiler import CREATURE, RESULT, SPELL, card, packet, ref, watcher
from pipeline.transforms.strategy.tests.test_direct_graph import disable_reader
from pipeline.transforms.strategy.tests.test_direct_prerequisites import deck
from pipeline.transforms.strategy.tests.test_found_controller import _entry, _listener, _search

SEARCH = 'search-library'
ENTER = 'land-enters-battlefield'
SHUFFLE = 'library-shuffled'
CONTROLLER = ref('body', via='controller-before-move')


@pytest.fixture(autouse=True)
def direct(monkeypatch):
    monkeypatch.setenv('MAKE_MAGIC_GRAPH_BUILDER', 'direct')
    disable_reader(monkeypatch)


def request(
    *, side='opponent', owner=CONTROLLER, searcher=CONTROLLER, found_side=None, move=True, fragment='t:creature'
):
    target = dict(CREATURE, controller=side, fragment=fragment)
    search: dict = dict(_search('library', side, 't:basic t:land'), subject=searcher, library_owner=owner)
    search['found']['controller'] = found_side
    change = dict(RESULT, event='permanent-destroyed', subject=ref('body'))
    shuffle = dict(RESULT, event=SHUFFLE, subject=searcher, after=[ref('library', 'action')])
    effects = ([change] if move else []) + [search, _entry('library'), shuffle]
    action = dict(SPELL, moves_library=True, targets=[target], effects=effects)
    source = card(
        'Exchange',
        'Instant',
        'Destroy target creature an opponent controls. Its controller may search their library '
        'for a basic land card, put it onto the battlefield, then shuffle.',
    )
    return source, packet(action)


def observer(name, event, side):
    _, doc = watcher(event, subject='player', actor=side, **({'destination': None} if event == SEARCH else {}))
    return card(name, 'Enchantment', 'Whenever this happens, draw a card.'), doc


def graph(*extras, **kw):
    return deck(
        request(**kw),
        _listener('you'),
        _listener('opponent'),
        observer('Other', SEARCH, 'opponent'),
        observer('Mine', SEARCH, 'you'),
        observer('Shuffled', SHUFFLE, 'opponent'),
        *((c, packet()) for c in extras),
    )


def routes(doc):
    return {(p.event, p.target.card) for p in doc.traverse().paths if p.source.position == 0}


TARGET = card('Victim', 'Creature')
LAND = card('Plains', 'Basic Land — Plains')


def test_search_belongs_to_selected_controller_and_entry_belongs_to_found_land():
    g = graph(TARGET, LAND)
    (search,) = g.select(Selector(0, SEARCH))
    (target,) = g.select(Selector(0, 'became-target'))
    (entry,) = g.select(Selector(0, ENTER))
    assert g.dependency_roles(search) == {'controller-before-move': (target,)}
    assert g.dependencies(entry) == (search,)
    assert routes(g) == {(SEARCH, 'Other'), (SHUFFLE, 'Shuffled'), (ENTER, 'opponent')}


def test_the_selected_creature_cannot_be_replaced_by_the_found_land():
    assert not routes(graph(LAND))
    assert not routes(graph(card('Rock', 'Artifact'), LAND))


def test_search_can_be_observed_even_when_no_land_can_be_found():
    assert (SEARCH, 'Other') in routes(graph(TARGET))
    assert (ENTER, 'opponent') not in routes(graph(TARGET))


@pytest.mark.parametrize(
    'changes',
    [
        {'move': False},
        {'found_side': 'you'},
        {'owner': ref('you')},
        {'owner': ref('other', via='controller-before-move')},
        {'searcher': ref('absent', via='controller-before-move')},
        {'side': 'either'},
    ],
)
def test_unproven_controller_or_mismatched_owner_cannot_supply_the_search(changes):
    g = graph(TARGET, LAND, **changes)
    assert not g.select(Selector(0, SEARCH))
    assert not routes(g)


def test_the_shuffle_shows_the_same_known_side_as_the_search():
    g = graph(TARGET, LAND)
    (search,) = g.select(Selector(0, SEARCH))
    (shuffle,) = g.select(Selector(0, SHUFFLE))
    assert search.output and shuffle.output
    assert search.output.actor == shuffle.output.actor == 'opponent'
    assert g.dependency_roles(shuffle)['after'] == (search,)
    assert g.dependency_roles(shuffle)['controller-before-move'] == g.dependency_roles(search)['controller-before-move']


def test_a_player_reference_does_not_apply_a_target_constraint_to_the_found_card():
    g = graph(TARGET, LAND)
    (route,) = [p for p in g.traverse().paths if p.source.position == 0 and p.event == ENTER]
    assert route.subject == 'Plains'
    assert (ENTER, 'opponent') not in routes(graph(TARGET, card('Other', 'Land')))


@pytest.mark.parametrize('opposing', [True, False])
def test_search_entry_and_shuffle_follow_the_same_side_when_the_caster_changes(opposing):
    from pipeline.transforms.strategy.assets import load_assets
    from pipeline.transforms.strategy.graph_observation import compile_graph
    from pipeline.transforms.strategy.tests.test_trigger_links import record

    pairs = [
        request(),
        _listener('you'),
        _listener('opponent'),
        observer('Other', SEARCH, 'opponent'),
        observer('Mine', SEARCH, 'you'),
        observer('Us', SHUFFLE, 'you'),
        observer('Them', SHUFFLE, 'opponent'),
        (TARGET, packet()),
        (LAND, packet()),
    ]
    g = compile_graph(
        [c for c, _ in pairs],
        {c['oracle_id']: record(c, doc) for c, doc in pairs},
        set(load_assets().events),
        opposing_targeters=frozenset({0}) if opposing else frozenset(),
    )
    assert routes(g) == {
        (ENTER, 'you' if opposing else 'opponent'),
        (SEARCH, 'Mine' if opposing else 'Other'),
        (SHUFFLE, 'Us' if opposing else 'Them'),
    }


@pytest.mark.parametrize('power', ['4', '2', '*', None])
def test_controller_cannot_search_on_unproven_target_power(power):
    g = graph(card('Body', 'Creature', power=power), LAND, fragment='t:creature pow>=3')
    assert ((SEARCH, 'Other') in routes(g)) == (power == '4')
    if power in ('*', None):
        assert any(p.event == SEARCH for p in g.traverse().unresolved)
